mod credentials;
mod gpu_holders;
mod hosts;
#[cfg(not(any(target_os = "linux", target_os = "windows")))]
mod local;
mod metrics;
#[cfg(target_os = "linux")]
mod nvidia;
mod process_actions;
mod remote_holders;
mod ssh_transport;
mod ssh_trust;
pub use process_actions::ProcessAction;
pub mod web;
#[cfg(target_os = "windows")]
mod windows;
#[cfg(target_os = "windows")]
mod windows_holders;
#[cfg(any(test, target_os = "windows"))]
mod windows_metrics;

use clap::Args;
use futures_util::{FutureExt, Stream, StreamExt};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashSet, VecDeque},
    path::PathBuf,
    process::Stdio,
    sync::{Arc, Mutex},
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use tokio::{
    io::{AsyncRead, AsyncWrite},
    process::Command,
    sync::{Notify, mpsc, watch},
    task::JoinHandle,
    time,
};
use tokio_util::codec::{FramedRead, LinesCodec, LinesCodecError};

const SAMPLE: &str = include_str!("sample.sh");

/// The sampler script with Unix line endings. A Windows checkout with core.autocrlf can embed
/// sample.sh as CRLF, and `sh` on the remote host cannot run that.
fn sample_script() -> String {
    SAMPLE.replace("\r\n", "\n")
}
const HISTORY_LIMIT: usize = 120;
const SSH_LOGIN_WINDOW: Duration = Duration::from_secs(600);
const SSH_LOGIN_LIMIT: usize = 6;
const RECONNECT_MIN: Duration = Duration::from_secs(2);
const RECONNECT_MAX: Duration = Duration::from_secs(300);
const BUSY_RETRY: Duration = Duration::from_secs(3);
const BUSY_QUICK_RETRIES: u8 = 2;
const FRAME_TIMEOUT: Duration = Duration::from_secs(15);
const FRAME_LINE_LIMIT: usize = 128 * 1024;

#[cfg(not(windows))]
fn local_hostname() -> Option<String> {
    let name = hostname::get().ok()?;
    (!name.is_empty()).then(|| name.to_string_lossy().into_owned())
}

#[cfg(windows)]
fn local_hostname() -> Option<String> {
    use windows_sys::Win32::Networking::WinSock::{GetHostNameW, WSACleanup, WSADATA, WSAStartup};

    // Node's os.hostname() uses Winsock's hostname on Windows.
    let mut data = WSADATA::default();
    if unsafe { WSAStartup(0x0202, &mut data) } != 0 {
        return None;
    }
    let mut buffer = [0u16; 256];
    let status = unsafe { GetHostNameW(buffer.as_mut_ptr(), buffer.len() as i32) };
    // Balance this function's successful startup call even if the lookup failed.
    unsafe { WSACleanup() };
    let end = buffer.iter().position(|&character| character == 0)?;
    (status == 0 && end != 0).then(|| String::from_utf16_lossy(&buffer[..end]))
}

fn remote_lock_id(hostname: &str, username: &str) -> String {
    Sha256::digest(format!("{hostname}:{username}"))[..6]
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

#[derive(Default)]
struct SshLogins(VecDeque<time::Instant>);

impl SshLogins {
    fn reserve(&mut self, now: time::Instant) -> Result<(), time::Instant> {
        while self
            .0
            .front()
            .is_some_and(|start| now.duration_since(*start) >= SSH_LOGIN_WINDOW)
        {
            self.0.pop_front();
        }
        if self.0.len() == SSH_LOGIN_LIMIT {
            return Err(self.0[0] + SSH_LOGIN_WINDOW);
        }
        self.0.push_back(now);
        Ok(())
    }
}

#[derive(Args)]
pub struct MonitorOptions {
    /// Monitor a Linux host over SSH. Repeat as LABEL=USER@HOST or LABEL=SSH_ALIAS.
    #[arg(long = "ssh", value_name = "LABEL=DESTINATION", value_parser = parse_target)]
    remote: Vec<Target>,
    /// Use an explicit OpenSSH client configuration file.
    #[arg(long, value_name = "PATH")]
    ssh_config: Option<PathBuf>,
    /// Skip monitoring this computer.
    #[arg(long)]
    no_local: bool,
}

fn parse_target(value: &str) -> Result<Target, String> {
    let (label, destination) = value.split_once('=').ok_or("expected LABEL=DESTINATION")?;
    let label = label.trim();
    validate_label(label)?;
    if destination.is_empty()
        || destination.starts_with('-')
        || !destination
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"@._-:%[]+".contains(&b))
    {
        return Err("invalid SSH destination".into());
    }
    Ok(Target {
        label: label.to_owned(),
        destination: Some(destination.to_owned()),
    })
}

#[derive(Clone)]
struct Target {
    label: String,
    destination: Option<String>,
}

#[derive(Clone, Default)]
struct HostState {
    position: usize,
    managed: bool,
    remote: bool,
    latest: Option<Arc<Value>>,
    history: VecDeque<Value>,
    drive_history: BTreeMap<String, VecDeque<[f64; 2]>>,
}

type HostStates = BTreeMap<String, HostState>;

fn ordered_hosts(state: &HostStates) -> Vec<String> {
    let mut hosts: Vec<_> = state.iter().collect();
    hosts.sort_unstable_by_key(|(_, host)| host.position);
    hosts.into_iter().map(|(label, _)| label.clone()).collect()
}

struct Worker {
    labels: watch::Sender<Vec<String>>,
    actions: watch::Receiver<process_actions::Remote>,
    reconnect: Arc<Notify>,
    credential: watch::Sender<Option<credentials::Credential>>,
    task: JoinHandle<()>,
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.task.abort();
    }
}

struct RemoteSampler {
    destination: String,
    config: Option<PathBuf>,
    lock_id: Arc<str>,
    logins: Arc<Mutex<SshLogins>>,
    trust: Option<ssh_trust::TrustStore>,
    credential: watch::Receiver<Option<credentials::Credential>>,
}

struct HostRegistry {
    cli: Vec<Target>,
    saved: Option<hosts::SavedHosts>,
    targets: Vec<Target>,
    workers: BTreeMap<Option<String>, Worker>,
    ssh_config: Option<PathBuf>,
    lock_id: Arc<str>,
    updates: Arc<MonitorUpdates>,
    logins: BTreeMap<String, Arc<Mutex<SshLogins>>>,
    pending_key: Option<ssh_trust::PendingKey>,
    passwords: BTreeMap<String, credentials::Password>,
}

fn validate_label(label: &str) -> Result<(), String> {
    if label.is_empty()
        || label.len() > 80
        || label.chars().any(char::is_control)
        || matches!(
            label,
            "__proto__"
                | "constructor"
                | "prototype"
                | "toString"
                | "valueOf"
                | "hasOwnProperty"
                | "isPrototypeOf"
                | "propertyIsEnumerable"
                | "toLocaleString"
                | "__defineGetter__"
                | "__defineSetter__"
                | "__lookupGetter__"
                | "__lookupSetter__"
        )
    {
        return Err(format!("Invalid host label: {label}"));
    }
    Ok(())
}

fn validate_targets(targets: &[Target]) -> Result<(), String> {
    let mut seen = HashSet::new();
    for target in targets {
        validate_label(&target.label)?;
        if !seen.insert(&target.label) {
            return Err(format!("Host \"{}\" already exists", target.label));
        }
    }
    Ok(())
}

impl HostRegistry {
    fn login_budget(&mut self, destination: &str) -> Arc<Mutex<SshLogins>> {
        self.logins.entry(destination.into()).or_default().clone()
    }

    fn apply(&mut self, targets: Vec<Target>, managed: usize) {
        let mut endpoints: BTreeMap<_, Vec<_>> = BTreeMap::new();
        for target in &targets {
            endpoints
                .entry(target.destination.clone())
                .or_default()
                .push(target.label.clone());
        }
        self.passwords
            .retain(|destination, _| endpoints.contains_key(&Some(destination.clone())));
        // Remove labels from workers before deleting their state. Publish new labels after
        // inserting their state, so an in-flight sample always has a valid destination.
        self.workers.retain(|destination, worker| {
            let next = endpoints.get(destination);
            worker.labels.send_if_modified(|labels| {
                let old_len = labels.len();
                labels.retain(|label| next.is_some_and(|next| next.contains(label)));
                labels.len() != old_len
            });
            next.is_some()
        });

        self.updates.states.send_modify(|states| {
            let previous = ordered_hosts(states);
            states.retain(|label, _| targets.iter().any(|target| target.label == *label));
            for (position, target) in targets.iter().enumerate() {
                let state = states.entry(target.label.clone()).or_default();
                state.position = position;
                state.managed = position < managed;
                state.remote = target.destination.is_some();
            }
            let hosts = ordered_hosts(states);
            if hosts != previous {
                self.updates.browser.publish_hosts(&hosts);
            }
        });
        for (destination, labels) in endpoints {
            let credential = destination.as_ref().and_then(|destination| {
                self.passwords
                    .get(destination)
                    .cloned()
                    .map(credentials::Credential::Session)
                    .or_else(|| {
                        self.saved
                            .as_ref()?
                            .credential(destination)
                            .map(credentials::Credential::Saved)
                    })
            });
            if let Some(worker) = self.workers.get(&destination) {
                worker.credential.send_replace(credential);
                worker.labels.send_if_modified(|current| {
                    if *current == labels {
                        return false;
                    }
                    *current = labels;
                    true
                });
                continue;
            }
            let (label_sender, label_receiver) = watch::channel(labels);
            let (credential_sender, credential_receiver) = watch::channel(credential);
            let (action_sender, actions) = watch::channel(None);
            let reconnect = Arc::new(Notify::new());
            let remote = destination.as_ref().map(|destination| RemoteSampler {
                destination: destination.clone(),
                config: self.ssh_config.clone(),
                lock_id: self.lock_id.clone(),
                trust: self
                    .saved
                    .as_ref()
                    .and_then(|saved| saved.trust(destination)),
                logins: self.login_budget(destination),
                credential: credential_receiver,
            });
            let task = tokio::spawn(poll(
                remote,
                label_receiver,
                self.updates.clone(),
                action_sender,
                reconnect.clone(),
            ));
            self.workers.insert(
                destination,
                Worker {
                    labels: label_sender,
                    actions,
                    reconnect,
                    credential: credential_sender,
                    task,
                },
            );
        }
        self.targets = targets;
    }
}

#[derive(Clone)]
pub struct Monitor {
    updates: watch::Receiver<HostStates>,
    registry: Arc<Mutex<HostRegistry>>,
    browser: Arc<web::BrowserEvents>,
}

struct MonitorUpdates {
    states: watch::Sender<HostStates>,
    browser: Arc<web::BrowserEvents>,
}

impl Monitor {
    pub fn start(options: MonitorOptions) -> Result<Self, String> {
        Self::start_with_hosts(options, false)
    }

    pub fn start_desktop(options: MonitorOptions) -> Result<Self, String> {
        Self::start_with_hosts(options, true)
    }

    fn start_with_hosts(options: MonitorOptions, desktop: bool) -> Result<Self, String> {
        let hostname = local_hostname();
        let local_label = hostname.as_deref().unwrap_or("Local");
        let saved = desktop
            .then(|| hosts::SavedHosts::load(local_label, options.no_local))
            .transpose()?;
        let mut targets = if let Some(saved) = &saved {
            saved.targets(&saved.entries)?
        } else if options.no_local {
            Vec::new()
        } else {
            vec![Target {
                label: local_label.into(),
                destination: None,
            }]
        };
        let managed = if desktop { targets.len() } else { 0 };
        targets.extend(options.remote.iter().cloned());
        if targets.is_empty() && !desktop {
            return Err("No hosts configured. Supply --ssh LABEL=DESTINATION.".into());
        }
        validate_targets(&targets)?;
        let (states, updates) = watch::channel(BTreeMap::new());
        let browser = Arc::new(web::BrowserEvents::default());
        let mut registry = HostRegistry {
            cli: options.remote,
            saved,
            targets: Vec::new(),
            workers: BTreeMap::new(),
            ssh_config: options.ssh_config,
            lock_id: remote_lock_id(
                hostname.as_deref().unwrap_or_default(),
                &whoami::username().unwrap_or_default(),
            )
            .into(),
            updates: Arc::new(MonitorUpdates {
                states,
                browser: browser.clone(),
            }),
            logins: BTreeMap::new(),
            pending_key: None,
            passwords: BTreeMap::new(),
        };
        registry.apply(targets, managed);
        Ok(Self {
            updates,
            registry: Arc::new(Mutex::new(registry)),
            browser,
        })
    }

    pub async fn process_action(
        &self,
        host: &str,
        pid: i32,
        action: ProcessAction,
    ) -> Result<(), String> {
        action.validate(pid)?;
        let remote = {
            let registry = self.registry.lock().expect("host registry lock");
            let state = self.updates.borrow();
            let host_state = state
                .get(host)
                .ok_or_else(|| format!("Host \"{host}\" not found"))?;
            let sample = host_state
                .latest
                .as_ref()
                .filter(|sample| sample["ok"] == true)
                .ok_or("Host is disconnected")?;
            if !process_actions::contains_pid(sample, pid) {
                return Err("No such process in the current sample".into());
            }
            registry
                .targets
                .iter()
                .find(|target| target.label == host)
                .and_then(|target| target.destination.as_ref())
                .map(|destination| registry.workers[&Some(destination.clone())].actions.clone())
        };
        match remote {
            Some(remote) => process_actions::run_remote(&remote, action, pid).await,
            None => process_actions::run_local(action, pid).await,
        }
    }

    pub fn desktop_snapshot(&self) -> String {
        let state = self.updates.borrow();
        let samples: Vec<_> = ordered_hosts(&state)
            .iter()
            .map(|host| {
                let entry = &state[host];
                json!({"host":host, "managed":entry.managed, "remote":entry.remote, "latest":entry.latest.as_deref(), "history":entry.history, "driveHistory":entry.drive_history})
            })
            .collect();
        json!(samples).to_string()
    }
}

fn timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

async fn poll(
    remote: Option<RemoteSampler>,
    labels: watch::Receiver<Vec<String>>,
    updates: Arc<MonitorUpdates>,
    actions: watch::Sender<process_actions::Remote>,
    reconnect: Arc<Notify>,
) {
    let mut reconnect_delay = RECONNECT_MIN;
    #[cfg(target_os = "linux")]
    let nvidia = remote.is_none().then(nvidia::Collector::start).flatten();
    loop {
        let mut sampled = false;
        let result = tokio::select! {
            _ = updates.states.closed() => return,
            _ = reconnect.notified() => {
                actions.send_replace(None);
                reconnect_delay = RECONNECT_MIN;
                if remote.is_some() {
                    // Give the remote session time to release its sampler lock.
                    tokio::select! {
                        _ = updates.states.closed() => return,
                        _ = time::sleep(RECONNECT_MIN) => {}
                    }
                }
                reconnect.notified().now_or_never();
                continue;
            }
            result = sample(
                remote.as_ref(), &labels, &updates, &mut sampled, &actions,
                #[cfg(target_os = "linux")]
                nvidia.as_ref(),
            ) => result,
        };
        actions.send_replace(None);
        if updates.states.is_closed() {
            return;
        }
        let error = result.err().unwrap_or_else(|| "Collector stopped".into());
        publish_error(&updates, &labels.borrow(), timestamp(), &error);
        if error.starts_with(ssh_transport::AUTHENTICATION_FAILED)
            && labels.borrow().iter().any(|label| {
                updates
                    .states
                    .borrow()
                    .get(label)
                    .is_some_and(|host| host.managed)
            })
        {
            // Preserve the login budget for the user's next password or agent attempt.
            tokio::select! {
                _ = updates.states.closed() => return,
                _ = reconnect.notified() => reconnect_delay = RECONNECT_MIN,
            }
            continue;
        }
        if sampled {
            reconnect_delay = RECONNECT_MIN;
        }
        let delay = if remote.is_some() {
            reconnect_delay
        } else {
            Duration::from_secs(5)
        };
        reconnect_delay = (reconnect_delay * 2).min(RECONNECT_MAX);
        tokio::select! {
            _ = updates.states.closed() => return,
            _ = reconnect.notified() => reconnect_delay = RECONNECT_MIN,
            _ = time::sleep(delay) => {}
        }
    }
}

async fn sample(
    remote: Option<&RemoteSampler>,
    labels: &watch::Receiver<Vec<String>>,
    updates: &MonitorUpdates,
    sampled: &mut bool,
    actions: &watch::Sender<process_actions::Remote>,
    #[cfg(target_os = "linux")] nvidia: Option<&nvidia::Collector>,
) -> Result<(), String> {
    #[cfg(target_os = "windows")]
    if remote.is_none() {
        return windows::sample(labels, updates, sampled).await;
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    if remote.is_none() {
        let mut collector = local::Local::new().map_err(|err| err.to_string())?;
        loop {
            let label = labels
                .borrow()
                .first()
                .cloned()
                .ok_or("No remaining hosts")?;
            let (next, sample) = tokio::task::spawn_blocking(move || {
                let sample = collector.sample(&label, timestamp());
                (collector, sample)
            })
            .await
            .map_err(|err| err.to_string())?;
            collector = next;
            publish(updates, &labels.borrow(), sample);
            *sampled = true;
            tokio::select! {
                _ = updates.states.closed() => return Ok(()),
                _ = time::sleep(Duration::from_secs(1)) => {}
            }
        }
    }
    let mut nonce = [0; 6];
    getrandom::fill(&mut nonce).map_err(|err| err.to_string())?;
    let nonce: String = nonce.iter().map(|byte| format!("{byte:02x}")).collect();
    let markers = FrameMarkers {
        begin: format!("@@{nonce} B"),
        end: format!("@@{nonce} Z"),
        busy: format!("@@{nonce} BUSY"),
    };
    let mut remote_holders;
    let mut first_frame = None;
    let _child;
    let (stdout, mut input): (
        Box<dyn AsyncRead + Send + Unpin>,
        Option<Box<dyn AsyncWrite + Send + Unpin>>,
    ) = if let Some(remote) = remote {
        // Pass the fixed script as the shell command so SSH stdin can carry requests.
        let script = format!(
            "sh -c '{}' guihtop {} {nonce}",
            sample_script().replace('\'', "'\\''"),
            remote.lock_id,
        );
        let expected = remote
            .trust
            .as_ref()
            .map(ssh_trust::TrustStore::expected)
            .transpose()?
            .flatten();
        let trust = expected.map_or(ssh_transport::Trust::KnownHosts, ssh_transport::Trust::Pin);
        let credential = remote.credential.borrow().clone();
        let password = match credential {
            Some(credential) => credential.password().await,
            None => None,
        };
        loop {
            let ticket = remote
                .logins
                .lock()
                .expect("SSH login lock")
                .reserve(time::Instant::now());
            match ticket {
                Ok(()) => break,
                Err(next_login) => time::sleep_until(next_login).await,
            }
        }
        let session = ssh_transport::connect(
            &remote.destination,
            remote.config.as_deref(),
            trust,
            password.as_ref().map(|password| password.as_str()),
        )
        .await
        .map_err(|error| error.to_string())?;
        let (channel, frame) =
            open_remote_sampler(&session, &script, &markers, labels, updates).await?;
        first_frame = Some(frame);
        remote_holders = Some(remote_holders::RemoteHolders::new(session, &remote.lock_id));
        let (reader, writer) = tokio::io::split(channel.into_stream());
        (Box::new(reader), Some(Box::new(writer)))
    } else {
        remote_holders = None;
        let mut child = Command::new("sh")
            .args(["-c", &sample_script(), "guihtop", "", &nonce, "local-nvml"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .env_remove("GUIHTOP_WEB_AUTH")
            .kill_on_drop(true)
            .spawn()
            .map_err(|err| err.to_string())?;
        let stdout = child.stdout.take().ok_or("Collector output unavailable")?;
        _child = child;
        (Box::new(stdout), None)
    };
    let (sender, mut requests) = mpsc::channel(1);
    let mut lines = FramedRead::new(stdout, LinesCodec::new_with_max_length(FRAME_LINE_LIMIT));
    let mut counters = metrics::Counters::default();
    let mut last_uptime = None;
    let mut deadline = time::Instant::now() + FRAME_TIMEOUT;
    loop {
        let frame = if let Some(frame) = first_frame.take() {
            frame
        } else {
            tokio::select! {
                _ = updates.states.closed() => return Ok(()),
                frame = time::timeout_at(deadline, read_frame(&mut lines, &markers)) =>
                    frame.map_err(|_| "Collector timed out")??,
            }
        };
        // /proc/uptime advances each tick. Replaying it would add a false zero-rate point.
        let uptime = frame
            .split_once("\n===UPTIME===\n")
            .and_then(|(_, lines)| lines.split_whitespace().next());
        if remote.is_none() || uptime.is_none() || uptime != last_uptime.as_deref() {
            let label = labels
                .borrow()
                .first()
                .cloned()
                .ok_or("No remaining hosts")?;
            let holders = match &mut remote_holders {
                Some(remote) => Some(remote.cache().await),
                None => None,
            };
            let sample = metrics::parse(&label, timestamp(), &frame, &mut counters, holders)
                .ok_or("Collector returned an incomplete Linux sample")?;
            if let Some(remote) = &mut remote_holders
                && sample["gpus"]
                    .as_array()
                    .is_some_and(|gpus| !gpus.is_empty())
            {
                remote.refresh();
            }
            #[cfg(target_os = "linux")]
            let sample = if let Some(nvidia) = nvidia {
                let mut sample = sample;
                sample["gpus"] = json!(nvidia.sample().await);
                sample
            } else {
                sample
            };
            if !*sampled && input.is_some() {
                actions.send_replace(Some(sender.clone()));
            }
            last_uptime = uptime.map(str::to_owned);
            publish(updates, &labels.borrow(), sample);
            *sampled = true;
            deadline = time::Instant::now() + FRAME_TIMEOUT;
        }
        if let Some(input) = &mut input {
            let still_present = |pid| {
                let labels = labels.borrow();
                let states = updates.states.borrow();
                labels
                    .first()
                    .and_then(|label| states.get(label))
                    .and_then(|host| host.latest.as_ref())
                    .is_some_and(|sample| process_actions::contains_pid(sample, pid))
            };
            tokio::select! {
                _ = updates.states.closed() => return Ok(()),
                result = process_actions::remote_tick(input, &mut lines, &nonce, &mut requests, still_present) => result?,
            }
        }
    }
}

async fn open_remote_sampler(
    session: &ssh_transport::Session,
    script: &str,
    markers: &FrameMarkers,
    labels: &watch::Receiver<Vec<String>>,
    updates: &MonitorUpdates,
) -> Result<(russh::Channel<russh::client::Msg>, String), String> {
    let mut quick_retries = BUSY_QUICK_RETRIES;
    let mut backoff = RECONNECT_MIN;
    loop {
        let mut channel = ssh_transport::exec(session, script).await?;
        // The shell waits for a request after the first frame, so there is no next frame buffered.
        let frame = {
            let mut lines = FramedRead::new(
                channel.make_reader(),
                LinesCodec::new_with_max_length(FRAME_LINE_LIMIT),
            );
            time::timeout(FRAME_TIMEOUT, read_frame(&mut lines, markers))
                .await
                .map_err(|_| "Collector timed out")?
        };
        match frame {
            Ok(frame) => return Ok((channel, frame)),
            Err(FrameError::Failed(error)) => return Err(error),
            Err(FrameError::Busy) => {}
        }
        let (message, delay) = if quick_retries > 0 {
            quick_retries -= 1;
            ("The previous remote sampler is still running", BUSY_RETRY)
        } else {
            let delay = backoff;
            backoff = (backoff * 2).min(RECONNECT_MAX);
            (
                "Remote sampler is stuck: a previous sample never finished",
                delay,
            )
        };
        publish_error(updates, &labels.borrow(), timestamp(), message);
        let _ = time::timeout(Duration::from_secs(1), channel.close()).await;
        time::sleep(delay).await;
    }
}

fn publish_error(updates: &MonitorUpdates, labels: &[String], ts: u64, error: &str) {
    updates.states.send_modify(|hosts| {
        for label in labels {
            let sample = json!({"host":label,"ok":false,"ts":ts,"error":error});
            updates.browser.publish_sample(&sample);
            hosts.get_mut(label).unwrap().latest = Some(Arc::new(sample));
        }
    });
}

struct FrameMarkers {
    begin: String,
    end: String,
    busy: String,
}

#[derive(Debug)]
enum FrameError {
    Busy,
    Failed(String),
}

impl From<FrameError> for String {
    fn from(error: FrameError) -> Self {
        match error {
            FrameError::Busy => "The previous remote sampler is still running".into(),
            FrameError::Failed(error) => error,
        }
    }
}

async fn read_frame(
    lines: &mut (impl Stream<Item = Result<String, LinesCodecError>> + Unpin),
    markers: &FrameMarkers,
) -> Result<String, FrameError> {
    let mut frame = None::<String>;
    while let Some(line) = lines.next().await {
        let line = line.map_err(|err| FrameError::Failed(err.to_string()))?;
        if line == markers.busy {
            return Err(FrameError::Busy);
        }
        if line == markers.begin {
            frame = Some(String::new());
            continue;
        }
        let Some(frame) = &mut frame else { continue };
        if line == markers.end {
            return Ok(std::mem::take(frame));
        }
        if frame.len() + line.len() >= 4 * 1024 * 1024 {
            return Err(FrameError::Failed("Collector output exceeded 4 MiB".into()));
        }
        frame.push_str(&line);
        frame.push('\n');
    }
    Err(FrameError::Failed("Collector closed its connection".into()))
}

fn publish(updates: &MonitorUpdates, labels: &[String], mut sample: Value) {
    updates.states.send_modify(|hosts| {
        let point = history_point(&sample);
        let mut labels = labels.iter().peekable();
        while let Some(label) = labels.next() {
            let host = hosts.get_mut(label).unwrap();
            if host.history.len() == HISTORY_LIMIT {
                host.history.pop_front();
            }
            host.history.push_back(point.clone());
            for disk in sample["disks"].as_array().into_iter().flatten() {
                let Some(name) = disk["name"].as_str() else {
                    continue;
                };
                let rates = host.drive_history.entry(name.to_owned()).or_default();
                if rates.len() == HISTORY_LIMIT {
                    rates.pop_front();
                }
                rates.push_back([
                    disk["readBps"].as_f64().unwrap_or_default(),
                    disk["writeBps"].as_f64().unwrap_or_default(),
                ]);
            }
            if sample["host"] != label.as_str() {
                sample["host"] = json!(label);
                sample["system"]["hostname"] = json!(label);
            }
            let latest = if labels.peek().is_some() {
                sample.clone()
            } else {
                std::mem::take(&mut sample)
            };
            updates.browser.publish_sample(&latest);
            host.latest = Some(Arc::new(latest));
        }
    });
}

fn history_point(sample: &Value) -> Value {
    let network = sample["network"].as_array().into_iter().flatten();
    let rx: f64 = network
        .clone()
        .filter_map(|nic| nic["rxBps"].as_f64())
        .sum();
    let tx: f64 = network.filter_map(|nic| nic["txBps"].as_f64()).sum();
    let gpu: Vec<_> = sample["gpus"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|gpu| gpu["util"].as_f64())
        .collect();
    json!({"cpu": sample["cpu"]["usage"], "mem": sample["memory"]["percent"],
        "gpu": gpu.iter().sum::<f64>() / gpu.len().max(1) as f64, "rx": rx, "tx": tx})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ssh_lock_identity_matches_electron_hashes() {
        assert_eq!(remote_lock_id("Monitor", "localuser"), "a3b8396d0180");
        assert_eq!(remote_lock_id("CLUSTER", "CaseUser"), "e9463fc89f45");
    }

    #[tokio::test]
    async fn local_monitor_publishes_successive_samples() {
        let mut monitor = Monitor::start(MonitorOptions {
            remote: Vec::new(),
            ssh_config: None,
            no_local: false,
        })
        .unwrap();
        let label = ordered_hosts(&monitor.updates.borrow())[0].clone();
        let mut last_error = None;
        let latest = time::timeout(Duration::from_secs(45), async {
            loop {
                monitor.updates.changed().await.unwrap();
                let state = monitor.updates.borrow_and_update();
                let host = &state[&label];
                if let Some(sample) = &host.latest {
                    if sample["ok"] == true && host.history.len() >= 2 {
                        break sample.clone();
                    }
                    if sample["ok"] == false {
                        last_error = Some(sample["error"].clone());
                    }
                }
            }
        })
        .await
        .unwrap_or_else(|_| {
            panic!("Local collector did not publish two samples. Last error: {last_error:?}")
        });
        assert!(latest["memory"]["total"].as_u64().unwrap_or_default() > 0);
        assert!(!latest["cpu"]["perCore"].as_array().unwrap().is_empty());
        assert!(latest["processes"].is_array());
        #[cfg(target_os = "windows")]
        {
            assert!(
                latest["hostinfo"]["os"]
                    .as_str()
                    .unwrap()
                    .contains("Windows")
            );
            assert!(latest["system"]["loadAvg"].is_null());
        }
        #[cfg(target_os = "macos")]
        {
            assert!(latest["cpu"]["physicalCores"].as_u64().unwrap_or_default() > 0);
            assert!(!latest["system"]["hostname"].as_str().unwrap().is_empty());
            for interface in latest["network"].as_array().unwrap() {
                for key in ["rxBytes", "txBytes", "rxPkts", "txPkts"] {
                    assert!(interface[key].is_u64());
                }
            }
        }
    }

    #[tokio::test]
    async fn sampler_ignores_other_sessions_and_discards_partial_frames() {
        let markers = FrameMarkers {
            begin: "@@current B".into(),
            end: "@@current Z".into(),
            busy: "@@current BUSY".into(),
        };
        let input = b"login banner\n@@old BUSY\n@@old B\nstale\n@@old Z\n\
            @@current Z\n@@current B\npartial\n@@current B\nsample\n@@old Z\n\
            @@current Z\n@@current B\ntruncated\n";
        let mut lines = FramedRead::new(input.as_slice(), LinesCodec::new());
        assert_eq!(
            read_frame(&mut lines, &markers).await.unwrap(),
            "sample\n@@old Z\n"
        );
        assert!(read_frame(&mut lines, &markers).await.is_err());
        let mut lines = FramedRead::new(b"@@current BUSY\n".as_slice(), LinesCodec::new());
        assert!(matches!(
            read_frame(&mut lines, &markers).await,
            Err(FrameError::Busy)
        ));
    }

    #[test]
    fn ssh_logins_stay_within_six_attempts_in_a_rolling_ten_minutes() {
        let mut logins = SshLogins::default();
        let start = time::Instant::now();
        for seconds in 0..6 {
            assert!(logins.reserve(start + Duration::from_secs(seconds)).is_ok());
        }
        assert_eq!(
            logins.reserve(start + Duration::from_secs(599)),
            Err(start + SSH_LOGIN_WINDOW)
        );
        assert!(logins.reserve(start + SSH_LOGIN_WINDOW).is_ok());
        assert_eq!(
            logins.reserve(start + SSH_LOGIN_WINDOW),
            Err(start + SSH_LOGIN_WINDOW + Duration::from_secs(1))
        );
    }
}
