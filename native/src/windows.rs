use super::windows_holders;
use super::{MonitorUpdates, metrics, publish, publish_error, timestamp, windows_metrics};
use base64::{Engine, engine::general_purpose::STANDARD};
use futures_util::StreamExt;
use serde_json::Value;
use std::{process::Stdio, time::Duration};
use tokio::{
    io::AsyncWriteExt,
    process::{Child, ChildStdin, ChildStdout, Command},
    sync::watch,
    time,
};
use tokio_util::codec::{FramedRead, LinesCodec};
use tokio_util::task::AbortOnDropHandle;

const SAMPLE_SCRIPT: &str = include_str!("../../src/collectors/windows-sample.ps1");
const SAMPLE_MARKER: &str = "===SAMPLE===";
const STATICS_REFRESH_TICKS: u32 = 30;
const HOLDER_EVERY_SAMPLES: usize = 5;
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

fn command(program: &str) -> Command {
    let mut command = Command::new(program);
    command
        .creation_flags(CREATE_NO_WINDOW)
        .env_remove("GUIHTOP_WEB_AUTH")
        .kill_on_drop(true);
    command
}

struct Worker {
    _child: Child,
    input: ChildStdin,
    output: FramedRead<ChildStdout, LinesCodec>,
}

impl Worker {
    fn start() -> Result<Self, String> {
        // The encoded script is the command itself. Stdin stays open for sample requests.
        let script: Vec<u8> = SAMPLE_SCRIPT
            .encode_utf16()
            .flat_map(u16::to_le_bytes)
            .collect();
        let mut child = command("powershell.exe")
            .args([
                "-NoProfile",
                "-NonInteractive",
                "-NoLogo",
                "-EncodedCommand",
            ])
            .arg(STANDARD.encode(script))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|err| format!("Could not start Windows sampler: {err}"))?;
        let input = child
            .stdin
            .take()
            .ok_or("Windows sampler input unavailable")?;
        let stdout = child
            .stdout
            .take()
            .ok_or("Windows sampler output unavailable")?;
        Ok(Self {
            _child: child,
            input,
            output: FramedRead::new(stdout, LinesCodec::new_with_max_length(4 * 1024 * 1024)),
        })
    }

    async fn request(&mut self, full: bool) -> Result<Value, String> {
        self.request_line(if full {
            &b"FULL\n"[..]
        } else {
            &b"DELTA\n"[..]
        })
        .await
    }

    async fn request_line(&mut self, line: &[u8]) -> Result<Value, String> {
        self.input
            .write_all(line)
            .await
            .map_err(|err| format!("Could not request a Windows sample: {err}"))?;
        while let Some(line) = self.output.next().await {
            let line = line.map_err(|err| format!("Could not read the Windows sample: {err}"))?;
            if let Some(sample) = line.strip_prefix(SAMPLE_MARKER) {
                return serde_json::from_str(sample)
                    .map_err(|err| format!("Invalid Windows sample: {err}"));
            }
        }
        Err("Windows sampler closed its output".into())
    }
}

async fn gpus() -> Vec<Value> {
    let result = time::timeout(
        Duration::from_secs(5),
        command("nvidia-smi")
            .args([
                "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ])
            .stdin(Stdio::null())
            .output(),
    )
    .await;
    let Ok(Ok(output)) = result else {
        return Vec::new();
    };
    if !output.status.success() {
        return Vec::new();
    }
    String::from_utf8_lossy(&output.stdout)
        .trim()
        .lines()
        .enumerate()
        .filter_map(|(index, row)| {
            let mut fields = row.split(',').map(str::trim);
            Some(metrics::gpu_csv_reading(
                index,
                fields.next()?,
                fields.next()?,
                fields.next()?,
                fields.next()?,
                fields.next()?,
            ))
        })
        .collect()
}

pub(super) async fn sample(
    labels: &watch::Receiver<Vec<String>>,
    updates: &MonitorUpdates,
    sampled: &mut bool,
) -> Result<(), String> {
    let mut worker = Worker::start()?;
    let mut previous = Value::Null;
    let mut statics = Value::Null;
    let mut ticks = 0;
    let mut holders: Option<Vec<Value>> = None;
    let mut holder_worker: Option<Worker> = None;
    let mut holder_task: Option<AbortOnDropHandle<(Option<Worker>, Vec<Value>)>> = None;
    let mut samples: usize = 0;
    loop {
        let ts = timestamp();
        let next_tick = time::Instant::now() + Duration::from_secs(1);
        let full = statics.is_null() || ticks == 0;
        let (result, mut gpus) = tokio::select! {
            _ = updates.states.closed() => return Ok(()),
            tick = async {
                tokio::join!(time::timeout(Duration::from_secs(15), worker.request(full)), gpus())
            } => tick,
        };
        // A timed out reply can arrive during the next request. Drop the worker to discard it.
        let mut sample = result.map_err(|_| "Windows sampler timed out")??;
        if let Some(error) = sample["error"].as_str() {
            publish_error(updates, &labels.borrow(), ts, error);
        } else if !sample["cpu"].is_array() || !sample["os"].is_object() {
            return Err("Windows sampler returned an incomplete sample".into());
        } else {
            if let Some(next) = sample
                .as_object_mut()
                .and_then(|sample| sample.remove("statics"))
            {
                statics = next;
            }
            samples += 1;
            if holder_task.as_ref().is_some_and(|task| task.is_finished())
                && let Some(task) = holder_task.take()
                && let Ok((worker, next)) = task.await
            {
                holder_worker = worker;
                holders = Some(next);
            }
            if !gpus.is_empty()
                && holder_task.is_none()
                && (samples - 1).is_multiple_of(HOLDER_EVERY_SAMPLES)
            {
                let worker = match holder_worker.take() {
                    Some(worker) => Some(worker),
                    None => Worker::start().ok(),
                };
                if let Some(mut worker) = worker {
                    holder_task = Some(AbortOnDropHandle::new(tokio::spawn(async move {
                        let mut healthy = true;
                        let next = windows_holders::collect(async {
                            match time::timeout(
                                Duration::from_secs(15),
                                worker.request_line(b"GPUMEM\n"),
                            )
                            .await
                            {
                                Ok(Ok(reply)) => Ok(reply),
                                Ok(Err(error)) => {
                                    healthy = false;
                                    Err(error)
                                }
                                Err(_) => {
                                    healthy = false;
                                    Err("GPUMEM timed out".to_string())
                                }
                            }
                        })
                        .await;
                        (healthy.then_some(worker), next)
                    })));
                }
            }
            if let Some(holders) = &holders {
                windows_holders::attach(&mut gpus, holders);
            }
            {
                let labels = labels.borrow();
                let label = labels.first().ok_or("No remaining hosts")?;
                publish(
                    updates,
                    &labels,
                    windows_metrics::payload(label, ts, &sample, &previous, &statics, gpus),
                );
            }
            previous = sample;
            ticks = (ticks + 1) % STATICS_REFRESH_TICKS;
            *sampled = true;
        }
        tokio::select! {
            _ = updates.states.closed() => return Ok(()),
            _ = time::sleep_until(next_tick) => {}
        }
    }
}
