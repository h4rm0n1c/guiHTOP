//! VRAM holders on remote Linux hosts: port of Electron's `collectLinux`
//! (`src/collectors/gpu-holders.js`). One SSH command gathers compute apps, GPU uuids, holder
//! command lines and the Ollama / LM Studio listings; then each top holder that serves HTTP is
//! asked what it has loaded, also over SSH (curl on the remote host, so only 127.0.0.1 there).

use crate::{
    gpu_holders::{self, App, Class, Probe},
    metrics::GpuHolders,
    ssh_transport::{self, Session},
};
use serde_json::Value;
use std::{collections::HashMap, sync::Arc, time::Duration};
use tokio_util::task::AbortOnDropHandle;

const REFRESH_TICKS: usize = 5;
const PROBE_TIMEOUT: Duration = Duration::from_secs(10);
const RUNTIME_PROBE_TIMEOUT: Duration = Duration::from_secs(3);
const OUTPUT_LIMIT: usize = 512 * 1024;

pub(super) struct RemoteHolders {
    session: Arc<Session>,
    command: Arc<str>,
    tick: usize,
    pending: Option<AbortOnDropHandle<Result<GpuHolders, String>>>,
    cache: GpuHolders,
}

/// The holder command. Keeps a driver-stalled probe from accumulating across reconnects with its
/// own lock, independent of the core sampler lock; a held lock exits 75, which the caller treats
/// as a failure that keeps the cached holders. Every nvidia-smi call has its own time limit and
/// every section is guarded so the script exits 0 with whatever it could read.
pub(super) fn holder_command(lock_id: &str) -> String {
    format!(
        r#"export LC_ALL=C
if command -v flock >/dev/null 2>&1; then
    exec 9>>"/tmp/guihtop-{lock_id}-$(id -u).holders.lock"
    flock -n 9 || exit 75
fi
echo "===APPS==="; timeout -k 1 3 nvidia-smi --query-compute-apps=pid,process_name,used_memory,gpu_uuid --format=csv,noheader,nounits 2>/dev/null || true
echo "===GPUS==="; timeout -k 1 3 nvidia-smi --query-gpu=index,uuid --format=csv,noheader 2>/dev/null || true
echo "===CMDLINES==="; for p in $(timeout -k 1 3 nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do echo "===PID $p"; tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null; echo; done
echo "===OLLAMA==="; curl -s -m 1 http://127.0.0.1:11434/api/ps 2>/dev/null || true
echo "===LMSTUDIO==="; curl -s -m 1 http://127.0.0.1:1234/api/v1/models 2>/dev/null || true
exit 0"#
    )
}

/// The remote shell command for one runtime probe. Exactly:
/// `format!("curl -s -m 1 'http://127.0.0.1:{port}{}' 2>/dev/null || true", probe.path())`.
/// The port is a u16 and the path a fixed constant, so nothing from process output reaches it.
pub(super) fn probe_command(probe: Probe, port: u16) -> String {
    format!(
        "curl -s -m 1 'http://127.0.0.1:{port}{}' 2>/dev/null || true",
        probe.path()
    )
}

/// What to ask after the holder command, and everything needed to build the holders.
#[derive(Debug, Default)]
pub(super) struct Plan {
    pub top: HashMap<usize, App>,
    pub gpu_index: HashMap<String, usize>,
    pub classes: HashMap<u32, Class>,
    /// One entry per distinct pid that needs a probe: (pid, probe, port). A process that tops
    /// several GPUs is probed once.
    pub probes: Vec<(u32, Probe, u16)>,
    pub ollama_ps: Option<Value>,
    pub lmstudio: Option<Value>,
}

/// Build the plan from the holder command output:
/// parsed = gpu_holders::parse_holder_output(text); top = gpu_holders::pick_top(&parsed.apps,
/// &parsed.gpu_index). For each app in top (iterate top sorted by GPU index ascending so the
/// probe order is stable), skip pids already in `classes`; otherwise class =
/// gpu_holders::classify(parsed.cmdlines.get(&pid) as &str or "", &app.process_name), insert it,
/// and when gpu_holders::probe_for(&class) is Some((probe, port)) push (pid, probe, port) to
/// `probes`. gpu_index, ollama_ps and lmstudio are moved over from `parsed`.
pub(super) fn plan(text: &str) -> Plan {
    let parsed = gpu_holders::parse_holder_output(text);
    let top = gpu_holders::pick_top(&parsed.apps, &parsed.gpu_index);
    let mut indices: Vec<usize> = top.keys().copied().collect();
    indices.sort_unstable();
    let mut classes = HashMap::new();
    let mut probes = Vec::new();
    for index in indices {
        let app = &top[&index];
        if classes.contains_key(&app.pid) {
            continue;
        }
        let cmdline = parsed.cmdlines.get(&app.pid).map_or("", String::as_str);
        let class = gpu_holders::classify(cmdline, &app.process_name);
        if let Some((probe, port)) = gpu_holders::probe_for(&class) {
            probes.push((app.pid, probe, port));
        }
        classes.insert(app.pid, class);
    }
    Plan {
        top,
        gpu_index: parsed.gpu_index,
        classes,
        probes,
        ollama_ps: parsed.ollama_ps,
        lmstudio: parsed.lmstudio,
    }
}

/// Turn a plan plus the probe replies (pid -> parsed JSON) into holders keyed by GPU uuid:
/// holders = gpu_holders::build_holders(&plan.top, plan.gpu_index.len(), &plan.classes, &replies,
/// plan.ollama_ps.as_ref(), plan.lmstudio.as_ref()); then for every (uuid, index) in
/// plan.gpu_index where holders[index] exists and is not null, insert uuid -> that holder.
/// GPUs with no holder are simply absent (metrics::parse turns a missing uuid into null).
pub(super) fn finish(plan: Plan, replies: HashMap<u32, Value>) -> GpuHolders {
    let holders = gpu_holders::build_holders(
        &plan.top,
        plan.gpu_index.len(),
        &plan.classes,
        &replies,
        plan.ollama_ps.as_ref(),
        plan.lmstudio.as_ref(),
    );
    plan.gpu_index
        .iter()
        .filter_map(|(uuid, &index)| {
            holders
                .get(index)
                .filter(|holder| !holder.is_null())
                .map(|holder| (uuid.clone(), holder.clone()))
        })
        .collect()
}

/// Run the whole refresh on the session:
/// 1. output = ssh_transport::command_output(session, command, PROBE_TIMEOUT, OUTPUT_LIMIT,
///    "SSH GPU holder query").await? (an Err propagates: the caller keeps its cache).
/// 2. plan = plan(&String::from_utf8_lossy(&output)).
/// 3. Run every plan.probes entry concurrently with futures_util::future::join_all: each calls
///    ssh_transport::command_output(session, &probe_command(probe, port),
///    RUNTIME_PROBE_TIMEOUT, OUTPUT_LIMIT, "SSH GPU runtime probe"); a reply whose lossy UTF-8
///    text parses with serde_json::from_str::<Value> goes into replies under pid; errors and bad
///    JSON are ignored.
/// 4. Ok(finish(plan, replies)).
async fn collect(session: &Session, command: &str) -> Result<GpuHolders, String> {
    let output = ssh_transport::command_output(
        session,
        command,
        PROBE_TIMEOUT,
        OUTPUT_LIMIT,
        "SSH GPU holder query",
    )
    .await?;
    let plan = plan(&String::from_utf8_lossy(&output));
    let probes = plan.probes.iter().map(|&(pid, probe, port)| async move {
        let reply = ssh_transport::command_output(
            session,
            &probe_command(probe, port),
            RUNTIME_PROBE_TIMEOUT,
            OUTPUT_LIMIT,
            "SSH GPU runtime probe",
        )
        .await;
        (pid, reply)
    });
    let replies = futures_util::future::join_all(probes)
        .await
        .into_iter()
        .filter_map(|(pid, reply)| {
            let bytes = reply.ok()?;
            let value = serde_json::from_str::<Value>(&String::from_utf8_lossy(&bytes)).ok()?;
            Some((pid, value))
        })
        .collect();
    Ok(finish(plan, replies))
}

impl RemoteHolders {
    pub(super) fn new(session: Session, lock_id: &str) -> Self {
        Self {
            session: Arc::new(session),
            command: holder_command(lock_id).into(),
            tick: 0,
            pending: None,
            cache: GpuHolders::new(),
        }
    }

    pub(super) async fn cache(&mut self) -> &GpuHolders {
        if let Some(task) = self.pending.take_if(|task| task.is_finished())
            && let Ok(Ok(holders)) = task.await
        {
            self.cache = holders;
        }
        &self.cache
    }

    pub(super) fn refresh(&mut self) {
        let due = self.tick == 0;
        self.tick = (self.tick + 1) % REFRESH_TICKS;
        if !due || self.pending.is_some() {
            return;
        }
        let session = Arc::clone(&self.session);
        let command = Arc::clone(&self.command);
        self.pending = Some(AbortOnDropHandle::new(tokio::spawn(async move {
            collect(&session, &command).await
        })));
    }
}

#[cfg(test)]
#[path = "remote_holders_tests.rs"]
mod tests;
