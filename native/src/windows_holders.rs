//! Windows VRAM holder collection: port of `collectWindows` in Electron's
//! `src/collectors/gpu-holders.js`. Joins nvidia-smi's compute apps with the per-process
//! dedicated-memory counters from the PowerShell sampler's GPUMEM request, then asks the local
//! model servers what they have loaded. Every failure degrades to "no holder", never an error.

use crate::gpu_holders::{self, Class};
use serde_json::Value;
use std::{collections::HashMap, future::Future, process::Stdio, time::Duration};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpStream,
    process::Command,
    time,
};

const HTTP_TIMEOUT: Duration = Duration::from_secs(1);
const HTTP_BODY_LIMIT: usize = 4 * 1024 * 1024;
const NVIDIA_SMI_TIMEOUT: Duration = Duration::from_secs(5);
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// Split a raw HTTP/1.x response into its body text.
/// - The head ends at the first "\r\n\r\n"; no such separator => Err("bad HTTP response").
/// - Status line = the head's first line, "HTTP/1.x NNN reason"; the second space-separated token
///   must parse as u16 in 200..=299, else Err(format!("HTTP {code}")) (or Err("bad HTTP
///   response") when it does not parse).
/// - When any header line, compared case-insensitively after trimming, is
///   "transfer-encoding: chunked" (the name before ':' is "transfer-encoding" and the value
///   contains "chunked"), the body is decode_chunked(rest) (None => Err("bad chunked body")).
///   Otherwise the body is everything after the separator.
/// - Return String::from_utf8_lossy(body).into_owned().
fn parse_response(raw: &[u8]) -> Result<String, String> {
    let bad = || "bad HTTP response".to_string();
    let sep = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(bad)?;
    let head = String::from_utf8_lossy(&raw[..sep]);
    let body = &raw[sep + 4..];
    let mut lines = head.split("\r\n");
    let status = lines.next().unwrap_or("");
    let code: u16 = status
        .split(' ')
        .nth(1)
        .and_then(|token| token.parse().ok())
        .ok_or_else(bad)?;
    if !(200..=299).contains(&code) {
        return Err(format!("HTTP {code}"));
    }
    let chunked = lines.any(|line| {
        line.split_once(':').is_some_and(|(name, value)| {
            name.trim().eq_ignore_ascii_case("transfer-encoding")
                && value.to_ascii_lowercase().contains("chunked")
        })
    });
    let payload = if chunked {
        decode_chunked(body).ok_or_else(|| "bad chunked body".to_string())?
    } else {
        body.to_vec()
    };
    Ok(String::from_utf8_lossy(&payload).into_owned())
}

/// Decode an HTTP chunked body: repeat { a line of hex digits (anything from ';' on is an
/// extension and ignored, surrounding whitespace trimmed) ending in "\r\n"; that many bytes;
/// "\r\n" }. A size of 0 ends the body (trailers after it are ignored). None for a missing CRLF,
/// a non-hex size, or a chunk longer than the remaining input.
fn decode_chunked(body: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    let mut pos = 0;
    loop {
        let rest = body.get(pos..)?;
        let line_end = pos + rest.windows(2).position(|w| w == b"\r\n")?;
        let size_line = std::str::from_utf8(&body[pos..line_end]).ok()?;
        let size_text = size_line.split(';').next()?.trim();
        if size_text.is_empty() || !size_text.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        let size = usize::from_str_radix(size_text, 16).ok()?;
        pos = line_end + 2;
        if size == 0 {
            return Some(out);
        }
        let data_end = pos.checked_add(size)?;
        let chunk = body.get(pos..data_end)?;
        if body.get(data_end..data_end + 2) != Some(&b"\r\n"[..]) {
            return None;
        }
        out.extend_from_slice(chunk);
        pos = data_end + 2;
    }
}

/// GET http://127.0.0.1:{port}{path} and return the body text on a 2xx status.
/// Port 0 => Err("invalid port: 0"). Connect with TcpStream::connect(("127.0.0.1", port)), write
/// exactly "GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAccept: application/json\r\n
/// Connection: close\r\n\r\n" (no space after the first "\r\n"; one header per line), then read
/// until EOF into a Vec<u8>. If the response grows past HTTP_BODY_LIMIT bytes,
/// Err("HTTP response too large"). The whole exchange (connect + write + read) is wrapped in
/// time::timeout(HTTP_TIMEOUT); elapsed => Err("http timeout"). IO errors => Err(err.to_string()).
/// Then parse_response.
pub(crate) async fn http_get(port: u16, path: &str) -> Result<String, String> {
    if port == 0 {
        return Err("invalid port: 0".to_string());
    }
    let request = format!(
        "GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAccept: application/json\r\nConnection: close\r\n\r\n"
    );
    let exchange = async {
        let mut stream = TcpStream::connect(("127.0.0.1", port))
            .await
            .map_err(|e| e.to_string())?;
        stream
            .write_all(request.as_bytes())
            .await
            .map_err(|e| e.to_string())?;
        let mut raw = Vec::new();
        let mut buf = [0u8; 8192];
        loop {
            let n = stream.read(&mut buf).await.map_err(|e| e.to_string())?;
            if n == 0 {
                break;
            }
            raw.extend_from_slice(&buf[..n]);
            if raw.len() > HTTP_BODY_LIMIT {
                return Err("HTTP response too large".to_string());
            }
        }
        Ok::<Vec<u8>, String>(raw)
    };
    let raw = time::timeout(HTTP_TIMEOUT, exchange)
        .await
        .map_err(|_| "http timeout".to_string())??;
    parse_response(&raw)
}

/// Run `nvidia-smi` with `args`: tokio Command with `.creation_flags(CREATE_NO_WINDOW)`,
/// `.kill_on_drop(true)`, stdin null, stdout piped, stderr null, `.output()` inside
/// time::timeout(NVIDIA_SMI_TIMEOUT). Ok(stdout as lossy UTF-8) only when it ran, did not time out
/// and exited with success; otherwise Err with a short message.
async fn nvidia_smi(args: &[&str]) -> Result<String, String> {
    let mut command = Command::new("nvidia-smi");
    command
        .args(args)
        .creation_flags(CREATE_NO_WINDOW)
        .kill_on_drop(true)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    let output = time::timeout(NVIDIA_SMI_TIMEOUT, command.output())
        .await
        .map_err(|_| "nvidia-smi timed out".to_string())?
        .map_err(|e| e.to_string())?;
    if !output.status.success() {
        return Err(format!("nvidia-smi exited with {}", output.status));
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

/// One holder per GPU (Value::Null where nothing holds memory), as Electron's collectWindows:
/// 1. Run both queries concurrently with tokio::join!:
///    nvidia_smi(&["--query-compute-apps=pid,process_name,used_memory,gpu_uuid",
///    "--format=csv,noheader,nounits"]) and
///    nvidia_smi(&["--query-gpu=index,uuid", "--format=csv,noheader"]).
///    If either is Err, return Vec::new().
/// 2. Only then await `gpumem` (the sampler's GPUMEM reply). Ok(reply) =>
///    gpu_holders::parse_gpumem(&reply); Err(_) => two empty maps.
/// 3. apps = gpu_holders::parse_apps_csv(apps text); gpu_index = gpu_holders::parse_gpus_csv(gpus
///    text); gpu_holders::apply_gpumem(&mut apps, &mem); top = gpu_holders::pick_top(&apps,
///    &gpu_index). If top is empty, return vec![Value::Null; gpu_index.len()].
/// 4. For each app in top.values() whose pid is not yet in `classes`: class =
///    gpu_holders::classify(cmd.get(&pid) as &str or "", &app.process_name); insert into
///    `classes: HashMap<u32, Class>`. Note whether any class has program "Ollama" or "LM Studio".
/// 5. Concurrently (futures_util::future::join_all over boxed futures, or one join_all for the
///    probes plus tokio::join! with the two optional lookups) run:
///    - for each (pid, class) with gpu_holders::probe_for(class) == Some((probe, port)):
///      http_get(port, probe.path()); a body that parses with serde_json::from_str::<Value> is
///      stored in `probes: HashMap<u32, Value>` under pid; errors and bad JSON are ignored.
///    - if any Ollama: http_get(11434, "/api/ps") parsed as JSON => ollama_ps (None on failure).
///    - if any LM Studio: http_get(1234, "/api/v1/models") parsed => lmstudio (None on failure).
/// 6. Return gpu_holders::build_holders(&top, gpu_index.len(), &classes, &probes,
///    ollama_ps.as_ref(), lmstudio.as_ref()).
pub(crate) async fn collect(gpumem: impl Future<Output = Result<Value, String>>) -> Vec<Value> {
    let (apps_text, gpus_text) = tokio::join!(
        nvidia_smi(&[
            "--query-compute-apps=pid,process_name,used_memory,gpu_uuid",
            "--format=csv,noheader,nounits",
        ]),
        nvidia_smi(&["--query-gpu=index,uuid", "--format=csv,noheader"]),
    );
    let (Ok(apps_text), Ok(gpus_text)) = (apps_text, gpus_text) else {
        return Vec::new();
    };

    let (mem, cmd) = match gpumem.await {
        Ok(reply) => gpu_holders::parse_gpumem(&reply),
        Err(_) => (HashMap::new(), HashMap::new()),
    };
    let mut apps = gpu_holders::parse_apps_csv(&apps_text);
    let gpu_index = gpu_holders::parse_gpus_csv(&gpus_text);
    gpu_holders::apply_gpumem(&mut apps, &mem);
    let top = gpu_holders::pick_top(&apps, &gpu_index);
    if top.is_empty() {
        return vec![Value::Null; gpu_index.len()];
    }

    let mut classes: HashMap<u32, Class> = HashMap::new();
    let mut any_ollama = false;
    let mut any_lm_studio = false;
    for app in top.values() {
        if classes.contains_key(&app.pid) {
            continue;
        }
        let cmdline = cmd.get(&app.pid).map_or("", String::as_str);
        let class = gpu_holders::classify(cmdline, &app.process_name);
        any_ollama |= class.program == "Ollama";
        any_lm_studio |= class.program == "LM Studio";
        classes.insert(app.pid, class);
    }

    let probe_calls = classes.iter().filter_map(|(&pid, class)| {
        let (probe, port) = gpu_holders::probe_for(class)?;
        Some(async move { (pid, http_get(port, probe.path()).await) })
    });
    let ollama_call = async {
        if !any_ollama {
            return None;
        }
        let body = http_get(11434, "/api/ps").await.ok()?;
        serde_json::from_str::<Value>(&body).ok()
    };
    let lm_studio_call = async {
        if !any_lm_studio {
            return None;
        }
        let body = http_get(1234, "/api/v1/models").await.ok()?;
        serde_json::from_str::<Value>(&body).ok()
    };
    let (probe_replies, ollama_ps, lmstudio) = tokio::join!(
        futures_util::future::join_all(probe_calls),
        ollama_call,
        lm_studio_call,
    );
    let probes: HashMap<u32, Value> = probe_replies
        .into_iter()
        .filter_map(|(pid, body)| Some((pid, serde_json::from_str(&body.ok()?).ok()?)))
        .collect();

    gpu_holders::build_holders(
        &top,
        gpu_index.len(),
        &classes,
        &probes,
        ollama_ps.as_ref(),
        lmstudio.as_ref(),
    )
}

/// Put cached holders on GPU readings: gpus[i]["holder"] = holders[i].clone(), or Value::Null when
/// holders has no element i. Only call this when a holder cache exists.
pub(crate) fn attach(gpus: &mut [Value], holders: &[Value]) {
    for (index, gpu) in gpus.iter_mut().enumerate() {
        let holder = holders.get(index).cloned().unwrap_or(Value::Null);
        if let Some(object) = gpu.as_object_mut() {
            object.insert("holder".to_string(), holder);
        }
    }
}

#[cfg(test)]
#[path = "windows_holders_tests.rs"]
mod tests;
