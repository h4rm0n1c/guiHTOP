//! VRAM holder attribution: the single process holding the most memory on each GPU, and what it
//! is running. Port of Electron's `src/collectors/gpu-holders.js`. Pure functions only: the
//! callers run nvidia-smi, the PowerShell GPUMEM request and the HTTP probes, then feed the text
//! and JSON in here. Nothing in this module may panic on malformed input.

#![allow(dead_code)]

use serde_json::{Value, json};
use std::collections::HashMap;

const MIB: f64 = 1024.0 * 1024.0;

/// One row of `nvidia-smi --query-compute-apps=pid,process_name,used_memory,gpu_uuid`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct App {
    pub pid: u32,
    pub process_name: String,
    /// Bytes, or None when nvidia-smi printed something that is not a number (e.g. `[N/A]`).
    pub used_bytes: Option<f64>,
    pub gpu_uuid: String,
}

/// What a holder process is running, decided from its command line.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Class {
    /// "Ollama", "LM Studio", "llama.cpp", "ComfyUI", "SD WebUI", or the process base name.
    pub program: String,
    /// "llm", "sd" or "other".
    pub kind: &'static str,
    /// The port the runtime listens on. May be out of range (e.g. 70000); see `probe_for`.
    pub port: Option<u32>,
    pub model_arg: Option<String>,
    pub ctx_arg: Option<String>,
}

/// The HTTP probe a holder needs, sent by the caller to `http://127.0.0.1:<port><path>`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Probe {
    LlamaProps,
    ComfyHistory,
    SdOptions,
}

impl Probe {
    /// LlamaProps => "/props", ComfyHistory => "/history?max_items=1",
    /// SdOptions => "/sdapi/v1/options".
    pub(crate) fn path(self) -> &'static str {
        match self {
            Probe::LlamaProps => "/props",
            Probe::ComfyHistory => "/history?max_items=1",
            Probe::SdOptions => "/sdapi/v1/options",
        }
    }
}

/// Sections of the Linux holder command output (see `parse_holder_output`).
#[derive(Debug, Default)]
pub(crate) struct Parsed {
    pub apps: Vec<App>,
    pub gpu_index: HashMap<String, usize>,
    pub cmdlines: HashMap<u32, String>,
    pub ollama_ps: Option<Value>,
    pub lmstudio: Option<Value>,
}

/// One App per line of `text` (split on '\n'). Split the line on ',' and trim every part; skip
/// lines with fewer than 4 parts. parts[0] must parse as an integer >= 1 (u32) or the line is
/// skipped. process_name = parts[1]. used_bytes = parts[2] parsed as a finite f64 times 1048576
/// (an empty parts[2] counts as 0.0; anything unparseable such as "[N/A]" gives None).
/// gpu_uuid = parts[3].
pub(crate) fn parse_apps_csv(text: &str) -> Vec<App> {
    text.split('\n').filter_map(parse_app_line).collect()
}

fn parse_app_line(line: &str) -> Option<App> {
    let parts: Vec<&str> = line.split(',').map(str::trim).collect();
    if parts.len() < 4 {
        return None;
    }
    let pid = parts[0].parse::<u32>().ok().filter(|p| *p >= 1)?;
    let used_bytes = if parts[2].is_empty() {
        Some(0.0)
    } else {
        parts[2]
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite())
            .map(|v| v * MIB)
    };
    Some(App {
        pid,
        process_name: parts[1].to_string(),
        used_bytes,
        gpu_uuid: parts[3].to_string(),
    })
}

/// Map GPU uuid -> index from `nvidia-smi --query-gpu=index,uuid --format=csv,noheader`.
/// Per '\n' line: split on ',', trim parts, skip lines with fewer than 2 parts; parts[0] must
/// parse as usize or the line is skipped; insert parts[1] -> index.
pub(crate) fn parse_gpus_csv(text: &str) -> HashMap<String, usize> {
    text.split('\n')
        .filter_map(|line| {
            let parts: Vec<&str> = line.split(',').map(str::trim).collect();
            if parts.len() < 2 {
                return None;
            }
            let index = parts[0].parse::<usize>().ok()?;
            Some((parts[1].to_string(), index))
        })
        .collect()
}

/// Split the Linux holder output into its five sections. Markers are the literal strings
/// "===APPS===", "===GPUS===", "===CMDLINES===", "===OLLAMA===", "===LMSTUDIO===". For each
/// marker take the FIRST occurrence (str::find); missing markers have no section. Order the found
/// markers by position; a section's text runs from just after its marker to the start of the next
/// found marker (or end of text); then remove ONE leading "\n" or "\r\n" if present.
///
/// apps = parse_apps_csv(APPS section or ""), gpu_index = parse_gpus_csv(GPUS or "").
///
/// cmdlines from the CMDLINES section, walking its '\n'-separated lines with a current pid
/// (initially none) and a buffer of lines:
/// - a line that is "===PID" + one or more whitespace + one or more ASCII digits + optional
///   trailing whitespace, and nothing else: flush, then current pid = those digits.
/// - otherwise a line starting with "===PID" (e.g. "===PID [N/A]"): flush, current pid = none.
/// - otherwise, if there is a current pid, push the line to the buffer.
/// - after the last line, flush.
///
/// flush = if there is a current pid, insert pid -> buffer joined with "\n" then trimmed; then
/// clear the current pid and the buffer.
///
/// ollama_ps / lmstudio = serde_json::from_str of the OLLAMA / LMSTUDIO section, None when the
/// section is missing, empty, or not valid JSON.
pub(crate) fn parse_holder_output(text: &str) -> Parsed {
    const MARKERS: [&str; 5] = [
        "===APPS===",
        "===GPUS===",
        "===CMDLINES===",
        "===OLLAMA===",
        "===LMSTUDIO===",
    ];
    let mut found: Vec<(usize, &str)> = MARKERS
        .iter()
        .filter_map(|m| text.find(*m).map(|p| (p, *m)))
        .collect();
    found.sort_unstable();
    let apps = parse_apps_csv(section(text, &found, "===APPS===").unwrap_or(""));
    let gpu_index = parse_gpus_csv(section(text, &found, "===GPUS===").unwrap_or(""));
    let cmdlines = parse_cmdlines(section(text, &found, "===CMDLINES===").unwrap_or(""));
    let ollama_ps =
        section(text, &found, "===OLLAMA===").and_then(|s| serde_json::from_str::<Value>(s).ok());
    let lmstudio =
        section(text, &found, "===LMSTUDIO===").and_then(|s| serde_json::from_str::<Value>(s).ok());
    Parsed {
        apps,
        gpu_index,
        cmdlines,
        ollama_ps,
        lmstudio,
    }
}

fn section<'a>(text: &'a str, found: &[(usize, &str)], marker: &str) -> Option<&'a str> {
    let idx = found.iter().position(|(_, m)| *m == marker)?;
    let (pos, m) = found[idx];
    let start = pos + m.len();
    let end = found.get(idx + 1).map_or(text.len(), |(p, _)| *p);
    let raw = text.get(start..end.max(start)).unwrap_or("");
    Some(strip_leading_newline(raw))
}

fn strip_leading_newline(s: &str) -> &str {
    s.strip_prefix("\r\n")
        .or_else(|| s.strip_prefix('\n'))
        .unwrap_or(s)
}

fn parse_cmdlines(text: &str) -> HashMap<u32, String> {
    let mut out = HashMap::new();
    let mut pid: Option<u32> = None;
    let mut buf: Vec<&str> = Vec::new();
    for line in text.split('\n') {
        if let Some(rest) = line.strip_prefix("===PID") {
            flush_cmdline(&mut out, &mut pid, &mut buf);
            pid = pid_marker(rest);
        } else if pid.is_some() {
            buf.push(line);
        }
    }
    flush_cmdline(&mut out, &mut pid, &mut buf);
    out
}

fn flush_cmdline(out: &mut HashMap<u32, String>, pid: &mut Option<u32>, buf: &mut Vec<&str>) {
    if let Some(p) = pid.take() {
        out.insert(p, buf.join("\n").trim().to_string());
    }
    buf.clear();
}

/// The digits after "===PID" when `rest` is one or more whitespace, digits, optional whitespace.
fn pid_marker(rest: &str) -> Option<u32> {
    let body = rest.trim_start();
    if body.len() == rest.len() {
        return None;
    }
    let digits = body.trim_end();
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits.parse().ok()
}

/// Last path component, splitting on both '/' and '\\'. None for an empty input or an empty last
/// component ("dir/" -> None).
pub(crate) fn base_name(path: &str) -> Option<String> {
    let last = path.rsplit(['/', '\\']).next()?;
    (!last.is_empty()).then(|| last.to_string())
}

/// JavaScript parseInt(v, 10) on the trimmed-start string: optional leading '+' or '-', then the
/// longest run of ASCII digits; None when there are no digits. "8192" -> 8192, "8192abc" -> 8192,
/// "abc" -> None.
pub(crate) fn to_int(value: &str) -> Option<i64> {
    let s = value.trim_start();
    let (negative, rest) = if let Some(r) = s.strip_prefix('-') {
        (true, r)
    } else {
        (false, s.strip_prefix('+').unwrap_or(s))
    };
    let digits = rest
        .find(|c: char| !c.is_ascii_digit())
        .map_or(rest, |i| &rest[..i]);
    if digits.is_empty() {
        return None;
    }
    let n = digits.parse::<i64>().ok()?;
    Some(if negative { -n } else { n })
}

/// Value of a command-line flag. For each flag in `flags`, in order, scan `cmdline` left to right
/// for the first position p where ALL of these hold, and return its value:
/// - `cmdline[p..]` starts with the flag, and p == 0 or the char before p is whitespace;
/// - right after the flag comes either '=' (exactly one char consumed) or a run of one or more
///   whitespace chars (all consumed);
/// - then a value, tried in this order:
///   1. '"' followed by any chars up to the next '"' (which must exist): value is the text between
///      the quotes (may be empty);
///   2. '\'' likewise with single quotes;
///   3. a run of one or more non-whitespace chars (this includes an unclosed quote char).
///
/// If no value form matches at p, keep scanning from p + 1. If the flag never matches, try the
/// next flag. None if no flag matches.
/// Examples: ("-m \"/a b/c.gguf\" -c 1", ["-m"]) -> "/a b/c.gguf";
/// ("--model=/m/x.gguf", ["-m","--model"]) -> "/m/x.gguf" ("-m" never matches: in "--model" the
/// "-m" at index 1 is preceded by '-', not whitespace);
/// ("llama-server --mmproj /p/proj.gguf -m /p/model.gguf", ["-m","--model"]) -> "/p/model.gguf".
pub(crate) fn flag_value(cmdline: &str, flags: &[&str]) -> Option<String> {
    flags.iter().find_map(|flag| flag_value_of(cmdline, flag))
}

fn flag_value_of(cmdline: &str, flag: &str) -> Option<String> {
    for (p, _) in cmdline.char_indices() {
        let Some(after_flag) = cmdline[p..].strip_prefix(flag) else {
            continue;
        };
        let preceded_ok = p == 0
            || cmdline[..p]
                .chars()
                .next_back()
                .is_some_and(char::is_whitespace);
        if !preceded_ok {
            continue;
        }
        let rest = match after_flag.strip_prefix('=') {
            Some(r) => r,
            None => {
                let trimmed = after_flag.trim_start();
                if trimmed.len() == after_flag.len() {
                    continue;
                }
                trimmed
            }
        };
        if let Some(value) = value_at(rest) {
            return Some(value);
        }
    }
    None
}

fn value_at(rest: &str) -> Option<String> {
    for quote in ['"', '\''] {
        if let Some(body) = rest.strip_prefix(quote)
            && let Some(end) = body.find(quote)
        {
            return Some(body[..end].to_string());
        }
    }
    let end = rest.find(char::is_whitespace).unwrap_or(rest.len());
    (end > 0).then(|| rest[..end].to_string())
}

/// True when `haystack` contains `word` with a word boundary on both sides, where a word char is
/// ASCII alphanumeric or '_' (regex `\bword\b`; `word` itself is all word chars).
pub(crate) fn has_word(haystack: &str, word: &str) -> bool {
    let is_word = |c: char| c.is_ascii_alphanumeric() || c == '_';
    haystack.match_indices(word).any(|(i, _)| {
        let before_ok = haystack[..i]
            .chars()
            .next_back()
            .is_none_or(|c| !is_word(c));
        let after_ok = haystack[i + word.len()..]
            .chars()
            .next()
            .is_none_or(|c| !is_word(c));
        before_ok && after_ok
    })
}

/// Port from `--port`: flag_value(cmd, ["--port"]) parsed as u32; when absent, unparseable or 0,
/// return Some(default).
fn port_or(cmd: &str, default: u32) -> Option<u32> {
    let port = flag_value(cmd, &["--port"])
        .and_then(|v| v.parse::<u32>().ok())
        .filter(|p| *p != 0);
    Some(port.unwrap_or(default))
}

/// Classify a holder from its command line (may be "") and nvidia-smi process name.
/// model_path = flag_value(cmdline, ["-m", "--model"]). `lower` = cmdline with the FIRST
/// occurrence of model_path removed (only when model_path is Some and non-empty), lowercased.
/// The program is named from the command, not from where its model file lives. Rules, first match
/// wins, all tested on `lower`:
/// 1. has_word(lower, "ollama") => program "Ollama", kind "llm", port Some(11434),
///    model_arg = flag_value(cmdline, ["--model"]), ctx_arg = flag_value(cmdline, ["--ctx-size"]).
/// 2. contains "lmstudio" or "lm-studio" or "lm studio" => "LM Studio", "llm", Some(1234),
///    model_arg None, ctx_arg None.
/// 3. contains any of "llama-server", "llama_cpp", "llama.cpp", "llamacpp", "llama-cli" =>
///    "llama.cpp", "llm", port_or(cmdline, 8080), model_arg = flag_value(cmdline, ["-m",
///    "--model"]), ctx_arg = flag_value(cmdline, ["-c", "--ctx-size"]).
/// 4. contains "comfy" AND contains "main.py" => "ComfyUI", "sd", port_or(cmdline, 8188), None,
///    None.
/// 5. contains "launch.py" or "webui.py" or "webui-user" => "SD WebUI", "sd",
///    port_or(cmdline, 7860), None, None.
/// 6. otherwise program = base_name(process_name) or "unknown", kind "other", port None, None,
///    None.
pub(crate) fn classify(cmdline: &str, process_name: &str) -> Class {
    let model_path = flag_value(cmdline, &["-m", "--model"]);
    let stripped = match model_path.as_deref() {
        Some(m) if !m.is_empty() => cmdline.replacen(m, "", 1),
        _ => cmdline.to_string(),
    };
    let lower = stripped.to_lowercase();

    if has_word(&lower, "ollama") {
        return Class {
            program: "Ollama".into(),
            kind: "llm",
            port: Some(11434),
            model_arg: flag_value(cmdline, &["--model"]),
            ctx_arg: flag_value(cmdline, &["--ctx-size"]),
        };
    }
    if ["lmstudio", "lm-studio", "lm studio"]
        .into_iter()
        .any(|w| lower.contains(w))
    {
        return Class {
            program: "LM Studio".into(),
            kind: "llm",
            port: Some(1234),
            model_arg: None,
            ctx_arg: None,
        };
    }
    if [
        "llama-server",
        "llama_cpp",
        "llama.cpp",
        "llamacpp",
        "llama-cli",
    ]
    .into_iter()
    .any(|w| lower.contains(w))
    {
        return Class {
            program: "llama.cpp".into(),
            kind: "llm",
            port: port_or(cmdline, 8080),
            model_arg: model_path,
            ctx_arg: flag_value(cmdline, &["-c", "--ctx-size"]),
        };
    }
    if lower.contains("comfy") && lower.contains("main.py") {
        return Class {
            program: "ComfyUI".into(),
            kind: "sd",
            port: port_or(cmdline, 8188),
            model_arg: None,
            ctx_arg: None,
        };
    }
    if ["launch.py", "webui.py", "webui-user"]
        .into_iter()
        .any(|w| lower.contains(w))
    {
        return Class {
            program: "SD WebUI".into(),
            kind: "sd",
            port: port_or(cmdline, 7860),
            model_arg: None,
            ctx_arg: None,
        };
    }
    Class {
        program: base_name(process_name).unwrap_or_else(|| "unknown".to_string()),
        kind: "other",
        port: None,
        model_arg: None,
        ctx_arg: None,
    }
}

/// The probe to run for a class, with its port, only when the port is in 1..=65535:
/// ("llm", "llama.cpp") => LlamaProps; ("sd", "ComfyUI") => ComfyHistory;
/// ("sd", "SD WebUI") => SdOptions; anything else => None.
pub(crate) fn probe_for(class: &Class) -> Option<(Probe, u16)> {
    let probe = match (class.kind, class.program.as_str()) {
        ("llm", "llama.cpp") => Probe::LlamaProps,
        ("sd", "ComfyUI") => Probe::ComfyHistory,
        ("sd", "SD WebUI") => Probe::SdOptions,
        _ => return None,
    };
    let port = u16::try_from(class.port?).ok().filter(|p| *p != 0)?;
    Some((probe, port))
}

/// Strip one trailing model-file extension, case-insensitive: .safetensors .gguf .ckpt .pt .sft
fn strip_model_ext(name: &str) -> &str {
    for ext in [".safetensors", ".gguf", ".ckpt", ".pt", ".sft"] {
        if let Some(cut) = name.len().checked_sub(ext.len())
            && let (Some(head), Some(tail)) = (name.get(..cut), name.get(cut..))
            && tail.eq_ignore_ascii_case(ext)
        {
            return head;
        }
    }
    name
}

/// base_name(value), then strip_model_ext. None if the result is empty.
/// "flux3\\flux3_image_klein_sd_bf16.safetensors" -> "flux3_image_klein_sd_bf16".
pub(crate) fn fmt_node_model_name(value: &str) -> Option<String> {
    let base = base_name(value)?;
    let name = strip_model_ext(&base);
    (!name.is_empty()).then(|| name.to_string())
}

/// base_name(value); then, if it ends with ']' (after trimming trailing whitespace) and contains a
/// '[' with no ']' between that '[' and the end, remove from that '[' to the end and trim trailing
/// whitespace ("v1-5.safetensors [abc123]" -> "v1-5.safetensors"); then strip_model_ext. None if
/// empty.
pub(crate) fn sd_model_name(value: &str) -> Option<String> {
    let base = base_name(value)?;
    let trimmed = base.trim_end();
    let without_hash = trimmed
        .strip_suffix(']')
        .and_then(|inner| {
            let open = inner.rfind('[')?;
            (!inner[open..].contains(']')).then(|| inner[..open].trim_end())
        })
        .unwrap_or(base.as_str());
    let name = strip_model_ext(without_hash);
    (!name.is_empty()).then(|| name.to_string())
}

/// Model name from a ComfyUI `/history?max_items=1` reply. history must be an object with at
/// least one key; entry = the value of its first key (map iteration order). nodes =
/// entry["prompt"][2], which must be an object. Visit the nodes in JavaScript Object.values order:
/// keys that are canonical non-negative integers ("0", "3", "12", not "03") first in ascending
/// numeric order, then the remaining keys in map iteration order. First node whose
/// ["inputs"]["unet_name"] is a string => fmt_node_model_name of it. Otherwise first node whose
/// ["inputs"]["ckpt_name"] is a string => fmt_node_model_name of it. Otherwise None.
pub(crate) fn comfy_model_name(history: &Value) -> Option<String> {
    let (_, entry) = history.as_object()?.iter().next()?;
    let nodes = entry["prompt"][2].as_object()?;

    let mut numbered: Vec<(u64, &Value)> = Vec::new();
    let mut others: Vec<&Value> = Vec::new();
    for (key, node) in nodes {
        match canonical_index(key) {
            Some(n) => numbered.push((n, node)),
            None => others.push(node),
        }
    }
    numbered.sort_by_key(|(n, _)| *n);
    let ordered: Vec<&Value> = numbered.into_iter().map(|(_, v)| v).chain(others).collect();

    if let Some(s) = ordered
        .iter()
        .find_map(|n| n["inputs"]["unet_name"].as_str())
    {
        return fmt_node_model_name(s);
    }
    if let Some(s) = ordered
        .iter()
        .find_map(|n| n["inputs"]["ckpt_name"].as_str())
    {
        return fmt_node_model_name(s);
    }
    None
}

/// A canonical non-negative integer key ("0", "3", "12"; not "03"), as JavaScript orders it.
fn canonical_index(key: &str) -> Option<u64> {
    let canonical = key == "0"
        || (!key.is_empty() && !key.starts_with('0') && key.bytes().all(|b| b.is_ascii_digit()));
    if canonical { key.parse().ok() } else { None }
}

/// Highest used_bytes per GPU index (None counts as -1.0); on a tie the lower pid wins. Apps whose
/// gpu_uuid is not in gpu_index are ignored. Returns index -> a clone of the winning App.
pub(crate) fn pick_top(apps: &[App], gpu_index: &HashMap<String, usize>) -> HashMap<usize, App> {
    let mut best: HashMap<usize, App> = HashMap::new();
    for app in apps {
        let Some(&index) = gpu_index.get(&app.gpu_uuid) else {
            continue;
        };
        let score = app.used_bytes.unwrap_or(-1.0);
        let replace = match best.get(&index) {
            None => true,
            Some(current) => {
                let current_score = current.used_bytes.unwrap_or(-1.0);
                score > current_score || (score == current_score && app.pid < current.pid)
            }
        };
        if replace {
            best.insert(index, app.clone());
        }
    }
    best
}

/// JSON number or numeric string as i64: as_i64(), else a finite as_f64() truncated, else a string
/// through to_int. None for anything else (null, bool, object, NaN).
fn json_int(value: &Value) -> Option<i64> {
    if let Some(i) = value.as_i64() {
        return Some(i);
    }
    if let Some(f) = value.as_f64() {
        return f.is_finite().then(|| f.trunc() as i64);
    }
    value.as_str().and_then(to_int)
}

/// A non-empty JSON string, cloned.
fn json_str(value: &Value) -> Option<String> {
    value.as_str().filter(|s| !s.is_empty()).map(str::to_string)
}

/// The holder JSON: {"program", "kind", "pid", "name", "ctx", "vram"} where name is a string or
/// null, ctx an integer or null, vram = app.used_bytes as an f64 or null. `probe` is that pid's
/// probe reply (llama.cpp /props, ComfyUI /history, SD WebUI /sdapi/v1/options), if any.
///
/// kind "llm":
/// - "Ollama": models = ollama_ps["models"] if it is an array, else empty. If models has exactly
///   one element and it is an object (`best`): name = json_str(best["name"]) or else
///   base_name(model_arg); ctx = if best["context_length"] is present and not null then
///   json_int(it), else to_int(ctx_arg). Otherwise (0 or 2+ models, or a non-object): name =
///   base_name(model_arg), ctx = to_int(ctx_arg). With several models loaded, naming one would be
///   a guess.
/// - "LM Studio": models = lmstudio["models"] if an array, else empty. loaded = the elements that
///   are objects whose "loaded_instances" is a non-empty array. Only if exactly one is loaded:
///   name = json_str(display_name) or else json_str(key) or else null; ctx =
///   json_int(loaded_instances[0]["config"]["context_length"]) when that is present and not null.
///   Otherwise name and ctx stay null.
/// - anything else (llama.cpp): name = base_name(model_arg) when model_arg is Some and non-empty,
///   else base_name of probe["model_path"] when it is a string, else null. ctx = to_int(ctx_arg),
///   or when that is None, json_int(probe["default_generation_settings"]["n_ctx"]) when present
///   and not null.
///
/// kind "sd": "ComfyUI" => name = comfy_model_name(probe); "SD WebUI" => name =
/// sd_model_name(probe["sd_model_checkpoint"]) when it is a string. ctx stays null.
/// kind "other": name and ctx null.
/// A missing probe behaves like an empty object. Never panics on any JSON shape.
pub(crate) fn build_holder(
    app: &App,
    class: &Class,
    probe: Option<&Value>,
    ollama_ps: Option<&Value>,
    lmstudio: Option<&Value>,
) -> Value {
    let empty = json!({});
    let probe = probe.unwrap_or(&empty);
    let model_arg = class.model_arg.as_deref().filter(|s| !s.is_empty());
    let ctx_arg = class.ctx_arg.as_deref().and_then(to_int);
    let (name, ctx) = match (class.kind, class.program.as_str()) {
        ("llm", "Ollama") => ollama_name_ctx(ollama_ps, model_arg, ctx_arg),
        ("llm", "LM Studio") => lm_studio_name_ctx(lmstudio),
        ("llm", _) => {
            let name = model_arg
                .and_then(base_name)
                .or_else(|| probe["model_path"].as_str().and_then(base_name));
            let n_ctx = &probe["default_generation_settings"]["n_ctx"];
            let ctx = ctx_arg.or_else(|| {
                if n_ctx.is_null() {
                    None
                } else {
                    json_int(n_ctx)
                }
            });
            (name, ctx)
        }
        ("sd", "ComfyUI") => (comfy_model_name(probe), None),
        ("sd", "SD WebUI") => (
            probe["sd_model_checkpoint"]
                .as_str()
                .and_then(sd_model_name),
            None,
        ),
        _ => (None, None),
    };
    json!({
        "program": class.program,
        "kind": class.kind,
        "pid": app.pid,
        "name": name,
        "ctx": ctx,
        "vram": app.used_bytes,
    })
}

fn ollama_name_ctx(
    ollama_ps: Option<&Value>,
    model_arg: Option<&str>,
    ctx_arg: Option<i64>,
) -> (Option<String>, Option<i64>) {
    let models: &[Value] = match ollama_ps.and_then(|o| o["models"].as_array()) {
        Some(list) => list,
        None => &[],
    };
    match models {
        [best] if best.is_object() => {
            let name = json_str(&best["name"]).or_else(|| model_arg.and_then(base_name));
            let context = &best["context_length"];
            let ctx = if context.is_null() {
                ctx_arg
            } else {
                json_int(context)
            };
            (name, ctx)
        }
        _ => (model_arg.and_then(base_name), ctx_arg),
    }
}

fn lm_studio_name_ctx(lmstudio: Option<&Value>) -> (Option<String>, Option<i64>) {
    let models: &[Value] = match lmstudio.and_then(|l| l["models"].as_array()) {
        Some(list) => list,
        None => &[],
    };
    let loaded: Vec<&Value> = models
        .iter()
        .filter(|m| {
            m["loaded_instances"]
                .as_array()
                .is_some_and(|a| !a.is_empty())
        })
        .collect();
    match loaded.as_slice() {
        [only] => {
            let name = json_str(&only["display_name"]).or_else(|| json_str(&only["key"]));
            let context = &only["loaded_instances"][0]["config"]["context_length"];
            let ctx = if context.is_null() {
                None
            } else {
                json_int(context)
            };
            (name, ctx)
        }
        _ => (None, None),
    }
}

/// One entry per GPU index 0..gpu_count: Value::Null when `top` has no app for that index, else
/// build_holder(app, class, probes.get(&app.pid), ollama_ps, lmstudio) where class =
/// classes[&app.pid] or, when missing, classify("", &app.process_name).
pub(crate) fn build_holders(
    top: &HashMap<usize, App>,
    gpu_count: usize,
    classes: &HashMap<u32, Class>,
    probes: &HashMap<u32, Value>,
    ollama_ps: Option<&Value>,
    lmstudio: Option<&Value>,
) -> Vec<Value> {
    (0..gpu_count)
        .map(|index| match top.get(&index) {
            None => Value::Null,
            Some(app) => {
                let class = classes
                    .get(&app.pid)
                    .cloned()
                    .unwrap_or_else(|| classify("", &app.process_name));
                build_holder(app, &class, probes.get(&app.pid), ollama_ps, lmstudio)
            }
        })
        .collect()
}

/// Parse the Windows sampler's GPUMEM reply `{"mem": [{"pid": N, "bytes": N}, ...], "cmd":
/// {"<pid>": "<command line>", ...}}`. "mem" may also be a single object instead of an array
/// (PowerShell unwraps one-element arrays). A mem entry is used when its "pid" is a JSON integer
/// that fits u32; bytes = "bytes" as f64, or 0.0 when missing or not a number. A cmd entry is used
/// when its key parses as u32 and its value is a string. Anything else (missing keys, wrong
/// types, a non-object reply) is skipped, never an error.
pub(crate) fn parse_gpumem(reply: &Value) -> (HashMap<u32, f64>, HashMap<u32, String>) {
    let entries: Vec<&Value> = match &reply["mem"] {
        Value::Array(items) => items.iter().collect(),
        single @ Value::Object(_) => vec![single],
        _ => Vec::new(),
    };
    let mut mem = HashMap::new();
    for entry in entries {
        if let Some(pid) = entry["pid"].as_u64().and_then(|p| u32::try_from(p).ok()) {
            mem.insert(pid, entry["bytes"].as_f64().unwrap_or(0.0));
        }
    }
    let mut cmd = HashMap::new();
    if let Value::Object(map) = &reply["cmd"] {
        for (key, value) in map {
            if let (Ok(pid), Some(text)) = (key.parse::<u32>(), value.as_str()) {
                cmd.insert(pid, text.to_string());
            }
        }
    }
    (mem, cmd)
}

/// WDDM makes nvidia-smi print [N/A] for used memory, so take the bytes the per-process counters
/// measured instead: set every app's used_bytes to mem[&pid], or None when the pid is absent.
pub(crate) fn apply_gpumem(apps: &mut [App], mem: &HashMap<u32, f64>) {
    for app in apps.iter_mut() {
        app.used_bytes = mem.get(&app.pid).copied();
    }
}

#[cfg(test)]
#[path = "gpu_holders_tests.rs"]
mod tests;
