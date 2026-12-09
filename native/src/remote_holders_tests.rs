use super::*;
use serde_json::json;

const HOLDER_TEXT: &str = "===APPS===
1234, /usr/bin/llama-server, 20480, GPU-aaa
999, python3, 512, GPU-aaa
777, /opt/ollama/ollama, [N/A], GPU-bbb
===GPUS===
0, GPU-aaa
1, GPU-bbb
2, GPU-ccc
===CMDLINES===
===PID 1234
llama-server -m /models/Qwen3-Coder.gguf -c 4096 --port 8080
===PID 999
python3 foo.py
===PID 777
ollama runner --model /var/lib/ollama/blobs/sha256-abc --ctx-size 32768
===OLLAMA===
{\"models\":[{\"name\":\"qwen3:32b\",\"size_vram\":21000000000,\"context_length\":32768}]}
===LMSTUDIO===
";

#[test]
fn holder_command_has_every_section_and_guard() {
    let command = holder_command("abc123");
    for marker in [
        "===APPS===",
        "===GPUS===",
        "===CMDLINES===",
        "===OLLAMA===",
        "===LMSTUDIO===",
    ] {
        assert!(command.contains(&format!("echo \"{marker}\"")), "{marker}");
    }
    assert!(command.contains("/tmp/guihtop-abc123-$(id -u).holders.lock"));
    assert!(command.contains("flock -n 9 || exit 75"));
    assert!(command.contains("--query-compute-apps=pid,process_name,used_memory,gpu_uuid"));
    for line in command
        .lines()
        .filter(|line| line.contains("nvidia-smi") || line.contains("curl"))
    {
        assert!(line.contains("2>/dev/null"), "{line}");
    }
    assert!(command.trim_end().ends_with("exit 0"));
}

#[test]
fn probe_command_is_fixed_shape() {
    assert_eq!(
        probe_command(Probe::ComfyHistory, 8191),
        "curl -s -m 1 'http://127.0.0.1:8191/history?max_items=1' 2>/dev/null || true"
    );
    assert_eq!(
        probe_command(Probe::LlamaProps, 8080),
        "curl -s -m 1 'http://127.0.0.1:8080/props' 2>/dev/null || true"
    );
}

#[test]
fn plan_classifies_top_holders_and_lists_probes() {
    let plan = plan(HOLDER_TEXT);
    assert_eq!(plan.top[&0].pid, 1234);
    assert_eq!(plan.top[&1].pid, 777);
    assert!(!plan.top.contains_key(&2));
    assert_eq!(plan.classes[&1234].program, "llama.cpp");
    assert_eq!(plan.classes[&777].program, "Ollama");
    assert!(
        !plan.classes.contains_key(&999),
        "only top holders are classified"
    );
    assert_eq!(plan.probes, vec![(1234, Probe::LlamaProps, 8080)]);
    assert!(plan.ollama_ps.is_some());
    assert!(plan.lmstudio.is_none());
    assert_eq!(plan.gpu_index.len(), 3);
}

#[test]
fn a_process_on_several_gpus_is_probed_once() {
    let text = "===APPS===\n1234, /usr/bin/llama-server, 7000, GPU-aaa\n1234, /usr/bin/llama-server, 9000, GPU-bbb\n===GPUS===\n0, GPU-aaa\n1, GPU-bbb\n===CMDLINES===\n===PID 1234\nllama-server -m /m/Q.gguf --port 8081\n";
    let plan = plan(text);
    assert_eq!(plan.probes, vec![(1234, Probe::LlamaProps, 8081)]);
    let holders = finish(
        plan,
        HashMap::from([(
            1234,
            json!({"default_generation_settings": {"n_ctx": 8192}}),
        )]),
    );
    assert_eq!(holders["GPU-aaa"]["name"], "Q.gguf");
    assert_eq!(holders["GPU-bbb"]["ctx"], 8192);
    assert_eq!(
        holders["GPU-aaa"]["vram"].as_f64(),
        Some(7000.0 * 1024.0 * 1024.0)
    );
    assert_eq!(
        holders["GPU-bbb"]["vram"].as_f64(),
        Some(9000.0 * 1024.0 * 1024.0)
    );
}

#[test]
fn finish_keys_holders_by_uuid() {
    let plan = plan(HOLDER_TEXT);
    let holders = finish(
        plan,
        HashMap::from([(
            1234,
            json!({"model_path": "/models/ignored.gguf", "default_generation_settings": {"n_ctx": 1}}),
        )]),
    );
    assert_eq!(holders.len(), 2, "GPU-ccc has no holder and is absent");
    assert_eq!(holders["GPU-aaa"]["program"], "llama.cpp");
    assert_eq!(holders["GPU-aaa"]["name"], "Qwen3-Coder.gguf");
    assert_eq!(holders["GPU-aaa"]["ctx"], 4096);
    assert_eq!(holders["GPU-bbb"]["program"], "Ollama");
    assert_eq!(holders["GPU-bbb"]["name"], "qwen3:32b");
    assert_eq!(holders["GPU-bbb"]["ctx"], 32768);
    assert!(holders["GPU-bbb"]["vram"].is_null());
}

#[test]
fn comfyui_on_a_remote_host_is_named_from_history() {
    let text = "===APPS===\n500, python, 9000, GPU-aaa\n===GPUS===\n0, GPU-aaa\n===CMDLINES===\n===PID 500\n/opt/ComfyUI/python main.py --port 8191 \n===OLLAMA===\n===LMSTUDIO===\n";
    let plan = plan(text);
    assert_eq!(plan.probes, vec![(500, Probe::ComfyHistory, 8191)]);
    let history = json!({"x": {"prompt": [1, "x", {"4": {"inputs": {"ckpt_name": "sdxl/juggernaut.safetensors"}}}]}});
    let holders = finish(plan, HashMap::from([(500, history)]));
    assert_eq!(holders["GPU-aaa"]["program"], "ComfyUI");
    assert_eq!(holders["GPU-aaa"]["name"], "juggernaut");
}

#[test]
fn empty_output_clears_the_holders() {
    assert!(finish(plan(""), HashMap::new()).is_empty());
    let no_apps = plan("===APPS===\n===GPUS===\n0, GPU-aaa\n");
    assert!(no_apps.probes.is_empty());
    assert!(finish(no_apps, HashMap::new()).is_empty());
}

#[test]
fn holders_reach_the_browser_payload_by_uuid() {
    // metrics::parse looks holders up by the GPU uuid in its GPU rows.
    let holders = finish(plan(HOLDER_TEXT), HashMap::new());
    assert!(holders.contains_key("GPU-aaa") && holders.contains_key("GPU-bbb"));
    assert!(
        holders
            .values()
            .all(|holder| holder.get("program").is_some())
    );
}
