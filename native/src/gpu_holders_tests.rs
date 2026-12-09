// Port of Electron's test/gpu-holders.test.js for the pure holder functions.
use super::*;
use serde_json::json;

const HOLDER_TEXT: &str = "===APPS===
1234, /usr/bin/llama-server, 20480, GPU-aaa
999, python3, 512, GPU-aaa
777, /opt/ollama/ollama, [N/A], GPU-bbb
===GPUS===
0, GPU-aaa
1, GPU-bbb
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
not json";

// unet_name holds one backslash after JSON parsing.
const COMFY_HISTORY: &str = r#"{"abc":{"prompt":[1,"abc",{"1":{"class_type":"UNETLoader","inputs":{"unet_name":"flux3\\p-h3-image_w4a8.safetensors"}},"3":{"class_type":"VAELoader","inputs":{"vae_name":"ae.safetensors"}}},{},["9"]],"outputs":{},"status":{}}}"#;

const COMFY_WIN_CMD: &str = r#""D:\ComfyUI_Installs\New Main\ComfyUI\.venv\Scripts\python.exe" -s ComfyUI\main.py --listen 0.0.0.0 --port 8191 --fast fp16_accumulation"#;

fn vram(holder: &Value) -> Option<f64> {
    holder["vram"].as_f64()
}

#[test]
fn probe_paths() {
    assert_eq!(Probe::LlamaProps.path(), "/props");
    assert_eq!(Probe::ComfyHistory.path(), "/history?max_items=1");
    assert_eq!(Probe::SdOptions.path(), "/sdapi/v1/options");
}

#[test]
fn parse_holder_output_splits_sections_and_parses_every_part() {
    let p = parse_holder_output(HOLDER_TEXT);
    assert_eq!(p.apps.len(), 3);
    assert_eq!(p.apps[0].used_bytes, Some(20480.0 * MIB));
    assert_eq!(p.apps[0].process_name, "/usr/bin/llama-server");
    assert_eq!(p.apps[2].used_bytes, None);
    assert_eq!(p.gpu_index.get("GPU-aaa"), Some(&0));
    assert_eq!(p.gpu_index.get("GPU-bbb"), Some(&1));
    assert!(p.cmdlines[&1234].starts_with("llama-server"));
    assert!(p.cmdlines[&777].contains("--ctx-size 32768"));
    assert_eq!(
        p.ollama_ps.as_ref().unwrap()["models"][0]["name"],
        "qwen3:32b"
    );
    assert!(p.lmstudio.is_none());
}

#[test]
fn parse_holder_output_ends_a_cmdline_at_a_non_numeric_pid_marker() {
    let text = "===APPS===\n===GPUS===\n===CMDLINES===\n===PID 1\nllama-server -m /m/a.gguf --port 8080\n===PID [N/A]\n\n===OLLAMA===\n===LMSTUDIO===\n";
    let p = parse_holder_output(text);
    assert_eq!(
        p.cmdlines.get(&1).map(String::as_str),
        Some("llama-server -m /m/a.gguf --port 8080")
    );
    assert_eq!(p.cmdlines.len(), 1);
    assert!(p.ollama_ps.is_none());
}

#[test]
fn parse_holder_output_tolerates_garbage() {
    let p = parse_holder_output("");
    assert!(p.apps.is_empty() && p.gpu_index.is_empty() && p.cmdlines.is_empty());
    let p = parse_holder_output(
        "===APPS===\r\n0, x, 1, GPU-a\n-5, y, 1, GPU-a\nabc\n12, z, 3\n===GPUS===\nx, GPU-a\n",
    );
    assert!(p.apps.is_empty());
    assert!(p.gpu_index.is_empty());
}

#[test]
fn parse_apps_csv_reads_rows() {
    let apps = parse_apps_csv("36480, D:\\x\\python.exe, [N/A], GPU-cc\n42, a.exe, , GPU-dd\n");
    assert_eq!(apps.len(), 2);
    assert_eq!(apps[0].pid, 36480);
    assert_eq!(apps[0].process_name, "D:\\x\\python.exe");
    assert_eq!(apps[0].used_bytes, None);
    assert_eq!(apps[0].gpu_uuid, "GPU-cc");
    assert_eq!(apps[1].used_bytes, Some(0.0));
}

#[test]
fn classify_recognizes_each_runtime_and_its_flags() {
    let ollama = classify(
        "ollama runner --model /var/lib/ollama/blobs/sha256-abc --ctx-size 32768",
        "ollama",
    );
    assert_eq!(ollama.program, "Ollama");
    assert_eq!(ollama.kind, "llm");
    assert!(ollama.model_arg.as_deref().unwrap().ends_with("sha256-abc"));
    assert_eq!(ollama.ctx_arg.as_deref(), Some("32768"));

    let llama = classify(
        r#"./llama-server -m "/models/My Models/Qwen3-Coder.gguf" -c 131072 --port 8081"#,
        "llama-server",
    );
    assert_eq!(llama.program, "llama.cpp");
    assert_eq!(llama.port, Some(8081));
    assert_eq!(
        llama.model_arg.as_deref(),
        Some("/models/My Models/Qwen3-Coder.gguf")
    );
    assert_eq!(llama.ctx_arg.as_deref(), Some("131072"));

    let eq = classify(
        "llama-server --model=/m/x.gguf --ctx-size=8192",
        "llama-server",
    );
    assert_eq!(eq.model_arg.as_deref(), Some("/m/x.gguf"));
    assert_eq!(eq.ctx_arg.as_deref(), Some("8192"));
    assert_eq!(eq.port, Some(8080));

    let comfy = classify(COMFY_WIN_CMD, "python.exe");
    assert_eq!(comfy.program, "ComfyUI");
    assert_eq!(comfy.kind, "sd");
    assert_eq!(comfy.port, Some(8191));

    let comfy_default = classify("/opt/ComfyUI/python main.py", "python");
    assert_eq!(comfy_default.port, Some(8188));

    let sd = classify("python3 launch.py --api --port 7861", "python3");
    assert_eq!(sd.program, "SD WebUI");
    assert_eq!(sd.port, Some(7861));
    assert_eq!(classify("python3 webui.py", "python3").port, Some(7860));

    let lm = classify(
        "/home/x/.lmstudio/extensions/backends/llama.cpp-linux/llm-engine --port 1234",
        "llm-engine",
    );
    assert_eq!(
        lm.program, "LM Studio",
        "lmstudio rule must win over llama.cpp"
    );

    let other = classify(
        "",
        r"C:\Users\user\AppData\Local\Programs\ExampleApp\ExampleApp.exe",
    );
    assert_eq!(other.program, "ExampleApp.exe");
    assert_eq!(other.kind, "other");
    assert_eq!(other.port, None);
    assert_eq!(classify("", "").program, "unknown");

    let mmproj = classify(
        "llama-server --mmproj /p/proj.gguf -m /p/model.gguf",
        "llama-server",
    );
    assert_eq!(
        mmproj.model_arg.as_deref(),
        Some("/p/model.gguf"),
        "-m must not match inside --mmproj"
    );
}

#[test]
fn classify_names_the_program_from_the_command_not_the_model_path() {
    let a = classify(
        "llama-server -m /home/u/.ollama/models/blobs/sha256-abc --port 8081 -c 8192",
        "llama-server",
    );
    assert_eq!(a.program, "llama.cpp");
    assert_eq!(a.port, Some(8081));
    assert_eq!(
        a.model_arg.as_deref(),
        Some("/home/u/.ollama/models/blobs/sha256-abc")
    );
    assert_eq!(a.ctx_arg.as_deref(), Some("8192"));

    let b = classify(
        "llama-server --model /home/u/.lmstudio/models/x.gguf",
        "llama-server",
    );
    assert_eq!(b.program, "llama.cpp");

    let c = classify(
        "/usr/local/bin/ollama runner --model /usr/share/ollama/.ollama/models/blobs/sha256-abc --ctx-size 4096",
        "ollama",
    );
    assert_eq!(c.program, "Ollama");
    assert_eq!(c.ctx_arg.as_deref(), Some("4096"));
    assert_eq!(
        c.model_arg.as_deref(),
        Some("/usr/share/ollama/.ollama/models/blobs/sha256-abc")
    );

    // "ollama" must be a whole word.
    assert_ne!(classify("myollamas serve", "x").program, "Ollama");
}

#[test]
fn flag_value_forms() {
    assert_eq!(
        flag_value("x -m 'a b.gguf' -c 1", &["-m"]).as_deref(),
        Some("a b.gguf")
    );
    assert_eq!(flag_value("x -m \"\" -c 1", &["-m"]).as_deref(), Some(""));
    assert_eq!(
        flag_value("x -m \"open -c 1", &["-m"]).as_deref(),
        Some("\"open")
    );
    assert_eq!(flag_value("-c 5", &["-c"]).as_deref(), Some("5"));
    assert_eq!(
        flag_value("x --port= 80 --port 81", &["--port"]).as_deref(),
        Some("81")
    );
    assert_eq!(flag_value("x -c", &["-c"]), None);
    assert_eq!(flag_value("", &["-c"]), None);
    assert_eq!(
        flag_value("x --ctx-size 9", &["-c", "--ctx-size"]).as_deref(),
        Some("9")
    );
}

#[test]
fn port_edge_cases() {
    assert_eq!(classify("llama-server --port abc", "x").port, Some(8080));
    assert_eq!(classify("llama-server --port 0", "x").port, Some(8080));
    let big = classify("llama-server --port 70000", "x");
    assert_eq!(big.port, Some(70000));
    assert_eq!(
        probe_for(&big),
        None,
        "out-of-range port must not be probed"
    );
    assert_eq!(
        probe_for(&classify("llama-server", "x")),
        Some((Probe::LlamaProps, 8080))
    );
    assert_eq!(
        probe_for(&classify(COMFY_WIN_CMD, "python.exe")),
        Some((Probe::ComfyHistory, 8191))
    );
    assert_eq!(
        probe_for(&classify("python launch.py", "x")),
        Some((Probe::SdOptions, 7860))
    );
    assert_eq!(probe_for(&classify("ollama serve", "x")), None);
    assert_eq!(probe_for(&classify("", "x.exe")), None);
}

#[test]
fn to_int_matches_parse_int() {
    assert_eq!(to_int("8192"), Some(8192));
    assert_eq!(to_int("8192abc"), Some(8192));
    assert_eq!(to_int(" -12"), Some(-12));
    assert_eq!(to_int("abc"), None);
    assert_eq!(to_int(""), None);
}

#[test]
fn model_names_strip_directories_and_extensions() {
    assert_eq!(
        fmt_node_model_name("flux3\\flux3_image_klein_sd_bf16.safetensors").as_deref(),
        Some("flux3_image_klein_sd_bf16")
    );
    assert_eq!(
        fmt_node_model_name("sub/dir/model.gguf").as_deref(),
        Some("model")
    );
    assert_eq!(fmt_node_model_name("plain.CKPT").as_deref(), Some("plain"));
    assert_eq!(fmt_node_model_name(""), None);
    assert_eq!(fmt_node_model_name("dir/"), None);
    assert_eq!(
        sd_model_name("models/v1-5-pruned.safetensors [6ce0161689]").as_deref(),
        Some("v1-5-pruned")
    );
    assert_eq!(sd_model_name("x.pt").as_deref(), Some("x"));
    assert_eq!(base_name("a/b\\c").as_deref(), Some("c"));
}

#[test]
fn comfy_model_name_prefers_unet_then_checkpoint_in_js_key_order() {
    let history: Value = serde_json::from_str(COMFY_HISTORY).unwrap();
    assert_eq!(
        comfy_model_name(&history).as_deref(),
        Some("p-h3-image_w4a8")
    );

    let ckpt =
        json!({"id": {"prompt": [1, "id", {"4": {"inputs": {"ckpt_name": "sd/xl.safetensors"}}}]}});
    assert_eq!(comfy_model_name(&ckpt).as_deref(), Some("xl"));

    // JS visits "9" before "10"; a lexicographic map would visit "10" first.
    let order = json!({"id": {"prompt": [1, "id", {
        "10": {"inputs": {"unet_name": "late.safetensors"}},
        "9": {"inputs": {"unet_name": "early.safetensors"}}
    }]}});
    assert_eq!(comfy_model_name(&order).as_deref(), Some("early"));

    assert_eq!(comfy_model_name(&json!({})), None);
    assert_eq!(comfy_model_name(&json!(null)), None);
    assert_eq!(comfy_model_name(&json!({"id": {"prompt": [1]}})), None);
    assert_eq!(
        comfy_model_name(
            &json!({"id": {"prompt": [1, "id", {"1": {"inputs": {"vae_name": "ae"}}}]}})
        ),
        None
    );
}

#[test]
fn pick_top_picks_the_largest_holder_per_gpu_and_breaks_ties_by_pid() {
    let p = parse_holder_output(HOLDER_TEXT);
    let top = pick_top(&p.apps, &p.gpu_index);
    assert_eq!(top[&0].pid, 1234);
    assert_eq!(
        top[&1].pid, 777,
        "a null-byte app still wins when it is alone"
    );

    let app = |pid, bytes| App {
        pid,
        process_name: "x".into(),
        used_bytes: Some(bytes),
        gpu_uuid: "GPU-aaa".into(),
    };
    let tied = [app(900, 1024.0), app(800, 1024.0), app(950, 512.0)];
    assert_eq!(pick_top(&tied, &p.gpu_index)[&0].pid, 800);
    let unknown = [App {
        gpu_uuid: "GPU-zzz".into(),
        ..app(1, 1.0)
    }];
    assert!(pick_top(&unknown, &p.gpu_index).is_empty());
}

// Mirrors collectLinux: classify each top pid once, feed probe replies by pid.
fn linux_holders(text: &str, probe_reply: impl Fn(Probe, u16) -> Option<Value>) -> Vec<Value> {
    let p = parse_holder_output(text);
    let top = pick_top(&p.apps, &p.gpu_index);
    let mut classes = HashMap::new();
    let mut probes = HashMap::new();
    for app in top.values() {
        let class = classify(
            p.cmdlines.get(&app.pid).map(String::as_str).unwrap_or(""),
            &app.process_name,
        );
        if let Some((probe, port)) = probe_for(&class)
            && let Some(reply) = probe_reply(probe, port)
        {
            probes.insert(app.pid, reply);
        }
        classes.insert(app.pid, class);
    }
    build_holders(
        &top,
        p.gpu_index.len(),
        &classes,
        &probes,
        p.ollama_ps.as_ref(),
        p.lmstudio.as_ref(),
    )
}

#[test]
fn linux_flow_builds_one_holder_per_gpu() {
    let props = json!({"model_path": "/models/Qwen3-Coder.gguf", "default_generation_settings": {"n_ctx": 4096}});
    let out = linux_holders(HOLDER_TEXT, |probe, port| {
        (probe == Probe::LlamaProps && port == 8080).then(|| props.clone())
    });
    assert_eq!(out.len(), 2);
    assert_eq!(out[0]["program"], "llama.cpp");
    assert_eq!(out[0]["kind"], "llm");
    assert_eq!(out[0]["pid"], 1234);
    assert_eq!(out[0]["name"], "Qwen3-Coder.gguf");
    assert_eq!(
        out[0]["ctx"], 4096,
        "-c on the command line wins over /props"
    );
    assert_eq!(vram(&out[0]), Some(20480.0 * MIB));
    assert_eq!(out[1]["program"], "Ollama");
    assert_eq!(out[1]["pid"], 777);
    assert_eq!(out[1]["name"], "qwen3:32b");
    assert_eq!(out[1]["ctx"], 32768);
    assert!(out[1]["vram"].is_null());
    let keys: Vec<_> = out[0].as_object().unwrap().keys().cloned().collect();
    assert_eq!(keys.len(), 6);
}

#[test]
fn llama_cpp_falls_back_to_props_for_name_and_ctx() {
    let text = "===APPS===\n5, llama-server, 100, GPU-a\n===GPUS===\n0, GPU-a\n===CMDLINES===\n===PID 5\nllama-server --port 8085\n";
    let props =
        json!({"model_path": "/m/Big.gguf", "default_generation_settings": {"n_ctx": 65536}});
    let out = linux_holders(text, |_, port| (port == 8085).then(|| props.clone()));
    assert_eq!(out[0]["name"], "Big.gguf");
    assert_eq!(out[0]["ctx"], 65536);
    let none = linux_holders(text, |_, _| None);
    assert!(none[0]["name"].is_null());
    assert!(none[0]["ctx"].is_null());
}

#[test]
fn linux_flow_resolves_the_comfyui_checkpoint_from_history() {
    let text = "===APPS===\n500, python, 9000, GPU-aaa\n===GPUS===\n0, GPU-aaa\n===CMDLINES===\n===PID 500\n/opt/ComfyUI/python main.py --port 8191 \n===OLLAMA===\n===LMSTUDIO===\n";
    let history: Value = serde_json::from_str(COMFY_HISTORY).unwrap();
    let out = linux_holders(text, |probe, port| {
        (probe == Probe::ComfyHistory && port == 8191).then(|| history.clone())
    });
    assert_eq!(out.len(), 1);
    assert_eq!(out[0]["program"], "ComfyUI");
    assert_eq!(out[0]["kind"], "sd");
    assert_eq!(out[0]["name"], "p-h3-image_w4a8");
    assert!(out[0]["ctx"].is_null());
    assert_eq!(vram(&out[0]), Some(9000.0 * MIB));
}

#[test]
fn sd_webui_names_the_checkpoint() {
    let text = "===APPS===\n7, python, 10, GPU-a\n===GPUS===\n0, GPU-a\n===CMDLINES===\n===PID 7\npython launch.py --api\n";
    let opts = json!({"sd_model_checkpoint": "v1-5-pruned.safetensors [6ce0161689]"});
    let out = linux_holders(text, |probe, port| {
        (probe == Probe::SdOptions && port == 7860).then(|| opts.clone())
    });
    assert_eq!(out[0]["program"], "SD WebUI");
    assert_eq!(out[0]["name"], "v1-5-pruned");
}

#[test]
fn gpu_without_a_holder_is_null() {
    let text = "===APPS===\n7, a.exe, 10, GPU-b\n===GPUS===\n0, GPU-a\n1, GPU-b\n";
    let out = linux_holders(text, |_, _| None);
    assert_eq!(out.len(), 2);
    assert!(out[0].is_null());
    assert_eq!(out[1]["program"], "a.exe");
    assert_eq!(out[1]["kind"], "other");
}

#[test]
fn windows_flow_joins_compute_apps_with_the_gpumem_counter() {
    let mut apps = parse_apps_csv("36480, D:\\x\\python.exe, [N/A], GPU-cc\n");
    let gpu_index = parse_gpus_csv("0, GPU-cc\n");
    let reply =
        json!({"mem": [{"pid": 36480, "bytes": 19716767744u64}], "cmd": {"36480": COMFY_WIN_CMD}});
    let (mem, cmd) = parse_gpumem(&reply);
    apply_gpumem(&mut apps, &mem);
    let top = pick_top(&apps, &gpu_index);
    let class = classify(&cmd[&36480], &top[&0].process_name);
    assert_eq!(probe_for(&class), Some((Probe::ComfyHistory, 8191)));
    let history: Value = serde_json::from_str(COMFY_HISTORY).unwrap();
    let out = build_holders(
        &top,
        1,
        &HashMap::from([(36480, class)]),
        &HashMap::from([(36480, history)]),
        None,
        None,
    );
    assert_eq!(out.len(), 1);
    assert_eq!(out[0]["program"], "ComfyUI");
    assert_eq!(out[0]["pid"], 36480);
    assert_eq!(out[0]["name"], "p-h3-image_w4a8");
    assert_eq!(vram(&out[0]), Some(19716767744.0));
}

#[test]
fn windows_flow_survives_a_failed_gpumem_request() {
    let mut apps = parse_apps_csv("36480, D:\\x\\python.exe, [N/A], GPU-cc\n");
    let gpu_index = parse_gpus_csv("0, GPU-cc\n");
    let (mem, cmd) = parse_gpumem(&Value::Null);
    assert!(mem.is_empty() && cmd.is_empty());
    apply_gpumem(&mut apps, &mem);
    let top = pick_top(&apps, &gpu_index);
    let out = build_holders(&top, 1, &HashMap::new(), &HashMap::new(), None, None);
    assert!(out[0]["vram"].is_null(), "no counter means no bytes");
    assert_eq!(
        out[0]["program"], "python.exe",
        "no cmdline falls back to the process name"
    );
    assert_eq!(out[0]["kind"], "other");
}

#[test]
fn parse_gpumem_accepts_a_single_object_and_skips_bad_entries() {
    let (mem, cmd) =
        parse_gpumem(&json!({"mem": {"pid": 5, "bytes": 10}, "cmd": {"5": "a", "x": "b", "6": 7}}));
    assert_eq!(mem.get(&5), Some(&10.0));
    assert_eq!(cmd.len(), 1);
    assert_eq!(cmd[&5], "a");
    let (mem, _) = parse_gpumem(&json!({"mem": [{"pid": "7", "bytes": 1}, {"pid": 8}, null, 3]}));
    assert_eq!(mem.len(), 1);
    assert_eq!(mem.get(&8), Some(&0.0));
    let mut apps = parse_apps_csv("8, a, 999, G\n9, b, 999, G\n");
    apply_gpumem(&mut apps, &mem);
    assert_eq!(apps[0].used_bytes, Some(0.0));
    assert_eq!(apps[1].used_bytes, None);
}

// One app on GPU 0 with its class keyed by pid, as the collectors build them.
fn one_holder(
    pid: u32,
    cmdline: &str,
    process_name: &str,
    ollama: Option<Value>,
    lm: Option<Value>,
) -> Value {
    let top = HashMap::from([(
        0,
        App {
            pid,
            process_name: process_name.into(),
            used_bytes: Some(5e9),
            gpu_uuid: "GPU-x".into(),
        },
    )]);
    let classes = HashMap::from([(pid, classify(cmdline, process_name))]);
    build_holders(
        &top,
        1,
        &classes,
        &HashMap::new(),
        ollama.as_ref(),
        lm.as_ref(),
    )
    .remove(0)
}

const OLLAMA_CMD: &str = "ollama runner --model /o/blobs/sha256-small --ctx-size 8192";
const LM_CMD: &str = r"C:\Program Files\LM Studio\LM Studio.exe";

#[test]
fn ollama_holder_is_named_only_when_exactly_one_model_is_loaded() {
    let two = one_holder(
        2,
        OLLAMA_CMD,
        "ollama",
        Some(json!({"models": [
            {"name": "big:32b", "size_vram": 21000000000u64, "context_length": 32768},
            {"name": "small:8b", "size_vram": 5000000000u64, "context_length": 8192}
        ]})),
        None,
    );
    assert_eq!(two["name"], "sha256-small");
    assert_eq!(two["ctx"], 8192);

    let one = one_holder(
        2,
        OLLAMA_CMD,
        "ollama",
        Some(json!({"models": [{"name": "only:7b", "size_vram": 1, "context_length": 4096}]})),
        None,
    );
    assert_eq!(one["name"], "only:7b");
    assert_eq!(one["ctx"], 4096);

    let no_ctx = one_holder(
        2,
        OLLAMA_CMD,
        "ollama",
        Some(json!({"models": [{"name": "only:7b"}]})),
        None,
    );
    assert_eq!(no_ctx["ctx"], 8192, "falls back to --ctx-size");
}

#[test]
fn a_malformed_ollama_or_lm_studio_reply_does_not_panic() {
    let ollama = one_holder(
        2,
        OLLAMA_CMD,
        "ollama",
        Some(json!({"models": [null]})),
        None,
    );
    assert_eq!(ollama["program"], "Ollama");
    assert_eq!(ollama["name"], "sha256-small");
    for weird in [json!(null), json!([]), json!({"models": 5}), json!("x")] {
        let h = one_holder(2, OLLAMA_CMD, "ollama", Some(weird.clone()), None);
        assert_eq!(h["name"], "sha256-small");
        let h = one_holder(3, LM_CMD, "LM Studio.exe", None, Some(weird));
        assert!(h["name"].is_null());
    }

    assert_eq!(classify(LM_CMD, "LM Studio.exe").program, "LM Studio");
    let lm = one_holder(
        3,
        LM_CMD,
        "LM Studio.exe",
        None,
        Some(json!({"models": [
            null,
            {"key": "k1", "display_name": "Model One", "loaded_instances": [{"config": {"context_length": 2048}}]}
        ]})),
    );
    assert_eq!(lm["name"], "Model One");
    assert_eq!(lm["ctx"], 2048);

    let key_only = one_holder(
        3,
        LM_CMD,
        "LM Studio.exe",
        None,
        Some(json!({"models": [
            {"key": "k1", "loaded_instances": [{}]},
            {"key": "k2", "loaded_instances": []}
        ]})),
    );
    assert_eq!(key_only["name"], "k1");
    assert!(key_only["ctx"].is_null());
}

#[test]
fn lm_studio_with_two_loaded_models_names_neither() {
    let h = one_holder(
        3,
        LM_CMD,
        "LM Studio.exe",
        None,
        Some(json!({"models": [
            {"key": "k1", "display_name": "Model One", "loaded_instances": [{"config": {"context_length": 2048}}]},
            {"key": "k2", "display_name": "Model Two", "loaded_instances": [{"config": {"context_length": 4096}}]}
        ]})),
    );
    assert!(h["name"].is_null());
    assert!(h["ctx"].is_null());
    assert_eq!(h["program"], "LM Studio");
}
