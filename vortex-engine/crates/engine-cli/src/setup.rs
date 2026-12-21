//! The options `serve` and `bench` share: which model, which backend, how much memory.

use crate::args::{Opt, Parsed, flag, opt};
use engine_core::EngineConfig;
use engine_scheduler::{BackendChoice, EngineInfo, IoEngineKind, KvDtype, LaunchOptions};
use engine_server::ModelSetup;
use std::path::PathBuf;

pub const ENGINE_OPTS: &[Opt] = &[
    opt(
        "model",
        "FILE",
        "the model: a .gguf file, or a .safetensors file with config.json beside it",
    ),
    opt(
        "tokenizer",
        "FILE",
        "its tokenizer.json (default: the one in the model's directory, else a GGUF's own \
         vocabulary)",
    ),
    opt(
        "chat-template",
        "NAME",
        "chatml, llama3 or qwen4 (default: what the model's own template shows)",
    ),
    opt(
        "backend",
        "NAME",
        "auto, cpu, metal or vulkan (default: auto)",
    ),
    opt(
        "config",
        "FILE",
        "engine settings as JSON; the options below override it",
    ),
    opt(
        "context",
        "TOKENS",
        "longest sequence, prompt and reply together (default: 4096)",
    ),
    opt("parallel", "N", "sequences computed at once (default: 16)"),
    opt(
        "threads",
        "N",
        "CPU backend only: threads a batch is computed on (default: the performance cores on \
         Apple Silicon, elsewhere one fewer than the processors this process may use); with --backend auto \
         it matters only if no GPU can be used",
    ),
    opt(
        "kv-memory-mb",
        "MB",
        "memory for cached keys and values (default: what --parallel sequences of --context \
         tokens need, at most 1024 unless one sequence needs more)",
    ),
    opt(
        "kv-host-mb",
        "MB",
        "Vulkan only: host memory between the device and the cache file (default: 256)",
    ),
    opt(
        "kv-dir",
        "DIR",
        "a directory for the cache file; without it, blocks that leave memory are dropped",
    ),
    opt("kv-file-mb", "MB", "size of the cache file (default: 4096)"),
    opt("kv-dtype", "TYPE", "f16 or f32 (default: f16)"),
    opt(
        "kv-io",
        "NAME",
        "how the cache file is read and written: platform, io-uring or threads (default: \
         platform, which is io-uring on Linux and threads elsewhere; where a sandbox forbids \
         io-uring, as Docker does, choose threads)",
    ),
    flag(
        "no-direct-io",
        "let the cache file go through the page cache (logged as a warning)",
    ),
    flag(
        "speculate",
        "draft tokens from repeated text and check them in one batch",
    ),
    opt(
        "log-level",
        "LEVEL",
        "error, warn, info or debug (default: info)",
    ),
];

/// What the shared options say.
#[derive(Debug, Clone)]
pub struct EngineSetup {
    pub model: ModelSetup,
    pub cfg: EngineConfig,
    pub launch: LaunchOptions,
}

/// The bytes of an option given in megabytes, if it was given.
fn megabytes_given(parsed: &Parsed, name: &str) -> Result<Option<u64>, String> {
    parsed
        .number::<u64>(name)?
        .map(|megabytes| {
            megabytes
                .checked_mul(1 << 20)
                .ok_or_else(|| format!("`--{name} {megabytes}` is too large"))
        })
        .transpose()
}

fn megabytes(parsed: &Parsed, name: &str, default: u64) -> Result<u64, String> {
    Ok(megabytes_given(parsed, name)?.unwrap_or(default << 20))
}

impl EngineSetup {
    pub fn from_args(parsed: &Parsed) -> Result<EngineSetup, String> {
        let mut cfg = match parsed.text("config") {
            Some(path) => {
                let json = std::fs::read_to_string(path)
                    .map_err(|e| format!("cannot read the configuration {path}: {e}"))?;
                EngineConfig::from_json_str(&json).map_err(|e| format!("{path}: {e}"))?
            }
            None => EngineConfig::default(),
        };
        if let Some(context) = parsed.number("context")? {
            cfg.max_context = context;
        }
        if let Some(parallel) = parsed.number("parallel")? {
            cfg.max_running = parallel;
        }
        if parsed.has("speculate") {
            cfg.speculation.enabled = true;
        }
        cfg.validate().map_err(|e| e.to_string())?;

        let backend = match parsed.text("backend") {
            None => BackendChoice::Auto,
            Some(name) => BackendChoice::parse(name).ok_or_else(|| {
                format!("no backend `{name}`: there are auto, cpu, metal and vulkan")
            })?,
        };
        let kv_dtype = match parsed.text("kv-dtype") {
            None | Some("f16") => KvDtype::F16,
            Some("f32") => KvDtype::F32,
            Some(other) => return Err(format!("no KV type `{other}`: there are f16 and f32")),
        };
        let io_engine = match parsed.text("kv-io") {
            None | Some("platform") => IoEngineKind::Platform,
            Some("io-uring") => IoEngineKind::Uring,
            Some("threads") => IoEngineKind::ThreadPool,
            Some(other) => {
                return Err(format!(
                    "no cache-file I/O `{other}`: there are platform, io-uring and threads"
                ));
            }
        };
        let cpu_threads = parsed.number::<usize>("threads")?;
        if cpu_threads == Some(0) {
            return Err("`--threads 0`: the CPU backend needs at least one thread".to_owned());
        }
        if cpu_threads.is_some() && matches!(backend, BackendChoice::Metal | BackendChoice::Vulkan)
        {
            return Err("`--threads` is for the CPU backend: a GPU backend has none".to_owned());
        }
        let launch = LaunchOptions {
            backend,
            kv_dtype,
            kv_memory_bytes: megabytes_given(parsed, "kv-memory-mb")?,
            kv_host_bytes: megabytes(parsed, "kv-host-mb", 256)?,
            kv_dir: parsed.text("kv-dir").map(PathBuf::from),
            kv_file_bytes: megabytes(parsed, "kv-file-mb", 4096)?,
            direct_io: !parsed.has("no-direct-io"),
            io_engine,
            extra_eos: Vec::new(),
            cpu_threads,
        };
        for name in ["kv-file-mb", "kv-io"] {
            if parsed.has(name) && launch.kv_dir.is_none() {
                return Err(format!(
                    "`--{name}` needs `--kv-dir`: there is no cache file without it"
                ));
            }
        }
        let model = ModelSetup {
            model: PathBuf::from(parsed.required("model")?),
            tokenizer: parsed.text("tokenizer").map(PathBuf::from),
            chat_template: parsed.text("chat-template").map(str::to_owned),
            model_id: None,
        };
        Ok(EngineSetup { model, cfg, launch })
    }
}

/// The log level the options ask for.
pub fn log_level(parsed: &Parsed) -> Result<tracing::Level, String> {
    let name = parsed.text("log-level").unwrap_or("info");
    crate::log::level(name)
        .ok_or_else(|| format!("no log level `{name}`: there are error, warn, info and debug"))
}

/// What was started, as lines for a person.
pub fn describe(info: &EngineInfo, cfg: &EngineConfig, template: &str) -> String {
    let mib = |blocks: u32| {
        let slot = info.block_bytes.next_multiple_of(4096) as u64;
        (u64::from(blocks) * slot) >> 20
    };
    let model = &info.model;
    let mut text = format!(
        "model:    {:?}, {} ({} layers, hidden {}, vocabulary {})\n\
         backend:  {} ({})\n\
         context:  {} tokens, up to {} sequences at once, chat template {template}\n\
         KV cache: {:?}, {} tokens per block, {} blocks in memory ({} MiB)",
        model.arch,
        info.format,
        model.num_layers,
        model.hidden_size,
        model.vocab_size,
        info.backend,
        info.device,
        cfg.max_context,
        cfg.max_running,
        info.kv_dtype,
        cfg.kv_block_tokens,
        info.tier0_blocks,
        mib(info.tier0_blocks),
    );
    if info.tier1_blocks > 0 {
        text.push_str(&format!(
            ", {} in host memory ({} MiB)",
            info.tier1_blocks,
            mib(info.tier1_blocks)
        ));
    }
    match &info.kv_file {
        Some(file) => text.push_str(&format!(
            ", {} in {} ({} MiB)",
            info.file_blocks,
            file.display(),
            mib(info.file_blocks)
        )),
        None => text.push_str(", no cache file"),
    }
    // After the KV cache line, which the tiers above continue.
    if info.state_slots > 0 {
        text.push_str(&format!(
            "\nstate:    {} recurrent-state slots of {} MiB ({} MiB); prefix sharing and \
             speculation are off for this model",
            info.state_slots,
            info.state_bytes >> 20,
            (u64::from(info.state_slots) * info.state_bytes) >> 20
        ));
    }
    if let Some(q) = &info.model.qwen4 {
        let bytes = q.index_bytes_per_token(info.kv_dtype.bytes() as u64);
        if bytes > 0 {
            text.push_str(&indexer_line(q.indexer.top_k, q.indexer.pool, bytes));
        }
    }
    if cfg.speculation.enabled {
        text.push_str("\nspeculation: on");
    }
    text
}

/// The description's line for a model with a sparse-attention indexer (Qwen4).
fn indexer_line(top_k: u32, pool: u32, bytes_per_token: u64) -> String {
    format!(
        "\nindexer:  each token attends to {top_k} chosen earlier positions (in groups of \
         {pool}) and its last few; {:.1} KiB of indexer keys per token, counted in the KV cache \
         above",
        bytes_per_token as f64 / 1024.0
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::args::parse;

    #[test]
    fn the_indexer_line_names_its_budget_and_bytes() {
        assert_eq!(
            indexer_line(2048, 4, 3200),
            "\nindexer:  each token attends to 2048 chosen earlier positions (in groups of 4) \
             and its last few; 3.1 KiB of indexer keys per token, counted in the KV cache above"
        );
    }

    fn setup(line: &str) -> Result<EngineSetup, String> {
        let parsed = parse(ENGINE_OPTS, line.split_whitespace().map(str::to_owned))?;
        EngineSetup::from_args(&parsed)
    }

    /// The state line follows the whole KV cache line, which the tiers continue.
    #[test]
    fn the_description_names_state_slots_on_a_line_of_their_own() {
        let model = engine_core::ModelConfig::from_hf_json(
            r#"{"architectures": ["Qwen2ForCausalLM"], "model_type": "qwen2",
                "hidden_size": 64, "intermediate_size": 128, "max_position_embeddings": 256,
                "num_attention_heads": 4, "num_hidden_layers": 2, "num_key_value_heads": 2,
                "rms_norm_eps": 1e-06, "rope_theta": 10000.0, "vocab_size": 300,
                "eos_token_id": 1}"#,
        )
        .unwrap();
        let mut info = EngineInfo {
            backend: "cpu",
            device: "scalar kernels, 1 thread".to_owned(),
            model,
            format: "GGUF",
            kv_dtype: KvDtype::F16,
            block_bytes: 1 << 20,
            tier0_blocks: 8,
            tier1_blocks: 0,
            file_blocks: 0,
            kv_file: None,
            eos: vec![1],
            state_slots: 0,
            state_bytes: 0,
        };
        let cfg = EngineConfig::default();
        let plain = describe(&info, &cfg, "chatml");
        assert!(!plain.contains("state:"), "{plain}");
        info.state_slots = 2;
        info.state_bytes = 63 << 20;
        let text = describe(&info, &cfg, "qwen4");
        let kv = text.lines().find(|l| l.starts_with("KV cache:")).unwrap();
        assert!(kv.ends_with(", no cache file"), "{text}");
        let state = text.lines().find(|l| l.starts_with("state:")).unwrap();
        assert_eq!(
            state,
            "state:    2 recurrent-state slots of 63 MiB (126 MiB); prefix sharing and \
             speculation are off for this model"
        );
    }

    #[test]
    fn defaults() {
        let s = setup("--model m.gguf").unwrap();
        assert_eq!(s.model.model, PathBuf::from("m.gguf"));
        assert_eq!((s.model.tokenizer, s.model.chat_template), (None, None));
        assert_eq!(s.cfg, EngineConfig::default());
        assert_eq!(s.launch, LaunchOptions::default());
    }

    #[test]
    fn every_option_lands_where_it_belongs() {
        let s = setup(
            "--model m.gguf --tokenizer t.json --chat-template llama3 --backend cpu \
             --context 2048 --parallel 4 --kv-memory-mb 64 --kv-host-mb 8 --kv-dir /x \
             --kv-file-mb 128 --kv-dtype f32 --kv-io threads --no-direct-io --speculate \
             --threads 3",
        )
        .unwrap();
        assert_eq!(s.model.tokenizer, Some(PathBuf::from("t.json")));
        assert_eq!(s.model.chat_template.as_deref(), Some("llama3"));
        assert_eq!((s.cfg.max_context, s.cfg.max_running), (2048, 4));
        assert!(s.cfg.speculation.enabled);
        assert_eq!(
            s.launch,
            LaunchOptions {
                backend: BackendChoice::Cpu,
                kv_dtype: KvDtype::F32,
                kv_memory_bytes: Some(64 << 20),
                kv_host_bytes: 8 << 20,
                kv_dir: Some(PathBuf::from("/x")),
                kv_file_bytes: 128 << 20,
                direct_io: false,
                io_engine: IoEngineKind::ThreadPool,
                extra_eos: Vec::new(),
                cpu_threads: Some(3),
            }
        );
        assert_eq!(
            setup("--model m.gguf --threads 5").map(|s| s.launch.cpu_threads),
            Ok(Some(5))
        );
        assert!(setup("--model m.gguf --backend cpu --threads 0").is_err());
        for gpu in ["metal", "vulkan"] {
            let refused = setup(&format!("--model m.gguf --backend {gpu} --threads 2"));
            assert!(refused.unwrap_err().contains("CPU backend"), "{gpu}");
        }
        let io = |name: &str| {
            setup(&format!("--model m.gguf --kv-dir /x --kv-io {name}")).map(|s| s.launch.io_engine)
        };
        assert_eq!(io("io-uring"), Ok(IoEngineKind::Uring));
        assert_eq!(io("platform"), Ok(IoEngineKind::Platform));
        assert!(io("fast").unwrap_err().contains("threads"));
    }

    #[test]
    fn a_configuration_file_is_read_and_overridden() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("engine.json");
        std::fs::write(&path, r#"{"max_context": 1024, "max_queued": 7}"#).unwrap();
        let line = format!("--model m.gguf --config {} --context 512", path.display());
        let s = setup(&line).unwrap();
        assert_eq!((s.cfg.max_context, s.cfg.max_queued), (512, 7));
        std::fs::write(&path, r#"{"max_contxt": 1024}"#).unwrap();
        let err = setup(&format!("--model m.gguf --config {}", path.display())).unwrap_err();
        assert!(err.contains("max_contxt"), "{err}");
    }

    #[test]
    fn bad_values_are_refused() {
        for (line, what) in [
            ("", "`--model` is required"),
            ("--model m --backend cuda", "no backend `cuda`"),
            ("--model m --kv-dtype f8", "no KV type `f8`"),
            ("--model m --context 0", "max_context"),
            ("--model m --kv-file-mb 5", "needs `--kv-dir`"),
            ("--model m --kv-memory-mb 99999999999999999", "too large"),
            ("--model m --config /nowhere/engine.json", "cannot read"),
        ] {
            let err = setup(line).unwrap_err();
            assert!(err.contains(what), "`{line}`: {err}");
        }
        let parsed = parse(ENGINE_OPTS, ["--log-level".to_owned(), "loud".to_owned()]).unwrap();
        assert!(
            log_level(&parsed)
                .unwrap_err()
                .contains("no log level `loud`")
        );
    }
}
