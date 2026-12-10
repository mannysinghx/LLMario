//! MLX-LM adapter: launches `mlx_lm.server` (MIT, https://github.com/ml-explore/mlx-lm)
//! in an isolated child process. Apple Silicon only.
//!
//! Security: `mlx_lm.server` loads whatever model a request names (including downloading it
//! from the Hub). The gateway therefore always sends `model: "default_model"`, and the engine
//! runs with `HF_HUB_OFFLINE=1` so it cannot fetch anything even if a request slipped through.
//! `--trust-remote-code` is never passed.
//!
//! Profile mapping:
//! | profile value        | flag                     |
//! |----------------------|--------------------------|
//! | parallel             | `--decode-concurrency`   |
//! | prompt_concurrency   | `--prompt-concurrency`   |
//! | prompt_cache_entries | `--prompt-cache-size`    |
//! | default_max_tokens   | `--max-tokens`           |
//! | prompt-cache budget  | `--prompt-cache-bytes`   |
//! | buffer-cache ceiling | `mx.set_cache_limit` (launch shim) |
//! MLX grows its KV cache on demand; `ctx_per_slot` is enforced by the gateway instead.
//! `backends.mlx.draft_model` adds `--draft-model` (one request at a time only; checked by
//! `Supervisor::draft_for`).

use llmario_core::{BackendKind, Config, ModelFormat, ResolvedProfile, RuntimeError};
use llmario_hardware::HardwareReport;
use llmario_registry::ModelEntry;
use llmario_supervisor::adapter::{which, BackendStatus, EngineAdapter, LaunchContext, LaunchSpec};
use std::path::{Path, PathBuf};
use std::process::Command;

pub const TESTED_MLX_LM: &str = "0.31.3";
/// Ceiling for MLX's allocator buffer cache (freed Metal buffers MLX keeps for reuse). MLX
/// defaults it to the whole memory limit; in our concurrency-4 benchmark the retained cache
/// was 2.5 GiB and counted against the process footprint, so we cap it explicitly.
pub const MLX_BUFFER_CACHE_LIMIT: u64 = 1024 * 1024 * 1024;
/// Buffer-cache ceiling with the small memory profile (machines with 16 GB or less).
pub const SMALL_MLX_BUFFER_CACHE_LIMIT: u64 = 512 * 1024 * 1024;
/// Python interpreter, tokenizer and HTTP server resident memory (measured ~0.4 GiB).
const PYTHON_RUNTIME_BYTES: u64 = 512 * 1024 * 1024;

/// Prompt-cache entries: the profile's, or 1 with the small memory profile.
pub fn prompt_cache_entries(profile: &ResolvedProfile, hw: &HardwareReport, cfg: &Config) -> u32 {
    if llmario_supervisor::memory::small_machine(hw, cfg) {
        profile.prompt_cache_entries.min(1)
    } else {
        profile.prompt_cache_entries
    }
}

/// Buffer-cache ceiling for the memory profile.
pub fn buffer_cache_limit(hw: &HardwareReport, cfg: &Config) -> u64 {
    if llmario_supervisor::memory::small_machine(hw, cfg) {
        SMALL_MLX_BUFFER_CACHE_LIMIT
    } else {
        MLX_BUFFER_CACHE_LIMIT
    }
}

/// Upper bound for MLX's prompt (prefix) cache: every entry can hold one request's full KV
/// cache (per-layer layout when known, see `memory::kv_plan`).
/// Measured: 8 entries of ~4.7k-token prompts held ~3.4 GiB beyond the batch KV.
pub fn prompt_cache_bytes(
    model: &ModelEntry,
    profile: &ResolvedProfile,
    hw: &HardwareReport,
    cfg: &Config,
) -> u64 {
    let one_request = ResolvedProfile {
        parallel: 1,
        ..profile.clone()
    };
    let kv = llmario_supervisor::memory::kv_plan(model, &one_request, BackendKind::Mlx, cfg);
    prompt_cache_entries(profile, hw, cfg) as u64 * kv.total
}

/// Probe: versions on line 1; on line 2, the `model_type`s this mlx-lm can load (its model
/// modules plus the names it remaps onto them), as JSON.
const PROBE: &str = "import json, os, mlx_lm, mlx.core as mx\n\
print(mlx_lm.__version__, mx.__version__)\n\
d = os.path.join(os.path.dirname(mlx_lm.__file__), 'models')\n\
mods = {f[:-3] for f in os.listdir(d) if f.endswith('.py') and not f.startswith('_')}\n\
try:\n    from mlx_lm.utils import MODEL_REMAPPING as r\nexcept Exception:\n    r = {}\n\
print(json.dumps(sorted(mods | {k for k, v in r.items() if v in mods})))";

/// Launch shim: apply `mx.set_cache_limit` (public MLX API) and then run the stock
/// `mlx_lm.server` entry point with the remaining arguments. `sys.argv[1]` is the limit.
const BOOTSTRAP: &str = "import sys, mlx.core as mx; mx.set_cache_limit(int(sys.argv[1])); \
sys.argv = ['mlx_lm.server'] + sys.argv[2:]; from mlx_lm.server import main; main()";

pub struct MlxAdapter {
    /// `$LLMARIO_HOME/venvs/mlx/bin/python` — created by `scripts/setup-mlx-venv.sh`.
    pub managed_venv_python: PathBuf,
}

impl MlxAdapter {
    pub fn new(home: &Path) -> Self {
        Self {
            managed_venv_python: home.join("venvs/mlx/bin/python"),
        }
    }

    /// Interpreter resolution: config → managed venv → interpreter behind `mlx_lm.server`.
    fn find_python(&self, cfg: &Config) -> Option<(PathBuf, &'static str)> {
        if let Some(p) = &cfg.backends.mlx.python {
            return Some((p.clone(), "backends.mlx.python"));
        }
        if self.managed_venv_python.is_file() {
            return Some((self.managed_venv_python.clone(), "managed venv"));
        }
        let script = which("mlx_lm.server")?;
        let first = std::fs::read_to_string(&script)
            .ok()?
            .lines()
            .next()?
            .to_string();
        let interp = first
            .strip_prefix("#!")?
            .split_whitespace()
            .next()?
            .to_string();
        Some((PathBuf::from(interp), "mlx_lm.server on PATH"))
    }
}

impl EngineAdapter for MlxAdapter {
    fn kind(&self) -> BackendKind {
        BackendKind::Mlx
    }
    fn formats(&self) -> &'static [ModelFormat] {
        &[ModelFormat::Mlx]
    }
    fn tested_version(&self) -> &'static str {
        "mlx-lm 0.31.3 / mlx 0.32.2"
    }

    fn probe(&self, hw: &HardwareReport, cfg: &Config) -> BackendStatus {
        let mut st = BackendStatus {
            kind: self.kind(),
            available: false,
            path: None,
            version: None,
            tested_version: self.tested_version().into(),
            detail: String::new(),
            architectures: None,
            build: None,
        };
        if !hw.apple_silicon {
            st.detail = "MLX requires Apple Silicon macOS".into();
            return st;
        }
        let Some((python, source)) = self.find_python(cfg) else {
            st.detail = "mlx-lm not found (run scripts/setup-mlx-venv.sh, or `pip install mlx-lm`, or set backends.mlx.python)".into();
            return st;
        };
        st.path = Some(python.clone());
        let out = Command::new(&python).args(["-c", PROBE]).output();
        match out {
            Ok(o) if o.status.success() => {
                let text = String::from_utf8_lossy(&o.stdout);
                let mut lines = text.lines();
                let mut parts = lines.next().unwrap_or("").split_whitespace();
                let lm = parts.next().unwrap_or("?").to_string();
                let mx = parts.next().unwrap_or("?").to_string();
                st.available = true;
                st.architectures = lines
                    .next()
                    .and_then(|l| serde_json::from_str::<Vec<String>>(l).ok())
                    .filter(|v| !v.is_empty())
                    .map(|v| std::sync::Arc::new(v.into_iter().collect()));
                st.version = Some(format!("mlx-lm {lm} / mlx {mx}"));
                st.detail = if lm == TESTED_MLX_LM {
                    format!("found via {source}")
                } else {
                    format!("found via {source}; mlx-lm {lm} differs from tested {TESTED_MLX_LM}")
                };
            }
            Ok(o) => {
                st.detail = format!(
                    "{} cannot import mlx_lm: {}",
                    python.display(),
                    String::from_utf8_lossy(&o.stderr)
                        .lines()
                        .last()
                        .unwrap_or("")
                )
            }
            Err(e) => st.detail = format!("cannot run {}: {e}", python.display()),
        }
        st
    }

    fn extra_memory_bytes(
        &self,
        model: &ModelEntry,
        profile: &ResolvedProfile,
        hw: &HardwareReport,
        cfg: &Config,
    ) -> u64 {
        prompt_cache_bytes(model, profile, hw, cfg)
            + buffer_cache_limit(hw, cfg)
            + PYTHON_RUNTIME_BYTES
    }

    fn launch(&self, ctx: &LaunchContext<'_>) -> Result<LaunchSpec, RuntimeError> {
        let python = ctx
            .status
            .path
            .clone()
            .ok_or_else(|| RuntimeError::BackendUnavailable(ctx.status.detail.clone()))?;
        if !ctx.model.chat_template {
            return Err(RuntimeError::Unsupported(format!(
                "'{}' has no chat template; mlx_lm.server cannot serve chat completions for it",
                ctx.model.id
            )));
        }
        let p = ctx.profile;
        let mut args: Vec<String> = vec![
            "-c".into(),
            BOOTSTRAP.into(),
            buffer_cache_limit(ctx.hw, ctx.cfg).to_string(),
            "--model".into(),
            ctx.model.path.display().to_string(),
            "--host".into(),
            "127.0.0.1".into(),
            "--port".into(),
            ctx.port.to_string(),
            "--log-level".into(),
            "WARNING".into(),
            "--max-tokens".into(),
            p.default_max_tokens.to_string(),
            "--decode-concurrency".into(),
            p.parallel.to_string(),
            "--prompt-concurrency".into(),
            p.prompt_concurrency.to_string(),
            "--prompt-cache-size".into(),
            prompt_cache_entries(p, ctx.hw, ctx.cfg).to_string(),
            "--prompt-cache-bytes".into(),
            prompt_cache_bytes(ctx.model, p, ctx.hw, ctx.cfg).to_string(),
        ];
        if let Some(d) = ctx.draft {
            args.extend(["--draft-model".into(), d.path.display().to_string()]);
            if let Some(n) = ctx.cfg.backends.mlx.draft_tokens {
                args.extend(["--num-draft-tokens".into(), n.to_string()]);
            }
        }
        args.extend(ctx.cfg.backends.mlx.extra_args.iter().cloned());
        Ok(LaunchSpec {
            program: python,
            args,
            env: vec![
                ("HF_HUB_OFFLINE".into(), "1".into()),
                ("TRANSFORMERS_OFFLINE".into(), "1".into()),
                ("HF_HUB_DISABLE_TELEMETRY".into(), "1".into()),
                ("PYTHONUNBUFFERED".into(), "1".into()),
            ],
            health_path: "/health".into(),
            upstream_model: "default_model".into(),
            notes: vec![
                "MLX allocates KV cache on demand; per-request context is enforced by the gateway"
                    .into(),
            ],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The small memory profile keeps 1 prompt-cache entry and a 512 MiB buffer cache, in the
    /// launch flags and in the memory extras.
    #[test]
    fn small_memory_profile_shrinks_mlx_reserves() {
        use llmario_core::MemoryProfile;
        let mut hw = llmario_hardware::HardwareReport::detect();
        hw.total_memory_bytes = 16 << 30;
        let m = llmario_registry::Catalog::builtin()
            .get("qwen3-8b-mlx-4bit")
            .unwrap()
            .planning_entry();
        let p = ResolvedProfile::resolve(llmario_core::ProfileKind::Latency, None);
        let adapter = MlxAdapter::new(Path::new("/nonexistent"));
        let status = BackendStatus {
            kind: BackendKind::Mlx,
            available: true,
            path: Some("/usr/bin/python3".into()),
            version: None,
            tested_version: String::new(),
            detail: String::new(),
            architectures: None,
            build: None,
        };
        let run = |cfg: &Config| {
            let plan =
                llmario_supervisor::memory::estimate(&m, &p, BackendKind::Mlx, &hw, cfg, 0, 0);
            let ctx = LaunchContext {
                model: &m,
                profile: &p,
                hw: &hw,
                cfg,
                memory: &plan,
                status: &status,
                port: 1,
                draft: None,
            };
            (
                adapter.launch(&ctx).unwrap().args,
                adapter.extra_memory_bytes(&m, &p, &hw, cfg),
            )
        };
        let flag = |a: &[String], f: &str| a.iter().position(|x| x == f).map(|i| a[i + 1].clone());
        let (std_args, std_extra) = run(&Config::default());
        assert_eq!(flag(&std_args, "--prompt-cache-size").as_deref(), Some("2"));
        assert_eq!(std_args[2], MLX_BUFFER_CACHE_LIMIT.to_string());
        let mut cfg = Config::default();
        cfg.runtime.memory_profile = MemoryProfile::Auto;
        let (args, extra) = run(&cfg);
        assert_eq!(flag(&args, "--prompt-cache-size").as_deref(), Some("1"));
        assert_eq!(args[2], SMALL_MLX_BUFFER_CACHE_LIMIT.to_string());
        let one_entry = prompt_cache_bytes(&m, &p, &hw, &cfg);
        assert_eq!(std_extra - extra, one_entry + (512 << 20));
    }

    /// A draft model resolved by the supervisor reaches `mlx_lm.server`'s flags.
    #[test]
    fn draft_model_reaches_the_launch() {
        let hw = llmario_hardware::HardwareReport::detect();
        let cat = llmario_registry::Catalog::builtin();
        let m = cat.get("qwen3-8b-mlx-4bit").unwrap().planning_entry();
        let mut d = cat.get("qwen3-1.7b-mlx-4bit").unwrap().planning_entry();
        d.path = "/models/qwen3-1.7b".into();
        let p = ResolvedProfile::resolve(llmario_core::ProfileKind::Latency, None);
        let status = BackendStatus {
            kind: BackendKind::Mlx,
            available: true,
            path: Some("/usr/bin/python3".into()),
            version: None,
            tested_version: String::new(),
            detail: String::new(),
            architectures: None,
            build: None,
        };
        let mut cfg = Config::default();
        cfg.backends.mlx.draft_tokens = Some(3);
        let plan = llmario_supervisor::memory::estimate(&m, &p, BackendKind::Mlx, &hw, &cfg, 0, 0);
        let adapter = MlxAdapter::new(Path::new("/nonexistent"));
        let args = |draft| {
            let ctx = LaunchContext {
                model: &m,
                profile: &p,
                hw: &hw,
                cfg: &cfg,
                memory: &plan,
                status: &status,
                port: 1,
                draft,
            };
            adapter.launch(&ctx).unwrap().args
        };
        let flag = |a: &[String], f: &str| a.iter().position(|x| x == f).map(|i| a[i + 1].clone());
        let with = args(Some(&d));
        assert_eq!(
            flag(&with, "--draft-model").as_deref(),
            Some("/models/qwen3-1.7b")
        );
        assert_eq!(flag(&with, "--num-draft-tokens").as_deref(), Some("3"));
        assert!(flag(&args(None), "--draft-model").is_none());
    }

    /// Phase 2 exit check from the catalog alone, on a 16 GB Mac (GPU working set 2/3 of RAM =
    /// 10.67 GiB) with this adapter's extras: Qwen3.5 9B (MLX) fits (9.01 GiB; the old formula:
    /// 11.12 GiB, refused). Gemma 4 12B (MLX) drops from 17.92 to 12.11 GiB but is still over
    /// budget; mlx-lm 0.31.3 cannot load its `gemma4_unified` model type anyway, while the GGUF
    /// build fits (see the llama.cpp adapter's test).
    #[test]
    fn catalog_models_on_a_16_gb_mac() {
        use llmario_hardware::{GpuApi, GpuInfo};
        const GIB: u64 = 1 << 30;
        let hw = HardwareReport {
            os: "macos".into(),
            os_version: "test".into(),
            arch: "aarch64".into(),
            cpu_brand: "Apple M4".into(),
            physical_cores: 10,
            logical_cores: 10,
            performance_cores: None,
            efficiency_cores: None,
            cpu_features: vec![],
            total_memory_bytes: 16 * GIB,
            available_memory_bytes: 8 * GIB,
            memory_pressure: None,
            apple_silicon: true,
            unified_memory: true,
            gpus: vec![GpuInfo {
                vendor: "apple".into(),
                name: "Apple M4".into(),
                api: GpuApi::Metal,
                memory_total_bytes: Some(16 * GIB * 2 / 3),
                memory_free_bytes: None,
                driver: None,
                cores: None,
            }],
            memory_bandwidth_gbs: None,
            memory_bandwidth_source: None,
            notes: vec![],
        };
        let catalog = llmario_registry::Catalog::builtin();
        let adapter = MlxAdapter::new(Path::new("/nonexistent"));
        let plan = |id: &str, cfg: &Config| {
            let m = catalog.get(id).unwrap().planning_entry();
            let p = ResolvedProfile::resolve(llmario_core::ProfileKind::Latency, None);
            let extra = adapter.extra_memory_bytes(&m, &p, &hw, cfg);
            llmario_supervisor::memory::estimate(&m, &p, BackendKind::Mlx, &hw, cfg, extra, 0)
        };
        let now = Config::default();
        let mut old = Config::default();
        old.runtime.kv_accounting = llmario_core::KvAccounting::Conservative;
        let qwen = plan("qwen3.5-9b-mlx-4bit", &now);
        assert!(qwen.fits, "{}", qwen.explain());
        assert!(!plan("qwen3.5-9b-mlx-4bit", &old).fits);
        let (gemma, before) = (
            plan("gemma-4-12b-mlx-4bit", &now),
            plan("gemma-4-12b-mlx-4bit", &old),
        );
        assert!(
            gemma.total_bytes < before.total_bytes * 7 / 10,
            "{}",
            gemma.explain()
        );
    }
}
