use crate::util;
use clap::Subcommand;
use llmario_core::ModelFormat;
use llmario_registry::download::{self, HubClient, PullOptions};
use llmario_registry::{Catalog, Registry};
use llmario_supervisor::memory::fmt_bytes;
use llmario_supervisor::planner;
use std::path::PathBuf;

#[derive(Subcommand)]
pub enum ModelCmd {
    /// List installed models.
    List {
        #[arg(long)]
        json: bool,
    },
    /// The model library: every downloadable model with what it is for, its size, whether it
    /// fits this computer and whether your installed engines can run it.
    Catalog {
        /// Filter by text (name, publisher, task, repo).
        filter: Option<String>,
        /// Only models that fit this computer comfortably (not tight).
        #[arg(long)]
        comfortable: bool,
        #[arg(long)]
        json: bool,
    },
    /// Download a catalog model (id or family name) with checksum verification.
    Pull {
        name: String,
        /// Re-download even if installed.
        #[arg(long)]
        force: bool,
        /// Do not reuse matching blobs from the local Hugging Face cache.
        #[arg(long)]
        no_hf_cache: bool,
    },
    /// Register a model already on disk (a .gguf file or an MLX model directory). Files are
    /// hashed, not copied, and never deleted by `remove`.
    Add {
        path: PathBuf,
        /// Local id (default: derived from the path).
        #[arg(long)]
        name: Option<String>,
        /// Family name used for backend auto-selection.
        #[arg(long)]
        family: Option<String>,
    },
    /// Remove a model (deletes files only for models downloaded by `pull`).
    Remove { id: String },
    /// Show everything recorded about a model.
    Info { id: String },
    /// Re-hash an installed model's files against the recorded checksums.
    Verify { id: String },
    /// Re-read installed models' headers (GGUF) or config.json (MLX) and update their recorded
    /// shape, including the per-layer KV layout. Files are not hashed or changed.
    Refresh {
        /// Only this model (default: all installed models).
        id: Option<String>,
    },
    /// Estimate memory for a model with a profile/context, without loading it.
    Fit {
        name: String,
        #[command(flatten)]
        rt: crate::RuntimeArgs,
    },
}

pub async fn run(cmd: ModelCmd) -> anyhow::Result<()> {
    let (paths, _cfg) = util::load_config(&Default::default())?;
    let mut reg = Registry::load(&paths.registry_file())?;
    match cmd {
        ModelCmd::List { json } => {
            let models: Vec<_> = reg
                .models
                .iter()
                .filter(|m| m.format != ModelFormat::Mock)
                .collect();
            if json {
                println!("{}", serde_json::to_string_pretty(&models)?);
                return Ok(());
            }
            if models.is_empty() {
                println!(
                    "No models installed. See `{} model catalog`.",
                    llmario_core::APP_NAME
                );
            }
            println!(
                "{:<26} {:<16} {:<5} {:<18} {:>10}  SOURCE",
                "ID", "FAMILY", "FMT", "QUANT", "SIZE"
            );
            for m in models {
                println!(
                    "{:<26} {:<16} {:<5} {:<18} {:>10}  {}",
                    m.id,
                    m.family.as_deref().unwrap_or("-"),
                    m.format.to_string(),
                    m.quantization.as_deref().unwrap_or("-"),
                    fmt_bytes(m.size_bytes),
                    m.source
                        .as_ref()
                        .map(|s| format!("{}@{}", s.repo, &s.revision[..s.revision.len().min(8)]))
                        .unwrap_or_else(|| paths.redact(&m.path))
                );
            }
        }
        ModelCmd::Catalog {
            filter,
            comfortable,
            json,
        } => {
            let (paths, cfg) = util::load_config(&Default::default())?;
            let sup = util::supervisor(cfg, paths).await?;
            let mut views = llmario_runtime::library::catalog_views(&sup);
            if comfortable {
                views.retain(|v| v.fits && !v.tight);
            }
            if let Some(f) = filter.map(|f| f.to_lowercase()) {
                views.retain(|v| {
                    [&v.id, &v.name, &v.repo, &v.description]
                        .iter()
                        .any(|s| s.to_lowercase().contains(&f))
                        || v.publisher
                            .as_deref()
                            .unwrap_or("")
                            .to_lowercase()
                            .contains(&f)
                        || v.tasks.iter().any(|t| t.contains(&f))
                });
            }
            if json {
                println!("{}", serde_json::to_string_pretty(&views)?);
                return Ok(());
            }
            let mut family = String::new();
            for v in &views {
                if v.family != family {
                    family = v.family.clone();
                    println!(
                        "\n{} — {} · {} · {} · {}\n  {}",
                        v.name,
                        v.publisher.as_deref().unwrap_or("?"),
                        v.params.as_deref().unwrap_or("?"),
                        v.license,
                        v.tasks.join(", "),
                        v.description
                    );
                }
                let status = if v.installed && v.supported != Some(false) {
                    "installed".to_string()
                } else if !v.backend_available {
                    format!("{} not installed", v.backend)
                } else if v.supported == Some(false) {
                    let needs = match v.min_engine_build {
                        Some(min) if v.backend == llmario_core::BackendKind::LlamaCpp => {
                            format!("needs newer {} (build {min} or newer)", v.backend)
                        }
                        _ => format!(
                            "needs newer {} (arch {})",
                            v.backend,
                            v.architecture.as_deref().unwrap_or("?")
                        ),
                    };
                    if v.installed {
                        format!("installed, {needs}")
                    } else {
                        needs
                    }
                } else if !v.fits {
                    format!("too large (needs ~{})", fmt_bytes(v.needs_bytes))
                } else if v.tight {
                    format!("fits, tight (needs ~{})", fmt_bytes(v.needs_bytes))
                } else {
                    format!("fits (needs ~{})", fmt_bytes(v.needs_bytes))
                };
                let speed = v
                    .speed
                    .as_ref()
                    .map(|s| format!(" · ~{:.0} tok/s", s.tokens_per_second))
                    .unwrap_or_default();
                println!(
                    "  {} {:<40} {:<9} {:>9}  {status}{speed}",
                    if v.recommended { "★" } else { " " },
                    v.id,
                    v.backend.to_string(),
                    v.approx_bytes.map(fmt_bytes).unwrap_or_default(),
                );
            }
            println!("\n★ = recommended for this computer. Pull by id, or by family for the best variant: `{} model pull qwen3.5-9b`", llmario_core::APP_NAME);
        }
        ModelCmd::Pull {
            name,
            force,
            no_hf_cache,
        } => {
            let cat = Catalog::builtin();
            let entry = match cat.get(&name) {
                Some(e) => {
                    // An exact id is pulled as asked; say so first if the installed llama.cpp
                    // cannot load it.
                    if e.min_llamacpp_build.is_some() {
                        let (paths2, cfg) = util::load_config(&Default::default())?;
                        let sup = util::supervisor(cfg, paths2).await?;
                        let have = sup
                            .statuses()
                            .get(&planner::backend_for(e.format))
                            .and_then(|s| s.too_old_for(e.min_llamacpp_build));
                        if let (Some(have), Some(min)) = (have, e.min_llamacpp_build) {
                            eprintln!(
                                "warning: {} needs llama.cpp build {min} or newer, and yours is build {have}; it will not load until the engine is updated",
                                e.id
                            );
                        }
                    }
                    e.clone()
                }
                None => {
                    let variants = cat.family(&name);
                    if variants.is_empty() {
                        anyhow::bail!(
                            "'{name}' is not in the catalog (see `{} model catalog`)",
                            llmario_core::APP_NAME
                        );
                    }
                    // Use the library's recommendation: engine installed and able to load the
                    // architecture, fits in memory, preferred engine for this hardware.
                    let (paths2, cfg) = util::load_config(&Default::default())?;
                    let sup = util::supervisor(cfg, paths2).await?;
                    let views = llmario_runtime::library::catalog_views(&sup);
                    let pick = views.iter().find(|v| v.family == name && v.recommended);
                    let Some(pick) = pick else {
                        let why: Vec<String> = views
                            .iter()
                            .filter(|v| v.family == name)
                            .map(|v| {
                                let reason = if !v.backend_available {
                                    format!("{} not installed", v.backend)
                                } else if v.supported == Some(false) {
                                    format!("needs a newer {}", v.backend)
                                } else {
                                    format!("too large (needs ~{})", fmt_bytes(v.needs_bytes))
                                };
                                format!("{}: {reason}", v.id)
                            })
                            .collect();
                        anyhow::bail!("no variant of '{name}' can run here: {}", why.join("; "));
                    };
                    let chosen = variants
                        .into_iter()
                        .find(|v| v.id == pick.id)
                        .expect("view comes from the same catalog");
                    eprintln!(
                        "family '{name}' → {} ({} via {})",
                        chosen.id,
                        chosen.format,
                        planner::backend_for(chosen.format)
                    );
                    (*chosen).clone()
                }
            };
            eprintln!(
                "pulling {} from huggingface.co/{} ({}) — license: {}",
                entry.id, entry.repo, entry.revision, entry.license
            );
            let hub = HubClient::from_env()?;
            let out = download::pull(
                &hub,
                &entry,
                &paths,
                &mut reg,
                &PullOptions {
                    force,
                    show_progress: true,
                    use_hf_cache: !no_hf_cache,
                    on_progress: None,
                },
            )
            .await?;
            let rev = out
                .entry
                .source
                .as_ref()
                .map(|s| s.revision.clone())
                .unwrap_or_default();
            println!(
                "✓ {} installed ({}; downloaded {}, reused {} from local HF cache; commit {})",
                out.entry.id,
                fmt_bytes(out.entry.size_bytes),
                fmt_bytes(out.downloaded_bytes),
                fmt_bytes(out.reused_bytes),
                &rev[..rev.len().min(12)]
            );
            println!(
                "  license: {} — review the model card before use.",
                entry.license
            );
            println!(
                "  try: {} run {} \"hello\"",
                llmario_core::APP_NAME,
                out.entry.id
            );
        }
        ModelCmd::Add { path, name, family } => {
            eprintln!("hashing files…");
            let mut e = download::add_local(&path, name.as_deref(), &mut reg)?;
            if let Some(f) = family {
                reg.models
                    .iter_mut()
                    .filter(|m| m.id == e.id)
                    .for_each(|m| m.family = Some(f.clone()));
                reg.save()?;
                e.family = Some(f);
            }
            println!(
                "✓ registered {} ({} {}, {}) — files stay at {} and will not be deleted by `remove`",
                e.id,
                e.format,
                e.quantization.as_deref().unwrap_or(""),
                fmt_bytes(e.size_bytes),
                e.path.display()
            );
        }
        ModelCmd::Remove { id } => {
            let e = download::remove(&id, &paths, &mut reg)?;
            if e.managed {
                println!(
                    "✓ removed {id} and deleted {} of downloaded files",
                    fmt_bytes(e.size_bytes)
                );
            } else {
                println!(
                    "✓ unregistered {id}; files left in place at {}",
                    e.path.display()
                );
            }
        }
        ModelCmd::Info { id } => {
            let m = reg
                .get(&id)
                .ok_or_else(|| anyhow::anyhow!("model '{id}' is not registered"))?;
            println!("{}", toml::to_string_pretty(m)?);
            println!(
                "# content hash: {}",
                m.content_hash()
                    .unwrap_or_else(|| "(missing checksums)".into())
            );
        }
        ModelCmd::Refresh { id } => {
            if let Some(id) = &id {
                anyhow::ensure!(reg.get(id).is_some(), "model '{id}' is not registered");
            }
            let mut changed = 0;
            for m in reg.models.iter_mut() {
                if id.as_ref().is_some_and(|id| *id != m.id) || m.format == ModelFormat::Mock {
                    continue;
                }
                // macOS sidecar files ("._name") recorded by older builds are not model files.
                let before = m.files.len();
                m.files.retain(|f| {
                    let name = f.name.rsplit('/').next().unwrap_or(&f.name);
                    !llmario_registry::inspect::is_os_sidecar(name)
                });
                let dropped = before - m.files.len();
                if dropped > 0 {
                    println!("✓ {}: removed {dropped} macOS sidecar file record(s)", m.id);
                }
                let shape = match llmario_registry::inspect::inspect(&m.path, false) {
                    Ok(i) => i.shape,
                    Err(e) => {
                        println!("✗ {}: cannot read ({e}); shape kept as it was", m.id);
                        changed += usize::from(dropped > 0);
                        continue;
                    }
                };
                if shape == m.shape {
                    if dropped == 0 {
                        println!("  {}: unchanged", m.id);
                    }
                    changed += usize::from(dropped > 0);
                    continue;
                }
                let layout = shape
                    .as_ref()
                    .filter(|s| !s.kv_groups.is_empty())
                    .map(|s| {
                        let full: u32 = s
                            .kv_groups
                            .iter()
                            .filter(|g| g.window.is_none())
                            .map(|g| g.layers)
                            .sum();
                        format!(
                            "KV cache in {full} of {} layers grows with the context",
                            s.n_layers
                        )
                    })
                    .unwrap_or_else(|| "shape updated".into());
                println!("✓ {}: {layout}", m.id);
                m.shape = shape;
                changed += 1;
            }
            if changed > 0 {
                reg.save()?;
            }
            println!("{changed} model(s) updated");
        }
        ModelCmd::Verify { id } => {
            let m = reg
                .get(&id)
                .ok_or_else(|| anyhow::anyhow!("model '{id}' is not registered"))?;
            eprintln!("verifying {} file(s)…", m.files.len());
            let problems = download::verify(m)?;
            if problems.is_empty() {
                println!("✓ all files match their recorded SHA-256");
            } else {
                for p in &problems {
                    println!("✗ {p}");
                }
                anyhow::bail!("{} problem(s) found", problems.len());
            }
        }
        ModelCmd::Fit { name, rt } => {
            let (paths, cfg) = util::load_config(&rt)?;
            let sup = util::supervisor(cfg, paths).await?;
            let sel = sup.select(&name)?;
            let plan = sup.plan_memory(&sel, 0);
            println!("{}", sel.reason);
            println!(
                "profile {}: {} slot(s) × {} tokens",
                sel.profile.kind, sel.profile.parallel, sel.profile.ctx_per_slot
            );
            println!("weights   {}", fmt_bytes(plan.weights_bytes));
            // Per token: only what grows with the context (full-attention layers).
            println!(
                "KV cache  {} ({:.0} KiB per token × {} tokens in the layers that grow)",
                fmt_bytes(plan.kv_cache_bytes),
                plan.kv_bytes_per_token as f64 / 1024.0,
                plan.ctx_total
            );
            println!("overhead  {}", fmt_bytes(plan.overhead_bytes));
            println!("total     {}", fmt_bytes(plan.total_bytes));
            if let Some(s) = sup.speed(&sel, &sup.autotune()) {
                let reads = if s.bytes_per_token > 0 {
                    format!("; reads ~{} per token", fmt_bytes(s.bytes_per_token))
                } else {
                    String::new()
                };
                println!(
                    "speed     ~{:.0} tok/s ({}{reads})",
                    s.tokens_per_second, s.basis
                );
            }
            println!(
                "budget    {} ({})",
                fmt_bytes(plan.budget_bytes),
                plan.budget_source
            );
            if let Some(l) = plan.gpu_layers {
                println!("gpu layers {l}");
            }
            for n in &plan.notes {
                println!("note      {n}");
            }
            if plan.fits {
                println!(
                    "✓ fits{} (largest per-request context that would fit: {} tokens)",
                    if plan.tight { ", tight" } else { "" },
                    plan.max_ctx_per_slot_that_fits.unwrap_or(0)
                );
            } else {
                println!("✗ {}", plan.refusal(&sel.model.id, &sel.profile));
                std::process::exit(2);
            }
        }
    }
    Ok(())
}
