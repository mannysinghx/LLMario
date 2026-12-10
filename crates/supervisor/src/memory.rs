//! Conservative memory estimation and budget checks.
//!
//! total = weights + KV cache (all slots, f16) + runtime overhead + backend extras
//!
//! The estimate is deliberately pessimistic: an engine that fails to load after we said it
//! fits is worse than a refusal with a clear alternative. `llmario bench` records measured
//! peak memory next to this estimate so the model can be calibrated.
//!
//! The KV cache follows the model's per-layer layout when it is known ([`kv_plan`]): only
//! full-attention layers grow with the context. Unknown layouts count every layer as full
//! attention, so the estimate never drops below what the engine allocates.

use llmario_core::{
    BackendKind, Config, KvAccounting, KvCacheType, MemoryProfile, Offload, ResolvedProfile,
    Speculative,
};
use llmario_hardware::{GpuApi, HardwareReport};
use llmario_registry::ModelEntry;
use serde::Serialize;

pub const GIB: u64 = 1024 * 1024 * 1024;
pub const MIB: u64 = 1024 * 1024;
/// f16 KV cache element width.
const KV_ELEM_BYTES: u64 = 2;
/// Tokens `mlx_lm.server` processes at once while reading a prompt (`--prefill-step-size`,
/// default 2048; llmario does not change it).
const MLX_PREFILL_STEP: u64 = 2048;
/// Machines with this much memory or less count as small (`memory_profile = "auto"`) and get a
/// comfortable target below the hard budget.
pub const SMALL_MACHINE_RAM: u64 = 16 * GIB;

/// Compute buffers of llama.cpp's MTP draft context (measured 129 MiB on Qwen3.5 9B; rounded up).
const MTP_COMPUTE_BYTES: u64 = 160 * MIB;
/// Fixed compute/runtime floor for a separate draft model (measured 66 MiB of compute buffers for
/// Qwen3.5 0.8B in llama.cpp), on top of a share of its weights.
const DRAFT_FLOOR_BYTES: u64 = 128 * MIB;

/// Tokens llama.cpp drafts per step for `speculative = "mtp"` unless `draft_tokens` is set.
pub const MTP_DEFAULT_DRAFT_TOKENS: u32 = 1;

/// Memory speculative decoding adds to the main model's plan, with a note for the plan. `draft`
/// is the resolved draft model (see `Supervisor::draft_for`). Measured on llama.cpp build 11146
/// (Qwen3.5 9B, 8k context):
/// - n-gram: nothing.
/// - MTP: llama.cpp keeps one extra copy of the recurrent state per drafted token so a rejected
///   guess can be rolled back (1 token: 50 → 100 MiB; 3 tokens: → 201 MiB), a KV cache for the
///   MTP layers over the full context (32 MiB), and compute buffers (129 MiB). The MTP layers'
///   weights are part of the model file and already counted.
/// - Draft model: its weights, its own KV cache and state (96 + 19 MiB for Qwen3.5 0.8B, as
///   planned by `kv_plan`), and compute buffers (66 MiB). No extra state copies.
pub fn speculative_bytes(
    model: &ModelEntry,
    draft: Option<&ModelEntry>,
    profile: &ResolvedProfile,
    backend: BackendKind,
    cfg: &Config,
) -> (u64, Option<String>) {
    let draft_cost = |d: &ModelEntry| {
        let w = d.weight_bytes();
        w + kv_plan(d, profile, backend, cfg).total + w / 12 + DRAFT_FLOOR_BYTES
    };
    let with_draft = |d: &ModelEntry| {
        let bytes = draft_cost(d);
        (
            bytes,
            Some(format!(
                "speculative decoding: draft model {} (+{})",
                d.id,
                fmt_bytes(bytes)
            )),
        )
    };
    let has_mtp = model.shape.as_ref().is_some_and(|s| s.mtp_layers > 0);
    match backend {
        BackendKind::LlamaCpp => match cfg.backends.llamacpp.speculative.resolve(has_mtp) {
            Speculative::Off | Speculative::Auto => (0, None),
            Speculative::Ngram => (
                0,
                Some("speculative decoding: n-gram (no extra memory)".into()),
            ),
            Speculative::Mtp => {
                let Some(s) = model.shape.as_ref().filter(|s| s.mtp_layers > 0) else {
                    return (
                        0,
                        Some("speculative = \"mtp\", but this model has no MTP layers; running without speculation".into()),
                    );
                };
                let n = cfg
                    .backends
                    .llamacpp
                    .draft_tokens
                    .unwrap_or(MTP_DEFAULT_DRAFT_TOKENS)
                    .max(1) as u64;
                let state = s.state_bytes_per_seq * profile.parallel.max(1) as u64 * n;
                let f16_kv = 2
                    * s.mtp_layers as u64
                    * s.n_kv_heads as u64
                    * s.head_dim as u64
                    * KV_ELEM_BYTES
                    * profile.total_ctx();
                let bytes = state + kv_cache_bytes(f16_kv, backend, cfg) + MTP_COMPUTE_BYTES;
                (
                    bytes,
                    Some(format!(
                        "speculative decoding: MTP, {n} token(s) per step (+{})",
                        fmt_bytes(bytes)
                    )),
                )
            }
            Speculative::Draft => draft.map(with_draft).unwrap_or((0, None)),
        },
        BackendKind::Mlx => draft.map(with_draft).unwrap_or((0, None)),
        _ => (0, None),
    }
}

/// Room kept free inside the GPU limit when splitting a model between GPU and CPU.
const OFFLOAD_MARGIN: u64 = 512 * MIB;

/// How to fit a model that needs `need` bytes into `gpu` bytes of GPU memory: MoE expert weights
/// of the first layers into RAM when the model has experts (attention stays on the GPU and only
/// the active experts are read by the CPU), else the first layers. Returns
/// `(cpu_moe_layers, gpu_layers, note)`.
fn gpu_cpu_split(
    model: &ModelEntry,
    weights: u64,
    need: u64,
    gpu: u64,
    kv_and_overhead: u64,
) -> (Option<u32>, Option<u32>, String) {
    let shape = model.shape.as_ref();
    let layers = shape
        .map(|s| s.n_layers.saturating_sub(s.mtp_layers))
        .unwrap_or(0);
    let over = (need + OFFLOAD_MARGIN).saturating_sub(gpu);
    if let Some(s) = shape.filter(|s| s.expert_bytes > 0 && layers > 0) {
        let per_layer = (s.expert_bytes / layers as u64).max(1);
        let n = over.div_ceil(per_layer).min(layers as u64) as u32;
        if n as u64 * per_layer >= over {
            return (
                Some(n),
                None,
                format!(
                    "GPU/CPU split: MoE experts of {n} of {layers} layers ({}) stay in RAM for the CPU; slower than all-GPU",
                    fmt_bytes(n as u64 * per_layer)
                ),
            );
        }
    }
    let spare = gpu.saturating_sub(kv_and_overhead + OFFLOAD_MARGIN);
    let on_gpu = if weights == 0 || layers == 0 {
        0
    } else {
        ((spare as u128 * layers as u128) / weights as u128).min(layers as u128) as u32
    };
    (
        None,
        Some(on_gpu),
        format!("GPU/CPU split: {on_gpu} of {layers} layers on the GPU, the rest on the CPU; slower than all-GPU"),
    )
}

/// Whether the small memory profile applies (`runtime.memory_profile`).
pub fn small_machine(hw: &HardwareReport, cfg: &Config) -> bool {
    match cfg.runtime.memory_profile {
        MemoryProfile::Standard => false,
        MemoryProfile::Small => true,
        MemoryProfile::Auto => hw.total_memory_bytes <= SMALL_MACHINE_RAM,
    }
}

/// On machines with 16 GB or less: the planned total that still leaves about 3/8 of memory for
/// the OS and apps (10 GiB on 16 GB, inside the Mac GPU limit of 10.67 GiB). Plans between this
/// and the budget fit but are tight. `None` on larger machines.
pub fn comfortable_bytes(hw: &HardwareReport) -> Option<u64> {
    (hw.total_memory_bytes > 0 && hw.total_memory_bytes <= SMALL_MACHINE_RAM)
        .then(|| hw.total_memory_bytes / 8 * 5)
}

/// KV-cache bytes for `f16_bytes` of f16 cache, in the cache type the engine will use. llama.cpp
/// q8_0 stores 34 bytes per 32 values: 17/32 of f16 (measured: Qwen3.5 9B 256 → 136 MiB, Gemma 4
/// 12B 128 + 480 → 68 + 255 MiB, gpt-oss-20b 192 + 18 → 102 + 9.56 MiB). MLX has no option.
fn kv_cache_bytes(f16_bytes: u64, backend: BackendKind, cfg: &Config) -> u64 {
    match (backend, cfg.backends.llamacpp.kv_cache_type) {
        (BackendKind::LlamaCpp, KvCacheType::Q8_0) => f16_bytes / 32 * 17,
        _ => f16_bytes,
    }
}

#[derive(Serialize, Clone, Debug)]
pub struct MemoryPlan {
    pub weights_bytes: u64,
    pub kv_cache_bytes: u64,
    pub overhead_bytes: u64,
    pub total_bytes: u64,
    /// Memory llmario may plan against after headroom and other loaded models.
    pub budget_bytes: u64,
    pub budget_source: String,
    pub fits: bool,
    pub ctx_total: u64,
    pub kv_bytes_per_token: u64,
    /// llama.cpp `-ngl` when only part of the model fits in dedicated VRAM.
    pub gpu_layers: Option<u32>,
    /// llama.cpp `--n-cpu-moe`: MoE expert weights of this many first layers stay in RAM for the
    /// CPU, because the whole model does not fit the GPU limit (`offload = "auto"`).
    pub cpu_moe_layers: Option<u32>,
    /// Largest per-request context that would fit with the same profile (multiple of 256).
    pub max_ctx_per_slot_that_fits: Option<u32>,
    /// Comfortable target on machines with 16 GB or less (see [`comfortable_bytes`]).
    pub comfortable_bytes: Option<u64>,
    /// Fits the budget but is above the comfortable target: other apps may be squeezed.
    pub tight: bool,
    /// LLMario's own engine with a mixture-of-experts model that exceeds the budget: these expert
    /// bytes are not planned to stay in memory and are read from disk when a token needs them.
    pub streamed_expert_bytes: u64,
    pub notes: Vec<String>,
    /// The notes that tell a person to act or to expect trouble (a tight fit, little memory free
    /// right now), also in `notes`; the app shows these when a model loads.
    pub warnings: Vec<String>,
}

impl MemoryPlan {
    pub fn explain(&self) -> String {
        let streamed = if self.streamed_expert_bytes > 0 {
            format!(
                ", of which {} of expert weights stream from disk",
                fmt_bytes(self.streamed_expert_bytes)
            )
        } else {
            String::new()
        };
        format!(
            "needs ~{} (weights {} + KV cache {} for {} tokens + overhead {}{streamed}); budget {} ({})",
            fmt_bytes(self.total_bytes),
            fmt_bytes(self.weights_bytes),
            fmt_bytes(self.kv_cache_bytes),
            self.ctx_total,
            fmt_bytes(self.overhead_bytes),
            fmt_bytes(self.budget_bytes),
            self.budget_source
        )
    }

    /// Actionable text for a refusal.
    pub fn refusal(&self, model_id: &str, profile: &ResolvedProfile) -> String {
        let mut s = format!("model '{model_id}' does not fit: {}.", self.explain());
        match self.max_ctx_per_slot_that_fits {
            Some(c) if c >= 512 => s.push_str(&format!(
                " Try a smaller context (--context {c}) or a profile with fewer parallel slots (current: {} × {} tokens).",
                profile.parallel, profile.ctx_per_slot
            )),
            _ => s.push_str(" The weights alone exceed the budget; choose a smaller model or lower-bit quantization."),
        }
        s.push_str(" Other loaded models are unloaded first when idle; memory_headroom_gb / memory_limit_gb change the budget.");
        s
    }
}

pub fn fmt_bytes(b: u64) -> String {
    if b >= GIB {
        format!("{:.2} GiB", b as f64 / GIB as f64)
    } else {
        format!("{:.0} MiB", b as f64 / MIB as f64)
    }
}

/// LLMario's engine chooses the 8-bit KV cache at or below this memory limit.
pub const NATIVE_Q8_LIMIT: u64 = 16 * GIB;

/// Memory LLMario's own engine plans beyond weights and KV cache: its runtime constant
/// (256 MiB) and its scratch buffers, which grow with the hidden size and the prompt batch.
/// The engine's planner is the authority (it refuses a load that does not fit its own plan);
/// this bound was checked against it on five models at an 8K context and a 512-token batch:
/// Qwen3-1.7B 304 MiB planned by the engine against 416 here, Qwen3.5-0.8B 343 / 368,
/// Qwen3.5-9B 437 / 512, Gemma 4 12B 379 / 500, Qwen3-Coder-30B-A3B 345 / 416. The general rule
/// (600 MiB + weights / 12) gave 643 MiB to 2.0 GiB for the same models.
pub fn native_overhead(model: &ModelEntry, profile: &ResolvedProfile) -> u64 {
    match &model.shape {
        Some(s) => 320 * MIB + 96 * s.hidden_size as u64 * profile.ubatch.max(1) as u64,
        None => 512 * MIB,
    }
}

pub fn headroom_bytes(hw: &HardwareReport, cfg: &Config) -> u64 {
    match cfg.runtime.memory_headroom_gb {
        Some(g) => (g * GIB as f64) as u64,
        None => (hw.total_memory_bytes / 10).max(2 * GIB),
    }
}

/// f16 KV-cache bytes per token with every layer as full attention; conservative fallback
/// when the architecture is unknown.
pub fn kv_bytes_per_token(model: &ModelEntry) -> u64 {
    match &model.shape {
        Some(s) => s.kv_bytes_per_token(KV_ELEM_BYTES),
        None => (model.weight_bytes() / 2000).max(64 * 1024),
    }
}

/// The KV cache planned for one model, profile and engine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvPlan {
    /// Bytes per token of context in one sequence: full-attention layers only.
    pub growing_per_token: u64,
    /// Bytes that stop growing: sliding-window caches at their cap plus fixed state, all slots.
    pub bounded: u64,
    /// Total for the profile's context and slots.
    pub total: u64,
    /// The model's per-layer layout was used (else every layer counts as full attention).
    pub per_layer: bool,
    /// One-line description of the layout, for notes.
    pub layout: String,
}

/// Cells a sliding-window cache holds: the window of every sequence plus the tokens processed
/// at once, rounded up to 256. Measured on llama.cpp (8k context, 1 slot, micro-batch 512):
/// Gemma 4 12B window 1024 → 1536 cells, gpt-oss-20b window 128 → 768 cells. For several slots
/// this assumes one window per slot (not yet measured; it can only overestimate).
fn window_cells(window: u64, parallel: u64, batch: u64) -> u64 {
    (window * parallel + batch).div_ceil(256) * 256
}

/// Plan the KV cache: full-attention layers for the whole context, sliding-window layers up to
/// their window, recurrent / linear-attention layers as fixed state per sequence. Falls back to
/// every layer as full attention when the layout is unknown or `kv_accounting = "conservative"`.
pub fn kv_plan(
    model: &ModelEntry,
    profile: &ResolvedProfile,
    backend: BackendKind,
    cfg: &Config,
) -> KvPlan {
    let parallel = profile.parallel.max(1) as u64;
    let full_cells = profile.total_ctx();
    let Some(shape) = &model.shape else {
        let per = kv_bytes_per_token(model);
        return KvPlan {
            growing_per_token: per,
            bounded: 0,
            total: per * full_cells,
            per_layer: false,
            layout: "layout unknown".into(),
        };
    };
    let per_layer =
        cfg.runtime.kv_accounting == KvAccounting::PerLayer && !shape.kv_groups.is_empty();
    let groups = if per_layer {
        shape.kv_groups.clone()
    } else {
        shape.conservative_groups()
    };
    let batch = match backend {
        BackendKind::Mlx => MLX_PREFILL_STEP,
        _ => profile.ubatch as u64,
    };
    let (mut growing, mut bounded, mut total) = (0u64, 0u64, 0u64);
    let (mut full_layers, mut parts) = (0u32, Vec::new());
    for g in &groups {
        let per = kv_cache_bytes(g.bytes_per_token(KV_ELEM_BYTES), backend, cfg);
        match g.window {
            None => {
                growing += per;
                total += per * full_cells;
                full_layers += g.layers;
            }
            Some(w) => {
                let cap = window_cells(w as u64, parallel, batch);
                bounded += per * cap;
                total += per * cap.min(full_cells);
                parts.push(format!("{} sliding-window (window {w})", g.layers));
            }
        }
    }
    let state = if per_layer {
        shape.state_bytes_per_seq * parallel
    } else {
        0
    };
    bounded += state;
    total += state;
    let mut layout = format!("{full_layers} of {} layers full attention", shape.n_layers);
    for p in parts {
        layout.push_str(&format!(", {p}"));
    }
    if state > 0 {
        layout.push_str(&format!(", fixed state {}", fmt_bytes(state)));
    }
    if kv_cache_bytes(32, backend, cfg) != 32 {
        layout.push_str(", 8-bit KV cache (q8_0)");
    }
    KvPlan {
        growing_per_token: growing,
        bounded,
        total,
        per_layer,
        layout,
    }
}

/// Weight bytes `backend` keeps in memory: the weight files' size, less what llama.cpp reads
/// from the file on demand and never loads (`ModelShape::on_demand_bytes`). The other engines
/// load every tensor.
pub fn resident_weight_bytes(model: &ModelEntry, backend: BackendKind) -> u64 {
    let all = model.weight_bytes();
    match (&model.shape, backend) {
        (Some(s), BackendKind::LlamaCpp) => all.saturating_sub(s.on_demand_bytes),
        _ => all,
    }
}

/// Estimate memory for serving `model` with `profile` on `backend`. `reserved_by_others` is
/// memory held by engines that will stay loaded; `backend_extra` comes from the adapter.
pub fn estimate(
    model: &ModelEntry,
    profile: &ResolvedProfile,
    backend: BackendKind,
    hw: &HardwareReport,
    cfg: &Config,
    backend_extra: u64,
    reserved_by_others: u64,
) -> MemoryPlan {
    let mut notes = Vec::new();
    let weights = resident_weight_bytes(model, backend);
    let on_demand = model.weight_bytes() - weights;
    if on_demand > 0 {
        notes.push(format!(
            "{} of the model file is a lookup table that llama.cpp reads from storage when needed; it is not counted as memory (what has been read stays in the file cache, which the OS drops first)",
            fmt_bytes(on_demand)
        ));
    }
    let ctx_total = profile.total_ctx();
    if model.shape.is_none() {
        notes.push(
            "model shape unknown: KV cache estimated as weights/2000 per token (conservative)"
                .into(),
        );
    }
    let kvp = kv_plan(model, profile, backend, cfg);
    if kvp.per_layer {
        notes.push(format!("KV cache per layer: {}", kvp.layout));
    } else if kv_cache_bytes(32, backend, cfg) != 32 {
        notes.push("8-bit KV cache (q8_0)".into());
    }
    let mut kv_per_token = kvp.growing_per_token;
    let mut kv = kvp.total;
    let mut kv_bounded = kvp.bounded;
    let native = backend == BackendKind::Native;
    // Compute buffers, tokenizer, runtime: fixed floor plus a share of weights. LLMario's own
    // engine plans these itself, far more tightly (see `native_overhead`).
    let overhead = if native {
        native_overhead(model, profile)
    } else {
        600 * MIB + weights / 12
    } + backend_extra;
    let mut total = weights + kv + overhead;

    let headroom = headroom_bytes(hw, cfg);
    let ram_budget = hw.total_memory_bytes.saturating_sub(headroom);
    let limit = cfg.runtime.memory_limit_gb.map(|g| (g * GIB as f64) as u64);

    let gpu = hw.primary_gpu();
    let gpu_cap = cfg
        .runtime
        .gpu_memory_limit_gb
        .map(|g| (g * GIB as f64) as u64);
    let offload =
        backend == BackendKind::LlamaCpp && cfg.backends.llamacpp.offload == Offload::Auto;
    let mut cpu_moe_layers = None;
    // LLMario's own engine runs mixture-of-experts models on the CPU from mapped system memory,
    // so the GPU working-set limit does not apply to them.
    let native_moe =
        backend == BackendKind::Native && model.shape.as_ref().is_some_and(|s| s.expert_bytes > 0);
    let (mut budget, mut source, mut gpu_layers) = match gpu {
        Some(_) if native_moe => (
            ram_budget,
            format!(
                "system RAM {} − headroom {} (LLMario's engine runs mixture-of-experts models on the CPU)",
                fmt_bytes(hw.total_memory_bytes),
                fmt_bytes(headroom)
            ),
            Some(0),
        ),
        Some(g) if g.api == GpuApi::Metal => {
            let detected = g.memory_total_bytes.unwrap_or(ram_budget);
            let ws = gpu_cap.map_or(detected, |c| c.min(detected));
            if offload && total > ws.min(ram_budget) && total <= ram_budget {
                // Two limits: the GPU working set holds what the GPU uses; the rest stays in RAM.
                let (moe, layers, note) = gpu_cpu_split(model, weights, total, ws, kv + overhead);
                notes.push(note);
                cpu_moe_layers = moe;
                (
                    ram_budget,
                    format!(
                        "unified memory: GPU working set {} plus RAM for the CPU part, up to RAM {} − headroom {}",
                        fmt_bytes(ws),
                        fmt_bytes(hw.total_memory_bytes),
                        fmt_bytes(headroom)
                    ),
                    layers,
                )
            } else {
                (
                    ws.min(ram_budget),
                    format!(
                        "unified memory: min(GPU working set {}, RAM {} − headroom {})",
                        fmt_bytes(ws),
                        fmt_bytes(hw.total_memory_bytes),
                        fmt_bytes(headroom)
                    ),
                    None,
                )
            }
        }
        Some(g) if g.api == GpuApi::Cuda && g.memory_total_bytes.is_some() => {
            let vram = g
                .memory_free_bytes
                .or(g.memory_total_bytes)
                .unwrap_or(0)
                .saturating_sub(512 * MIB);
            let vram = gpu_cap.map_or(vram, |c| c.min(vram));
            if total <= vram {
                (
                    vram,
                    format!("free VRAM on {} (minus 512 MiB)", g.name),
                    None,
                )
            } else if offload && model.shape.as_ref().is_some_and(|s| s.expert_bytes > 0) {
                // MoE: keep attention on the GPU and some layers' experts in RAM (unvalidated).
                let (moe, layers, note) = gpu_cpu_split(model, weights, total, vram, kv + overhead);
                notes.push(format!("{note} (NVIDIA path not yet validated)"));
                cpu_moe_layers = moe;
                (
                    ram_budget,
                    format!(
                        "system RAM {} − headroom {} (hybrid CPU/GPU)",
                        fmt_bytes(hw.total_memory_bytes),
                        fmt_bytes(headroom)
                    ),
                    layers,
                )
            } else {
                // Hybrid offload: KV + overhead stay on GPU, remaining VRAM takes weight layers.
                let n_layers = model.shape.as_ref().map(|s| s.n_layers).unwrap_or(0);
                let spare = vram.saturating_sub(kv + overhead);
                let layers = if weights == 0 || n_layers == 0 {
                    0
                } else {
                    ((spare as u128 * n_layers as u128) / weights as u128) as u32
                };
                notes.push(format!(
                    "partial GPU offload: {layers}/{n_layers} layers in VRAM, rest on CPU (expect lower decode speed; unvalidated path)"
                ));
                (
                    ram_budget,
                    format!(
                        "system RAM {} − headroom {} (hybrid CPU/GPU)",
                        fmt_bytes(hw.total_memory_bytes),
                        fmt_bytes(headroom)
                    ),
                    Some(layers),
                )
            }
        }
        _ => (
            ram_budget,
            format!(
                "system RAM {} − headroom {}",
                fmt_bytes(hw.total_memory_bytes),
                fmt_bytes(headroom)
            ),
            None,
        ),
    };
    if let Some(l) = limit {
        if l < budget {
            budget = l;
            source = format!("memory_limit_gb = {:.1}", l as f64 / GIB as f64);
        }
    }
    if reserved_by_others > 0 {
        budget = budget.saturating_sub(reserved_by_others);
        source.push_str(&format!(
            ", minus {} held by other loaded models",
            fmt_bytes(reserved_by_others)
        ));
    }
    if gpu.is_none() {
        gpu_layers = Some(0);
    }

    // LLMario's engine stores the KV cache in 8 bits (q8_0, 17/32 of f16) when the limit it is
    // given is 16 GiB or less and every head is a multiple of 32 wide (`kv_choice` in
    // `crates/engine/server`); fixed recurrent state stays as it is.
    if native
        && budget <= NATIVE_Q8_LIMIT
        && model.shape.as_ref().is_some_and(|s| s.head_dim % 32 == 0)
    {
        let state = if kvp.per_layer {
            model.shape.as_ref().map_or(0, |s| s.state_bytes_per_seq)
                * profile.parallel.max(1) as u64
        } else {
            0
        };
        let q8 = |b: u64| b.saturating_sub(state) / 32 * 17 + state.min(b);
        kv = q8(kv);
        kv_bounded = q8(kv_bounded);
        kv_per_token = kv_per_token / 32 * 17;
        total = weights + kv + overhead;
        notes.push("8-bit KV cache (q8_0): LLMario's engine uses it when its memory limit is 16 GiB or less".into());
    }
    let mut fits = total <= budget;
    // Last resort for LLMario's engine with a mixture-of-experts model: plan the dense weights
    // and a resident share of the experts (a quarter, or four tokens' worth of active experts if
    // that is more) and read the rest from disk when needed — the engine's planner applies the
    // same rule (`ExpertsStreamed`).
    let mut streamed_expert_bytes = 0;
    if !fits && native_moe {
        let s = model.shape.as_ref().expect("native_moe has a shape");
        let share = (s.expert_bytes / 4)
            .max(4 * s.active_expert_bytes)
            .min(s.expert_bytes);
        let streamed = s.expert_bytes - share;
        if streamed > 0 && total - streamed <= budget {
            fits = true;
            streamed_expert_bytes = streamed;
            notes.push(format!(
                "streams experts: {} of the {} of expert weights stay in memory, the rest is read from disk when a token needs it (slower replies)",
                fmt_bytes(share),
                fmt_bytes(s.expert_bytes)
            ));
        }
    }
    let resident_total = total - streamed_expert_bytes;
    let max_ctx = {
        // Only full-attention layers grow with the context; the rest is counted at its cap.
        let avail = budget.saturating_sub(weights - streamed_expert_bytes + overhead + kv_bounded);
        let per_slot_tokens = avail / (kv_per_token.max(1) * profile.parallel.max(1) as u64);
        let c = (per_slot_tokens / 256 * 256).min(u32::MAX as u64) as u32;
        (c > 0).then_some(c)
    };
    let comfortable = comfortable_bytes(hw);
    let tight = fits && comfortable.is_some_and(|c| resident_total > c);
    let mut warnings = Vec::new();
    if let (true, Some(c)) = (tight, comfortable) {
        warnings.push(format!(
            "tight: above the comfortable {} for a computer with {} of memory; close other apps before loading",
            fmt_bytes(c),
            fmt_bytes(hw.total_memory_bytes)
        ));
    }
    let available_now = hw.available_memory_bytes + reserved_by_others;
    let resident_weights = weights - streamed_expert_bytes;
    // "Available" (free and inactive pages) alone does not tell whether the weights will stay
    // in memory: the OS can also compress or swap what other apps hold. Where the OS reports its
    // own pressure level (macOS), "normal" means it still can, and only the milder warning below
    // is given. Otherwise this warning names a risk, not a certainty. Measured on one 64 GB Mac:
    // - 2026-11-16, level "warning", swap 40 of 42 GB used, about 5 GiB available: a 6.5 GiB
    //   model read 13 GiB from storage to answer one short question (23 s).
    // - 2026-12-10, level "normal", about 12 GiB available: a model that loads 23 GiB answered
    //   at its usual 95 to 101 tokens/s; swap grew by 1.4 GB.
    // - 2026-12-10, seconds after another engine exited, level not "normal", 0 MiB available:
    //   the same model answered at 53 tokens/s, about half its usual speed.
    let os_can_make_room = hw.memory_pressure.as_deref() == Some("normal");
    if fits && available_now < resident_weights && !os_can_make_room {
        let pressure = match hw.memory_pressure.as_deref() {
            Some(level) => format!(", and the system reports memory pressure ({level})"),
            None => String::new(),
        };
        warnings.push(format!(
            "only {} is available right now, less than the weights ({}){pressure}: the weights may not stay in memory; when they do not, the model is read from storage again for every token and replies are very slow; close other apps first, or use a smaller model",
            fmt_bytes(hw.available_memory_bytes),
            fmt_bytes(resident_weights)
        ));
    } else if fits && available_now < resident_total {
        warnings.push(format!(
            "only {} is currently available; the OS may compress or swap other apps while loading",
            fmt_bytes(hw.available_memory_bytes)
        ));
    }
    notes.extend(warnings.iter().cloned());

    MemoryPlan {
        weights_bytes: weights,
        kv_cache_bytes: kv,
        overhead_bytes: overhead,
        total_bytes: total,
        budget_bytes: budget,
        budget_source: source,
        fits,
        ctx_total,
        kv_bytes_per_token: kv_per_token,
        gpu_layers,
        cpu_moe_layers,
        max_ctx_per_slot_that_fits: max_ctx,
        comfortable_bytes: comfortable,
        tight,
        streamed_expert_bytes,
        notes,
        warnings,
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use llmario_core::{ModelFormat, ProfileKind};
    use llmario_hardware::GpuInfo;
    use llmario_registry::{FileRecord, ModelShape};

    pub fn hw(total_gib: u64, gpu: Option<GpuInfo>) -> HardwareReport {
        HardwareReport {
            os: "test".into(),
            os_version: "test".into(),
            arch: "aarch64".into(),
            cpu_brand: "test".into(),
            physical_cores: 8,
            logical_cores: 8,
            performance_cores: None,
            efficiency_cores: None,
            cpu_features: vec![],
            total_memory_bytes: total_gib * GIB,
            available_memory_bytes: total_gib * GIB / 2,
            memory_pressure: None,
            apple_silicon: false,
            unified_memory: false,
            gpus: gpu.into_iter().collect(),
            memory_bandwidth_gbs: None,
            memory_bandwidth_source: None,
            notes: vec![],
        }
    }

    pub fn model(weights_gib: f64) -> ModelEntry {
        ModelEntry {
            id: "m".into(),
            family: None,
            format: ModelFormat::Gguf,
            path: "/x.gguf".into(),
            managed: false,
            source: None,
            license: None,
            architecture: None,
            quantization: None,
            // Qwen3-8B-like: 36 layers × 8 KV heads × 128 dim → 144 KiB/token at f16.
            shape: Some(ModelShape {
                n_layers: 36,
                n_heads: 32,
                n_kv_heads: 8,
                head_dim: 128,
                hidden_size: 4096,
                context_max: Some(40960),
                kv_groups: vec![],
                state_bytes_per_seq: 0,
                mtp_layers: 0,
                bytes_per_token: 0,
                expert_bytes: 0,
                active_expert_bytes: 0,
                on_demand_bytes: 0,
            }),
            chat_template: true,
            files: vec![FileRecord {
                name: "x.gguf".into(),
                size: (weights_gib * GIB as f64) as u64,
                sha256: None,
            }],
            size_bytes: (weights_gib * GIB as f64) as u64,
            added_at: String::new(),
        }
    }

    use llmario_registry::KvGroup;

    const MIB_: u64 = 1024 * 1024;

    fn group(layers: u32, heads: u32, dim: u32, window: Option<u32>) -> KvGroup {
        KvGroup {
            layers,
            n_kv_heads: heads,
            head_dim: dim,
            window,
        }
    }

    /// A model with the given per-layer layout (weights 1 GiB; only the KV cache is checked).
    fn layered(n_layers: u32, groups: Vec<KvGroup>, state: u64) -> ModelEntry {
        let mut m = model(1.0);
        let s = m.shape.as_mut().unwrap();
        s.n_layers = n_layers;
        s.kv_groups = groups;
        s.state_bytes_per_seq = state;
        m
    }

    fn latency() -> ResolvedProfile {
        ResolvedProfile::resolve(ProfileKind::Latency, None)
    }

    /// llama.cpp build 11146 with llmario's latency flags (8192 context, 1 slot, micro-batch 512)
    /// reported these allocations; the planner must match them exactly.
    #[test]
    fn matches_llama_cpp_allocations() {
        let cfg = Config::default();
        // Qwen3.5 9B: 8 of 32 layers full attention (4 KV heads × 256); recurrent state
        // R 2.25 MiB + S 48 MiB = 52_690_944 bytes. llama.cpp: KV 256 MiB, RS 50.25 MiB.
        let q = layered(32, vec![group(8, 4, 256, None)], 52_690_944);
        let p = kv_plan(&q, &latency(), BackendKind::LlamaCpp, &cfg);
        assert_eq!(p.total, 256 * MIB_ + 52_690_944);
        assert!(
            p.per_layer && p.layout.contains("8 of 32 layers"),
            "{}",
            p.layout
        );
        // Gemma 4 12B: 8 full layers (1 KV head × 512) + 40 sliding (8 × 256, window 1024).
        // llama.cpp: non-SWA 128 MiB (8192 cells) + SWA 480 MiB (1536 cells).
        let g = layered(
            48,
            vec![group(8, 1, 512, None), group(40, 8, 256, Some(1024))],
            0,
        );
        assert_eq!(
            kv_plan(&g, &latency(), BackendKind::LlamaCpp, &cfg).total,
            (128 + 480) * MIB_
        );
        // gpt-oss-20b: 12 full + 12 sliding (window 128), 8 KV heads × 64.
        // llama.cpp: non-SWA 192 MiB + SWA 18 MiB (768 cells).
        let o = layered(
            24,
            vec![group(12, 8, 64, None), group(12, 8, 64, Some(128))],
            0,
        );
        assert_eq!(
            kv_plan(&o, &latency(), BackendKind::LlamaCpp, &cfg).total,
            (192 + 18) * MIB_
        );
    }

    #[test]
    fn unknown_layout_and_conservative_switch_count_every_layer() {
        let g = layered(
            48,
            vec![group(8, 1, 512, None), group(40, 8, 256, Some(1024))],
            0,
        );
        let mut cfg = Config::default();
        cfg.runtime.kv_accounting = KvAccounting::Conservative;
        let every_layer = 2 * 48 * 8 * 128 * 2 * 8192;
        let p = kv_plan(&g, &latency(), BackendKind::LlamaCpp, &cfg);
        assert!(!p.per_layer);
        assert_eq!(p.total, every_layer);
        let unknown = layered(48, vec![], 0);
        assert_eq!(
            kv_plan(
                &unknown,
                &latency(),
                BackendKind::LlamaCpp,
                &Config::default()
            )
            .total,
            every_layer
        );
    }

    #[test]
    fn sliding_windows_stop_growing_and_mlx_holds_a_prefill_step() {
        let cfg = Config::default();
        let swa = layered(1, vec![group(1, 1, 128, Some(1024))], 0);
        let short = ResolvedProfile::resolve(ProfileKind::Latency, Some(512));
        let long = ResolvedProfile::resolve(ProfileKind::Latency, Some(65536));
        let per = 2 * 128 * 2;
        // Never more than the context, never more than window + batch.
        assert_eq!(
            kv_plan(&swa, &short, BackendKind::LlamaCpp, &cfg).total,
            per * 512
        );
        assert_eq!(
            kv_plan(&swa, &long, BackendKind::LlamaCpp, &cfg).total,
            per * 1536
        );
        assert_eq!(
            kv_plan(&swa, &long, BackendKind::Mlx, &cfg).total,
            per * 3072
        );
        assert_eq!(
            kv_plan(&swa, &long, BackendKind::Mlx, &cfg).growing_per_token,
            0
        );
    }

    #[test]
    fn gemma_4_12b_fits_a_16_gb_mac_with_its_real_layout() {
        // 16 GB Mac: GPU working set 2/3 of RAM (10.67 GiB, as hardware detection estimates it).
        // Weights as in the catalog (6.50 GiB, Q4_0).
        let mut gpu = metal(0);
        gpu.memory_total_bytes = Some(16 * GIB * 2 / 3);
        let h = hw(16, Some(gpu));
        let mut g = layered(
            48,
            vec![group(8, 1, 512, None), group(40, 8, 256, Some(1024))],
            0,
        );
        g.files[0].size = 6_979_321_856;
        g.size_bytes = 6_979_321_856;
        let shape = g.shape.as_mut().unwrap();
        shape.n_kv_heads = 8;
        shape.head_dim = 512;
        let cfg = Config::default();
        // llama.cpp extras: --cache-ram 1 GiB + 2 context checkpoints of the 480 MiB window cache.
        let extra = (1024 + 2 * 480) * MIB_;
        let now = estimate(&g, &latency(), BackendKind::LlamaCpp, &h, &cfg, extra, 0);
        assert!(now.fits, "{}", now.explain());
        assert!(now.notes.iter().any(|n| n.contains("KV cache per layer")));
        let mut old = cfg.clone();
        old.runtime.kv_accounting = KvAccounting::Conservative;
        let before = estimate(&g, &latency(), BackendKind::LlamaCpp, &h, &old, extra, 0);
        assert!(
            !before.fits,
            "the old formula refused it: {}",
            before.explain()
        );
    }

    #[test]
    fn max_context_solves_only_for_the_growing_part() {
        let h = hw(16, Some(metal(10)));
        let cfg = Config::default();
        let g = layered(
            48,
            vec![group(8, 1, 512, None), group(40, 8, 256, Some(1024))],
            0,
        );
        let p = ResolvedProfile::resolve(ProfileKind::Latency, Some(1 << 20));
        let plan = estimate(&g, &p, BackendKind::LlamaCpp, &h, &cfg, 0, 0);
        let c = plan.max_ctx_per_slot_that_fits.unwrap();
        let retry = estimate(
            &g,
            &ResolvedProfile::resolve(ProfileKind::Latency, Some(c)),
            BackendKind::LlamaCpp,
            &h,
            &cfg,
            0,
            0,
        );
        assert!(
            retry.fits,
            "the suggested context fits: {}",
            retry.explain()
        );
        assert!(c > 100_000, "only 16 KiB/token grows: {c}");
    }

    /// llama.cpp build 11146 with `-ctk q8_0 -ctv q8_0` (latency flags, 8192 context) reported
    /// these allocations on Metal and CPU; recurrent state stays f32.
    #[test]
    fn q8_0_kv_matches_llama_cpp_allocations() {
        let mut cfg = Config::default();
        cfg.backends.llamacpp.kv_cache_type = KvCacheType::Q8_0;
        let q = layered(32, vec![group(8, 4, 256, None)], 52_690_944);
        let p = kv_plan(&q, &latency(), BackendKind::LlamaCpp, &cfg);
        assert_eq!(p.total, 136 * MIB_ + 52_690_944);
        assert!(p.layout.contains("8-bit"), "{}", p.layout);
        let g = layered(
            48,
            vec![group(8, 1, 512, None), group(40, 8, 256, Some(1024))],
            0,
        );
        assert_eq!(
            kv_plan(&g, &latency(), BackendKind::LlamaCpp, &cfg).total,
            (68 + 255) * MIB_
        );
        let o = layered(
            24,
            vec![group(12, 8, 64, None), group(12, 8, 64, Some(128))],
            0,
        );
        // 102 MiB + 9.5625 MiB
        assert_eq!(
            kv_plan(&o, &latency(), BackendKind::LlamaCpp, &cfg).total,
            102 * MIB_ + 10_027_008
        );
        // MLX has no KV quantization; the setting only applies to llama.cpp.
        assert_eq!(
            kv_plan(&q, &latency(), BackendKind::Mlx, &cfg).total,
            256 * MIB_ + 52_690_944
        );
        // Conservative accounting (no layout) is scaled too.
        let plain = layered(36, vec![], 0);
        assert_eq!(
            kv_plan(&plain, &latency(), BackendKind::LlamaCpp, &cfg).total,
            2 * 36 * 8 * 128 * 2 * 8192 / 32 * 17
        );
    }

    #[test]
    fn small_machine_follows_memory_profile() {
        let mut cfg = Config::default();
        let (h16, h24) = (hw(16, None), hw(24, None));
        assert!(!small_machine(&h16, &cfg), "standard by default");
        cfg.runtime.memory_profile = MemoryProfile::Auto;
        assert!(small_machine(&h16, &cfg) && !small_machine(&h24, &cfg));
        cfg.runtime.memory_profile = MemoryProfile::Small;
        assert!(small_machine(&h24, &cfg));
    }

    #[test]
    fn plans_above_the_comfortable_target_are_tight() {
        // 16 GB Mac: budget 10.67 GiB (GPU working set), comfortable 10 GiB.
        let mut gpu = metal(0);
        gpu.memory_total_bytes = Some(16 * GIB * 2 / 3);
        let h = hw(16, Some(gpu));
        assert_eq!(comfortable_bytes(&h), Some(10 * GIB));
        let cfg = Config::default();
        let p = latency();
        let plan =
            |weights: f64| estimate(&model(weights), &p, BackendKind::LlamaCpp, &h, &cfg, 0, 0);
        let roomy = plan(6.0);
        assert!(roomy.fits && !roomy.tight, "{}", roomy.explain());
        let tight = plan(7.9);
        assert!(
            tight.total_bytes > 10 * GIB && tight.fits,
            "{}",
            tight.explain()
        );
        assert!(tight.tight && tight.notes.iter().any(|n| n.starts_with("tight:")));
        let over = plan(9.5);
        assert!(!over.fits && !over.tight, "too big is not tight");
        // Larger machines have no comfortable target.
        let big = estimate(
            &model(7.9),
            &p,
            BackendKind::LlamaCpp,
            &hw(32, None),
            &cfg,
            0,
            0,
        );
        assert!(big.comfortable_bytes.is_none() && !big.tight);
    }

    /// Speculative decoding costs as llama.cpp allocated them (Qwen3.5 9B, 8192 context).
    #[test]
    fn speculative_memory_matches_llama_cpp() {
        let mut cfg = Config::default();
        let mut q = layered(33, vec![group(8, 4, 256, None)], 52_690_944);
        let p = latency();
        assert_eq!(
            speculative_bytes(&q, None, &p, BackendKind::LlamaCpp, &cfg).0,
            0,
            "off"
        );
        cfg.backends.llamacpp.speculative = Speculative::Ngram;
        assert_eq!(
            speculative_bytes(&q, None, &p, BackendKind::LlamaCpp, &cfg).0,
            0,
            "n-gram"
        );
        cfg.backends.llamacpp.speculative = Speculative::Mtp;
        let (none, note) = speculative_bytes(&q, None, &p, BackendKind::LlamaCpp, &cfg);
        assert!(none == 0 && note.unwrap().contains("no MTP layers"));
        q.shape.as_mut().unwrap().mtp_layers = 1;
        // 1 drafted token: one extra state copy (50.25 MiB) + MTP KV 32 MiB + 160 MiB compute.
        let (b, note) = speculative_bytes(&q, None, &p, BackendKind::LlamaCpp, &cfg);
        assert_eq!(b, 52_690_944 + 32 * MIB_ + 160 * MIB_);
        assert!(note.unwrap().contains("1 token(s)"));
        // 3 drafted tokens keep 3 extra copies (llama.cpp: 201 MiB of state in total).
        cfg.backends.llamacpp.draft_tokens = Some(3);
        assert_eq!(
            speculative_bytes(&q, None, &p, BackendKind::LlamaCpp, &cfg).0,
            3 * 52_690_944 + 32 * MIB_ + 160 * MIB_
        );
        // Draft model: weights + its own KV and state + a share of its weights + floor.
        cfg.backends.llamacpp.speculative = Speculative::Draft;
        let d = layered(24, vec![group(6, 2, 256, None)], 20_201_472);
        let w = d.weight_bytes();
        let (b, note) = speculative_bytes(&q, Some(&d), &p, BackendKind::LlamaCpp, &cfg);
        assert_eq!(b, w + 96 * MIB_ + 20_201_472 + w / 12 + 128 * MIB_);
        assert!(note.unwrap().contains("draft model"));
        assert_eq!(
            speculative_bytes(&q, None, &p, BackendKind::LlamaCpp, &cfg).0,
            0
        );
    }

    /// A gpt-oss-20b-sized MoE model: 11.28 GiB, 24 layers (12 full attention, 12 sliding with a
    /// 128-token window, 8 KV heads × 64), ~10.4 GiB of experts.
    fn moe_model() -> ModelEntry {
        let mut m = layered(
            24,
            vec![group(12, 8, 64, None), group(12, 8, 64, Some(128))],
            0,
        );
        let w = (11.28 * GIB as f64) as u64;
        m.files[0].size = w;
        m.size_bytes = w;
        let s = m.shape.as_mut().unwrap();
        s.expert_bytes = 10_400_000_000;
        s.active_expert_bytes = 10_400_000_000 / 8;
        m
    }

    fn mac16() -> HardwareReport {
        let mut gpu = metal(0);
        gpu.memory_total_bytes = Some(16 * GIB * 2 / 3);
        hw(16, Some(gpu))
    }

    /// LLMario's own engine runs mixture-of-experts models on the CPU: on a 16 GB Mac it budgets
    /// them against RAM (not the GPU limit), and a model larger than RAM streams its experts.
    #[test]
    fn native_engine_moe_on_a_16_gb_mac() {
        let h = mac16();
        let p = latency();
        let cfg = Config::default();
        // An 11.3 GiB MoE: over the GPU limit (refused for llama.cpp without offload), within RAM
        // for the native engine, nothing streamed.
        let m = moe_model();
        let ll = estimate(&m, &p, BackendKind::LlamaCpp, &h, &cfg, 256 * MIB_, 0);
        assert!(!ll.fits);
        let nat = estimate(&m, &p, BackendKind::Native, &h, &cfg, 256 * MIB_, 0);
        assert!(nat.fits, "{}", nat.explain());
        assert_eq!(nat.streamed_expert_bytes, 0);
        assert!(nat.budget_source.contains("mixture-of-experts"));
        // Qwen3-Coder-30B-A3B (17.3 GiB, 17.55 GB of experts, 1.10 GB active per token): larger
        // than RAM, so a quarter of the experts stay planned and the rest stream.
        let mut big = moe_model();
        let w = 18_556_689_568u64;
        big.files[0].size = w;
        big.size_bytes = w;
        let sh = big.shape.as_mut().unwrap();
        sh.expert_bytes = 17_553_162_240;
        sh.active_expert_bytes = 1_097_072_640;
        let nat = estimate(&big, &p, BackendKind::Native, &h, &cfg, 256 * MIB_, 0);
        assert!(nat.fits, "{}", nat.explain());
        assert_eq!(
            nat.streamed_expert_bytes,
            17_553_162_240 - 17_553_162_240 / 4
        );
        assert!(nat.notes.iter().any(|n| n.contains("streams experts")));
        // llama.cpp without offload still refuses it.
        let ll = estimate(&big, &p, BackendKind::LlamaCpp, &h, &cfg, 256 * MIB_, 0);
        assert!(!ll.fits);
    }

    /// LLMario's engine is planned with its own, tighter numbers: a 5.28 GiB 9B model on an
    /// 8 GiB CPU-only machine (6 GiB budget) is refused under the general overhead rule and fits
    /// under the engine's (its planner gives 5.89 GiB for Qwen3.5-9B Q4_K_M at an 8K context).
    #[test]
    fn native_engine_estimate_follows_the_engines_planner() {
        let h = hw(8, None);
        let p = latency();
        let cfg = Config::default();
        // Qwen3.5-9B: 8 full-attention layers of 4 KV heads × 256, 24 recurrent layers.
        let mut m = layered(32, vec![group(8, 4, 256, None)], 50 * MIB_);
        let w = (5.28 * GIB as f64) as u64;
        m.files[0].size = w;
        m.size_bytes = w;
        m.shape.as_mut().unwrap().head_dim = 256;
        let ll = estimate(&m, &p, BackendKind::LlamaCpp, &h, &cfg, 0, 0);
        assert!(!ll.fits, "{}", ll.explain());
        let nat = estimate(&m, &p, BackendKind::Native, &h, &cfg, 0, 0);
        assert!(nat.fits, "{}", nat.explain());
        // 8-bit KV at a limit of 16 GiB or less: 17/32 of the f16 cache, state unchanged.
        let f16_kv = ll.kv_cache_bytes;
        assert_eq!(
            nat.kv_cache_bytes,
            (f16_kv - 50 * MIB_) / 32 * 17 + 50 * MIB_
        );
        assert!(nat.notes.iter().any(|n| n.contains("q8_0")));
        // Overhead: the engine's runtime constant plus scratch, not a share of the weights.
        assert_eq!(nat.overhead_bytes, native_overhead(&m, &p));
        assert!(nat.overhead_bytes < 600 * MIB_ && ll.overhead_bytes > GIB);
        // At or above the engine's own plan for this model (5.89 GiB), within 200 MiB.
        let engine_plan = (5.89 * GIB as f64) as u64;
        assert!(nat.total_bytes >= engine_plan && nat.total_bytes < engine_plan + 200 * MIB_);
        // Above 16 GiB the engine keeps f16.
        let big = estimate(&m, &p, BackendKind::Native, &hw(64, None), &cfg, 0, 0);
        assert_eq!(big.kv_cache_bytes, f16_kv);
        // Head widths q8_0 cannot tile keep f16 too.
        let mut odd = m.clone();
        odd.shape.as_mut().unwrap().head_dim = 80;
        let odd = estimate(&odd, &p, BackendKind::Native, &h, &cfg, 0, 0);
        assert!(!odd.notes.iter().any(|n| n.contains("q8_0")));
    }

    /// llama.cpp reads Qwen4's 10.7 GiB n-gram table from the file when needed and never loads
    /// it: the plan leaves it out of the weights, the overhead and the "available right now"
    /// warning. The other engines load every tensor, so their plan is unchanged.
    #[test]
    fn table_read_on_demand_is_not_planned_as_memory() {
        let p = latency();
        let cfg = Config::default();
        let whole = model(33.75);
        let mut split = whole.clone();
        split.shape.as_mut().unwrap().on_demand_bytes = 10 * GIB + 3 * GIB / 4;
        let h = hw(64, None);
        let before = estimate(&whole, &p, BackendKind::LlamaCpp, &h, &cfg, 0, 0);
        let after = estimate(&split, &p, BackendKind::LlamaCpp, &h, &cfg, 0, 0);
        assert_eq!(before.weights_bytes, 33 * GIB + 3 * GIB / 4);
        assert_eq!(after.weights_bytes, 23 * GIB);
        assert_eq!(
            resident_weight_bytes(&split, BackendKind::LlamaCpp),
            23 * GIB
        );
        // Weights, and the share of them planned as overhead (1/12).
        let table = 10 * GIB + 3 * GIB / 4;
        assert_eq!(
            before.total_bytes - after.total_bytes,
            table + (whole.weight_bytes() / 12 - 23 * GIB / 12)
        );
        assert_eq!(after.kv_cache_bytes, before.kv_cache_bytes);
        assert!(
            after.max_ctx_per_slot_that_fits.unwrap() > before.max_ctx_per_slot_that_fits.unwrap()
        );
        assert!(after
            .notes
            .iter()
            .any(|n| n.contains("reads from storage when needed")));
        assert!(!before
            .notes
            .iter()
            .any(|n| n.contains("reads from storage when needed")));

        // 25 GiB available: enough for the 23 GiB llama.cpp loads, not for 33.75 GiB.
        let mut busy = hw(64, None);
        busy.available_memory_bytes = 25 * GIB;
        let slow = "read from storage again for every token";
        let b = estimate(&whole, &p, BackendKind::LlamaCpp, &busy, &cfg, 0, 0);
        assert!(b.warnings.iter().any(|w| w.contains(slow)));
        let a = estimate(&split, &p, BackendKind::LlamaCpp, &busy, &cfg, 0, 0);
        assert!(
            !a.warnings.iter().any(|w| w.contains(slow)),
            "{:?}",
            a.warnings
        );
        // Less than the loaded weights: the warning still stands, with the loaded size.
        busy.available_memory_bytes = 20 * GIB;
        let a = estimate(&split, &p, BackendKind::LlamaCpp, &busy, &cfg, 0, 0);
        assert!(
            a.warnings
                .iter()
                .any(|w| w.contains(slow) && w.contains("23.00 GiB")),
            "{:?}",
            a.warnings
        );

        // LLMario's own engine and MLX load the whole file.
        for backend in [BackendKind::Native, BackendKind::Mlx] {
            assert_eq!(resident_weight_bytes(&split, backend), whole.weight_bytes());
            let e = estimate(&split, &p, backend, &h, &cfg, 0, 0);
            assert_eq!(e.weights_bytes, whole.weight_bytes(), "{backend}");
            assert!(!e
                .notes
                .iter()
                .any(|n| n.contains("reads from storage when needed")));
        }
    }

    /// A plan that fits the machine but not what is free right now says which kind of trouble
    /// to expect: swapping, or reading the weights from storage for every token.
    #[test]
    fn available_memory_notes() {
        let p = latency();
        let cfg = Config::default();
        let m = model(6.5);
        let mut h = hw(64, None);
        h.available_memory_bytes = 5 * GIB;
        let plan = estimate(&m, &p, BackendKind::LlamaCpp, &h, &cfg, 0, 0);
        assert!(plan.fits);
        assert!(plan
            .notes
            .iter()
            .any(|n| n.contains("read from storage again for every token")));
        h.available_memory_bytes = 7 * GIB;
        let plan = estimate(&m, &p, BackendKind::LlamaCpp, &h, &cfg, 0, 0);
        assert!(plan.notes.iter().any(|n| n.contains("compress or swap")));
        assert_eq!(plan.warnings.len(), 1, "the warning is also in the notes");
        assert!(plan.notes.contains(&plan.warnings[0]));
        h.available_memory_bytes = 32 * GIB;
        let plan = estimate(&m, &p, BackendKind::LlamaCpp, &h, &cfg, 0, 0);
        assert!(!plan.notes.iter().any(|n| n.contains("available")));
        assert!(plan.warnings.is_empty());

        // Where the OS reports its own pressure level: under "warning" or "critical" the
        // weights are not expected to stay in memory; under "normal" the OS can still make
        // room, and only the milder warning is given.
        let slow = "read from storage again for every token";
        h.available_memory_bytes = 5 * GIB;
        for level in ["warning", "critical"] {
            h.memory_pressure = Some(level.into());
            let plan = estimate(&m, &p, BackendKind::LlamaCpp, &h, &cfg, 0, 0);
            assert!(
                plan.warnings
                    .iter()
                    .any(|w| w.contains(slow) && w.contains(&format!("memory pressure ({level})"))),
                "{level}"
            );
        }
        h.memory_pressure = Some("normal".into());
        let plan = estimate(&m, &p, BackendKind::LlamaCpp, &h, &cfg, 0, 0);
        assert_eq!(plan.warnings.len(), 1, "{:?}", plan.warnings);
        assert!(plan.warnings[0].contains("compress or swap"));
        h.available_memory_bytes = 32 * GIB;
        let plan = estimate(&m, &p, BackendKind::LlamaCpp, &h, &cfg, 0, 0);
        assert!(plan.warnings.is_empty());
    }

    /// Phase 7: with `offload = "auto"`, a model over the GPU limit but within RAM keeps some
    /// layers' experts in RAM for the CPU; off by default; larger than RAM is refused cleanly.
    #[test]
    fn gpu_cpu_split_on_a_16_gb_mac() {
        let h = mac16();
        let p = latency();
        let mut cfg = Config::default();
        let off = estimate(
            &moe_model(),
            &p,
            BackendKind::LlamaCpp,
            &h,
            &cfg,
            256 * MIB_,
            0,
        );
        assert!(
            !off.fits && off.cpu_moe_layers.is_none(),
            "off by default: refused"
        );
        cfg.backends.llamacpp.offload = Offload::Auto;
        let on = estimate(
            &moe_model(),
            &p,
            BackendKind::LlamaCpp,
            &h,
            &cfg,
            256 * MIB_,
            0,
        );
        assert!(on.fits, "{}", on.explain());
        let n = on.cpu_moe_layers.unwrap();
        let per_layer = 10_400_000_000u64 / 24;
        // Enough experts leave the GPU to bring it under the limit with the margin.
        assert!(on.total_bytes + 512 * MIB_ - n as u64 * per_layer <= 16 * GIB * 2 / 3);
        assert!(
            on.total_bytes + 512 * MIB_ - (n as u64 - 1) * per_layer > 16 * GIB * 2 / 3,
            "no more than needed: {n}"
        );
        assert!(
            on.notes.iter().any(|x| x.contains("MoE experts of")),
            "{:?}",
            on.notes
        );
        assert_eq!(on.budget_bytes, 14 * GIB, "RAM − headroom");
        // Dense: the first layers move instead.
        let dense = estimate(&model(11.0), &p, BackendKind::LlamaCpp, &h, &cfg, 0, 0);
        assert!(dense.fits && dense.cpu_moe_layers.is_none());
        assert!(dense.gpu_layers.unwrap() < 36);
        // Larger than RAM: refused, no split.
        let huge = estimate(&model(15.0), &p, BackendKind::LlamaCpp, &h, &cfg, 0, 0);
        assert!(!huge.fits && huge.cpu_moe_layers.is_none() && huge.gpu_layers.is_none());
        // MLX cannot split; unchanged.
        let mlx = estimate(&moe_model(), &p, BackendKind::Mlx, &h, &cfg, 0, 0);
        assert!(!mlx.fits);
    }

    /// `gpu_memory_limit_gb` lets a larger Mac plan like a smaller one.
    #[test]
    fn gpu_memory_limit_caps_the_working_set() {
        let h = hw(64, Some(metal(48)));
        let mut cfg = Config::default();
        cfg.runtime.gpu_memory_limit_gb = Some(10.67);
        let p = latency();
        let capped = estimate(
            &moe_model(),
            &p,
            BackendKind::LlamaCpp,
            &h,
            &cfg,
            256 * MIB_,
            0,
        );
        assert!(!capped.fits);
        cfg.backends.llamacpp.offload = Offload::Auto;
        let split = estimate(
            &moe_model(),
            &p,
            BackendKind::LlamaCpp,
            &h,
            &cfg,
            256 * MIB_,
            0,
        );
        assert!(split.fits && split.cpu_moe_layers.is_some());
    }

    fn metal(ws_gib: u64) -> GpuInfo {
        GpuInfo {
            vendor: "apple".into(),
            name: "M".into(),
            api: GpuApi::Metal,
            memory_total_bytes: Some(ws_gib * GIB),
            memory_free_bytes: None,
            driver: None,
            cores: None,
        }
    }

    #[test]
    fn kv_scales_with_context_and_slots() {
        let h = hw(64, Some(metal(48)));
        let cfg = Config::default();
        let lat = estimate(
            &model(4.7),
            &ResolvedProfile::resolve(ProfileKind::Latency, None),
            BackendKind::LlamaCpp,
            &h,
            &cfg,
            0,
            0,
        );
        assert_eq!(lat.kv_bytes_per_token, 2 * 36 * 8 * 128 * 2);
        assert_eq!(lat.kv_cache_bytes, lat.kv_bytes_per_token * 8192);
        let bal = estimate(
            &model(4.7),
            &ResolvedProfile::resolve(ProfileKind::Balanced, None),
            BackendKind::LlamaCpp,
            &h,
            &cfg,
            0,
            0,
        );
        assert_eq!(bal.kv_cache_bytes, lat.kv_cache_bytes * 4);
        assert!(lat.fits && bal.fits);
        assert!(
            lat.budget_bytes <= 48 * GIB,
            "unified budget capped by GPU working set"
        );
    }

    #[test]
    fn refuses_when_too_big_and_suggests_context() {
        let h = hw(16, Some(metal(10)));
        let cfg = Config::default();
        let p = ResolvedProfile::resolve(ProfileKind::Throughput, Some(32768));
        let plan = estimate(&model(4.7), &p, BackendKind::LlamaCpp, &h, &cfg, 0, 0);
        assert!(!plan.fits);
        let c = plan.max_ctx_per_slot_that_fits.unwrap();
        assert!(c < 32768 && c.is_multiple_of(256));
        let retry = estimate(
            &model(4.7),
            &ResolvedProfile::resolve(ProfileKind::Throughput, Some(c)),
            BackendKind::LlamaCpp,
            &h,
            &cfg,
            0,
            0,
        );
        assert!(retry.fits, "the suggested context actually fits");
        assert!(plan.refusal("m", &p).contains("--context"));

        let huge = estimate(
            &model(40.0),
            &ResolvedProfile::resolve(ProfileKind::Latency, None),
            BackendKind::LlamaCpp,
            &h,
            &cfg,
            0,
            0,
        );
        assert!(!huge.fits);
        assert!(huge.refusal("m", &p).contains("smaller model"));
    }

    #[test]
    fn limits_and_other_models_shrink_budget() {
        let h = hw(64, Some(metal(48)));
        let mut cfg = Config::default();
        let p = ResolvedProfile::resolve(ProfileKind::Latency, None);
        let base = estimate(&model(4.7), &p, BackendKind::LlamaCpp, &h, &cfg, 0, 0).budget_bytes;
        assert_eq!(
            estimate(
                &model(4.7),
                &p,
                BackendKind::LlamaCpp,
                &h,
                &cfg,
                0,
                10 * GIB
            )
            .budget_bytes,
            base - 10 * GIB
        );
        cfg.runtime.memory_limit_gb = Some(4.0);
        let capped = estimate(&model(4.7), &p, BackendKind::LlamaCpp, &h, &cfg, 0, 0);
        assert_eq!(capped.budget_bytes, 4 * GIB);
        assert!(!capped.fits);
    }

    #[test]
    fn cuda_partial_offload_when_vram_short() {
        let g = GpuInfo {
            vendor: "nvidia".into(),
            name: "RTX".into(),
            api: GpuApi::Cuda,
            memory_total_bytes: Some(4 * GIB),
            memory_free_bytes: Some(4 * GIB),
            driver: None,
            cores: None,
        };
        let h = hw(64, Some(g));
        let plan = estimate(
            &model(4.7),
            &ResolvedProfile::resolve(ProfileKind::Latency, None),
            BackendKind::LlamaCpp,
            &h,
            &Config::default(),
            0,
            0,
        );
        assert!(plan.fits, "falls back to hybrid offload within system RAM");
        let layers = plan.gpu_layers.unwrap();
        assert!(layers > 0 && layers < 36, "{layers}");
    }

    #[test]
    fn cpu_only_uses_ram() {
        let plan = estimate(
            &model(1.0),
            &ResolvedProfile::resolve(ProfileKind::Latency, None),
            BackendKind::LlamaCpp,
            &hw(8, None),
            &Config::default(),
            0,
            0,
        );
        assert!(plan.fits);
        assert_eq!(plan.gpu_layers, Some(0));
        assert_eq!(
            plan.budget_bytes,
            6 * GIB,
            "8 GiB minus 2 GiB minimum headroom"
        );
    }
}
