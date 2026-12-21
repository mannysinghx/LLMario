//! A model's weights as the backends see them: the file, its configuration, and every tensor of
//! the forward pass found by name and checked against the configuration.
//!
//! # A model is a list of layers
//!
//! Each [`Layer`] is a token mixer ([`Mixer`]) followed by a feed-forward ([`FeedForward`]).
//! What feeds each block from the residual stream, and adds its output back, is a
//! [`Connect`] of its own (an RMS norm today), and the model's last one is its [`Head`]; the
//! model has one residual style ([`Residual`]). The blocks themselves only map their input to
//! their output. The backends loop over the layers and
//! run each block by its kind. Which blocks a model has, and where its tensors are, is the
//! business of its recipe ([`crate::recipe`]); a new architecture is a new recipe over the
//! blocks that exist, and a new kind of block is a new variant here that every backend must
//! then handle or refuse by name (the compiler sees to that).
//!
//! Two sources are understood: a GGUF file or split set of files (llama.cpp's tensor names)
//! and a single safetensors file with its `config.json` (Hugging Face's names). Matrices stay
//! in the memory-mapped files and are described by [`Matrix`], which names the file of a split
//! set it is in; the small one-dimensional tensors (norm weights and biases) are decoded into
//! `f32` vectors when the model is opened.
//!
//! A matrix outside the first file of a split set is read by the CPU backend, and by Metal,
//! which shares each file with the GPU as a buffer of its own. The Vulkan backend addresses
//! weights in the first file and refuses such a model by name
//! ([`cpu_only`](ModelWeights::cpu_only); stage 7 of docs/MODEL_SUPPORT_PLAN.md).
//!
//! # What is refused, by name
//!
//! - A matrix in a format outside [`DECODED_WEIGHT_DTYPES`](crate::dequant::DECODED_WEIGHT_DTYPES).
//!   The GPU backends also refuse, when they are built, a matrix outside
//!   [`SUPPORTED_WEIGHT_DTYPES`](crate::dequant::SUPPORTED_WEIGHT_DTYPES): Metal refuses
//!   IQ4_NL, and Vulkan Q5_K and IQ4_NL.
//! - A tensor whose shape disagrees with the configuration, or that is missing.
//! - Rotary-embedding variants the forward pass does not implement: a GGUF with
//!   `rope_freqs.weight` (Llama-3.1 frequency factors), a `rope.scaling.type` other than `none`,
//!   or a `rope.dimension_count` that is not the head dimension (Qwen4 excepted: it turns part
//!   of each head, by design).
//! - A model split over several safetensors files.
//! - Qwen4: a safetensors file (its recipe reads GGUF names), or the converters' merged
//!   `ffn_gate_up_exps` (not read yet). Its multi-token-prediction layers are not run. Which
//!   contexts a backend accepts for it, and that it needs state slots, is the backend's to
//!   refuse (`cpu/qwen4.rs`).

use crate::dequant::{dequantize_row, weight_dtype_decoded};
use crate::recipe;
use engine_core::{EngineError, GgufMetadata, ModelArch, ModelConfig, Result};
use engine_weights::{Dtype, GgufFile, SafetensorsFile, TensorView};
use std::path::Path;

/// Which elements of a head a rotary embedding rotates together.
///
/// The two conventions are the same function up to a fixed permutation of the query and key
/// rows, and each weight source is written for one of them:
///
/// | source | `llama` | `qwen2` |
/// |---|---|---|
/// | GGUF | adjacent (`LLAMA_ROPE_TYPE_NORM`) | half-split (`LLAMA_ROPE_TYPE_NEOX`) |
/// | safetensors (`transformers`) | half-split | half-split |
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopePairing {
    /// Element `2i` with `2i + 1`.
    Adjacent,
    /// Element `i` with `i + head_dim / 2`.
    HalfSplit,
}

/// A two-dimensional weight tensor in the model file: `rows` rows of `cols` elements, row after
/// row. Quantised blocks never span rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Matrix {
    pub dtype: Dtype,
    pub rows: usize,
    pub cols: usize,
    /// Which file of a split GGUF set holds it, from 0; 0 for a model in one file.
    pub part: u32,
    /// Absolute offset of the first byte in that file.
    pub offset: usize,
    /// Bytes one row occupies.
    pub row_bytes: usize,
}

impl Matrix {
    pub fn len_bytes(&self) -> usize {
        self.rows * self.row_bytes
    }

    /// Where row `row` is in its file: (first byte, length). The one place a row's range is
    /// worked out, so reading a row ([`ModelWeights::row_bytes`]) and hinting it
    /// ([`ModelWeights::will_need_row`]) cannot disagree.
    ///
    /// # Panics
    /// If `row` is out of range.
    pub fn row_span(&self, row: usize) -> (usize, usize) {
        assert!(
            row < self.rows,
            "row {row} of a matrix with {} rows",
            self.rows
        );
        (self.offset + row * self.row_bytes, self.row_bytes)
    }
}

/// How a layer's blocks add to the hidden state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Residual {
    /// One stream: each block reads it through a [`Connect::Norm`], and its output is added
    /// back to it.
    Single,
    /// Qwen4's hyper-connections: `streams` copies of the stream, each starting as the token's
    /// embedding; each block reads them through a [`Connect::Hyper`] and its output goes back
    /// to each with a weight of its own.
    Hyper { streams: usize },
}

/// What a block reads from the residual stream (and how its output goes back).
#[derive(Debug, Clone)]
pub enum Connect {
    /// RMS norm with these weights; the block's output is added to the stream.
    Norm(Vec<f32>),
    /// A hyper-connection mix of the streams (with an inject: the weights of the way back).
    Hyper(HyperMix),
}

/// What the output projection reads from the residual stream at the end.
#[derive(Debug, Clone)]
pub enum Head {
    /// RMS norm with these weights.
    Norm(Vec<f32>),
    /// A hyper-connection mix of the streams, with no inject; no norm follows it.
    Hyper(HyperMix),
}

/// One hyper-connection mix (llama.cpp's `build_hc_mix`; the arithmetic is described in
/// `cpu/hyper.rs`): every stream RMS-normalised with its own weights (`norm`, `streams *
/// hidden`), a low-rank `down` projection of all the streams (`rank` rows, followed by the
/// `streams` inject rows where [`Inject::InDown`]), `silu`, and an `up` projection to a gate of
/// every stream's every element (`streams * hidden` rows of `rank`).
#[derive(Debug, Clone)]
pub struct HyperMix {
    pub norm: Vec<f32>,
    pub down: Matrix,
    pub up: Matrix,
    pub rank: usize,
    pub inject: Inject,
}

/// Where a hyper-connection mix's inject (the block output's weight in each stream) comes from.
#[derive(Debug, Clone)]
pub enum Inject {
    /// The model's head: no block output goes back.
    None,
    /// The last `streams` rows of the mix's `down` matrix (one product for both).
    InDown,
    /// A matrix of its own, `streams` rows.
    Separate(Matrix),
}

/// One layer: a token mixer, then a feed-forward, each fed by its own [`Connect`]; before them,
/// in one Qwen4 layer, the n-gram embeddings.
#[derive(Debug, Clone)]
pub struct Layer {
    pub ple: Option<PleBlock>,
    pub mixer_in: Connect,
    pub mixer: Mixer,
    pub ffn_in: Connect,
    pub ffn: FeedForward,
}

/// What mixes information between tokens.
#[derive(Debug, Clone)]
pub enum Mixer {
    /// Softmax attention over the paged KV cache, with rotary positions.
    Attention(AttentionBlock),
    /// Qwen4's linear attention, with a recurrent state per sequence.
    DeltaNet(DeltaNetBlock),
    Kimi(Box<Kimi>),
}

#[derive(Debug, Clone)]
pub struct Kimi {
    pub attention: KimiAttention,
    pub out: Matrix,
    pub bias: Vec<f32>,
}

#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum KimiAttention {
    Kda {
        index: usize,
        qkv: [Matrix; 3],
        conv: [Vec<f32>; 3],
        f: [Matrix; 2],
        g: [Matrix; 2],
        beta: Matrix,
        a: Vec<f32>,
        dt: Vec<f32>,
        norm: Vec<f32>,
    },
    Mla {
        index: usize,
        q: Matrix,
        kv: Matrix,
        norm: Vec<f32>,
        key: Vec<Matrix>,
        value: Vec<Matrix>,
    },
}

/// Two products of the same input: one matrix whose rows are the first's then the second's, or
/// two matrices (GGUF converters write either).
#[derive(Debug, Clone)]
pub enum Pair {
    Joined(Matrix),
    Split(Matrix, Matrix),
}

impl Pair {
    pub fn matrices(&self) -> impl Iterator<Item = &Matrix> {
        match self {
            Pair::Joined(m) => [Some(m), None],
            Pair::Split(a, b) => [Some(a), Some(b)],
        }
        .into_iter()
        .flatten()
    }
}

/// Qwen4's gated delta net (llama.cpp's `build_layer_attn_linear`; the arithmetic is described
/// in `cpu/delta_net.rs`).
#[derive(Debug, Clone)]
pub struct DeltaNetBlock {
    /// The convolution's input (queries, keys and values: `conv_channels` rows), then the
    /// output gate `z` (`value_dim` rows).
    pub qkvz: Pair,
    /// `beta` then `alpha`, one row per value head each.
    pub beta_alpha: Pair,
    /// `ssm_conv1d`: `conv_kernel` taps per channel.
    pub conv: Vec<f32>,
    pub dt_bias: Vec<f32>,
    /// `ssm_a` (`-exp(A_log)`), one per value head.
    pub a: Vec<f32>,
    /// `ssm_norm`, one head wide.
    pub norm: Vec<f32>,
    /// `ssm_out`: `value_dim` back to the hidden size.
    pub out: Matrix,
    /// Which of the model's delta-net states (in layer order) is this layer's.
    pub state: u32,
}

/// Qwen4's n-gram embeddings (PLE; llama.cpp's `build_ple`; the arithmetic is described in
/// `cpu/ple.rs`). The hashing settings are the configuration's (`ModelConfig::qwen4`).
#[derive(Debug, Clone)]
pub struct PleBlock {
    /// `per_layer_token_embd`: rows of one head (`head_dim`) each.
    pub table: Matrix,
    /// What every gathered row is multiplied by (`per_layer_token_embd.scale`, or 1).
    pub table_scale: f32,
    /// `streams * hidden` rows of the embedding width (the hidden size).
    pub key: Matrix,
    pub value: Matrix,
    pub norm_key: Vec<f32>,
    pub norm_query: Vec<f32>,
    pub norm_conv: Vec<f32>,
    /// `ple_conv1d`: `conv_kernel` taps per channel (`streams * hidden` channels).
    pub conv: Vec<f32>,
}

/// What transforms each token on its own.
#[derive(Debug, Clone)]
pub enum FeedForward {
    /// `down(silu(gate(x)) * up(x))`.
    SwiGlu(SwiGluBlock),
    /// A router's choice of SwiGLU experts, weighted.
    Moe(MoeBlock),
}

/// Grouped-query attention: projections to queries, keys and values (each with an optional
/// bias), optional RMS norms of each query and key head, rotary embedding, attention over the
/// cache, and an output projection.
///
/// The query heads together are `num_attention_heads * head_dim` wide, which need not be the
/// hidden size: `q` maps the hidden size to that width and `o` maps it back.
#[derive(Debug, Clone)]
pub struct AttentionBlock {
    pub q: Matrix,
    pub k: Matrix,
    pub v: Matrix,
    pub o: Matrix,
    pub q_bias: Option<Vec<f32>>,
    pub k_bias: Option<Vec<f32>>,
    pub v_bias: Option<Vec<f32>>,
    pub o_bias: Option<Vec<f32>>,
    /// RMS-norm weights (one head wide) applied to every query head, after the bias and
    /// before rotation.
    pub q_norm: Option<Vec<f32>>,
    /// The same for every key head.
    pub k_norm: Option<Vec<f32>>,
    /// Which layer of the KV cache holds this block's keys and values.
    pub kv_layer: u32,
    /// Each query head is followed by an output gate of its own width (Qwen4): `q` has twice
    /// the rows, and the attention output of the head is multiplied by `sigmoid(gate)` before
    /// `o`.
    pub output_gate: bool,
    /// Leading elements of each head the rotary embedding turns; the rest pass unchanged.
    pub rope_dims: usize,
    /// What the scores are multiplied by: `1 / sqrt(head_dim)`, unless the model says.
    pub scale: f32,
    /// The sparse-attention indexer that chooses the cells each token attends to (Qwen4's
    /// QSA); `None` for dense attention over every earlier cell.
    pub indexer: Option<IndexerBlock>,
}

/// Qwen4's sparse-attention indexer (llama.cpp b13132's `build_qsa_sel`; the arithmetic is
/// described in `cpu/sparse.rs`).
#[derive(Debug, Clone)]
pub struct IndexerBlock {
    /// `index_q_proj`: `heads * head_dim` rows of the hidden size.
    pub q: Matrix,
    /// `index_k_proj`: `head_dim` rows of the hidden size.
    pub k: Matrix,
    /// RMS-norm weights (one head wide) for every query head, and for every pooled key.
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub heads: usize,
    pub head_dim: usize,
    /// Most cells chosen by score: `top_k / pool` pools.
    pub top_k: usize,
    /// Tokens per pooled key.
    pub pool: usize,
    /// Which indexed layer of the KV block holds this block's indexer keys.
    pub index_layer: u32,
}

/// A mixture of SwiGLU experts.
///
/// For each token: the router's logits go through a softmax over all experts; the
/// `experts_per_token` largest probabilities choose the experts and are their weights,
/// divided by their sum where `normalize_weights` (the sum held at least 2^-14, as llama.cpp
/// does) and then multiplied by `weights_scale`. The output is the weighted sum of the chosen
/// experts' outputs.
#[derive(Debug, Clone)]
pub struct MoeBlock {
    /// `num_experts` rows of the hidden size.
    pub router: Matrix,
    pub experts: Vec<SwiGluBlock>,
    pub experts_per_token: usize,
    pub normalize_weights: bool,
    pub weights_scale: f32,
    /// An expert every token uses, added to the chosen ones' sum (Qwen4).
    pub shared: Option<SharedExpert>,
}

/// A shared expert: its output is multiplied by `sigmoid(gate . x)`, one gate per token.
#[derive(Debug, Clone)]
pub struct SharedExpert {
    pub ffn: SwiGluBlock,
    /// One weight per element of the hidden size.
    pub gate: Vec<f32>,
}

/// A SwiGLU feed-forward.
#[derive(Debug, Clone)]
pub struct SwiGluBlock {
    pub gate: Matrix,
    pub up: Matrix,
    pub down: Matrix,
}

impl Layer {
    /// The layer's matrices, in the order of the forward pass.
    pub fn matrices(&self) -> impl Iterator<Item = &Matrix> {
        let ple: Box<dyn Iterator<Item = &Matrix> + '_> = match &self.ple {
            Some(p) => Box::new([&p.table, &p.key, &p.value].into_iter()),
            None => Box::new(std::iter::empty()),
        };
        let mixer: Box<dyn Iterator<Item = &Matrix> + '_> = match &self.mixer {
            Mixer::Attention(a) => Box::new(
                [&a.q, &a.k, &a.v, &a.o]
                    .into_iter()
                    .chain(a.indexer.iter().flat_map(|x| [&x.q, &x.k])),
            ),
            Mixer::Kimi(k) => match &k.attention {
                KimiAttention::Kda {
                    qkv, f, g, beta, ..
                } => Box::new(qkv.iter().chain(f).chain(g).chain([beta, &k.out])),
                KimiAttention::Mla {
                    q, kv, key, value, ..
                } => Box::new([q, kv].into_iter().chain(key).chain(value).chain([&k.out])),
            },
            Mixer::DeltaNet(d) => Box::new(
                d.qkvz
                    .matrices()
                    .chain(d.beta_alpha.matrices())
                    .chain(std::iter::once(&d.out)),
            ),
        };
        let ffn: Box<dyn Iterator<Item = &Matrix> + '_> = match &self.ffn {
            FeedForward::SwiGlu(f) => Box::new(f.matrices()),
            FeedForward::Moe(m) => Box::new(
                std::iter::once(&m.router)
                    .chain(m.experts.iter().flat_map(SwiGluBlock::matrices))
                    .chain(m.shared.iter().flat_map(|s| s.ffn.matrices())),
            ),
        };
        ple.chain(self.mixer_in.matrices())
            .chain(mixer)
            .chain(self.ffn_in.matrices())
            .chain(ffn)
    }
}

impl Connect {
    /// The mix's matrices; none for a norm.
    pub fn matrices(&self) -> impl Iterator<Item = &Matrix> {
        match self {
            Connect::Norm(_) => None,
            Connect::Hyper(h) => Some(h.matrices()),
        }
        .into_iter()
        .flatten()
    }
}

impl HyperMix {
    pub fn matrices(&self) -> impl Iterator<Item = &Matrix> {
        let inject = match &self.inject {
            Inject::Separate(m) => Some(m),
            Inject::None | Inject::InDown => None,
        };
        [&self.down, &self.up].into_iter().chain(inject)
    }
}

impl SwiGluBlock {
    /// Gate, up and down.
    pub fn matrices(&self) -> impl Iterator<Item = &Matrix> {
        [&self.gate, &self.up, &self.down].into_iter()
    }
}

pub(crate) enum Source {
    Gguf(GgufFile),
    Safetensors(SafetensorsFile),
}

impl Source {
    pub(crate) fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        match self {
            Source::Gguf(f) => f.tensor(name),
            Source::Safetensors(f) => f.tensor(name),
        }
    }

    /// The mapped file `part` of the model: of a split GGUF set, or 0 for one file.
    ///
    /// # Panics
    /// If there is no such file. Every [`Matrix`] names one of the model's own.
    fn part_count(&self) -> usize {
        match self {
            Source::Gguf(f) => f.part_count(),
            Source::Safetensors(_) => 1,
        }
    }

    fn part_bytes(&self, part: u32) -> &[u8] {
        let bytes = match self {
            Source::Gguf(f) => f.part_bytes(part as usize),
            Source::Safetensors(f) => (part == 0).then(|| f.as_bytes()),
        };
        bytes.unwrap_or_else(|| panic!("the model has no file {part}"))
    }

    /// Asks the OS to start reading bytes `offset..offset + len` of file `part` (a hint).
    /// Unlike [`part_bytes`](Self::part_bytes) a missing file is an error, not a panic: a
    /// hint must never take the process down.
    fn will_need(&self, part: u32, offset: usize, len: usize) -> std::io::Result<()> {
        match self {
            Source::Gguf(f) => f.will_need(part as usize, offset, len),
            Source::Safetensors(f) if part == 0 => f.will_need(offset, len),
            Source::Safetensors(_) => Err(std::io::ErrorKind::InvalidInput.into()),
        }
    }

    pub(crate) fn format(&self) -> &'static str {
        match self {
            Source::Gguf(_) => "GGUF",
            Source::Safetensors(_) => "safetensors",
        }
    }
}

/// An opened model: configuration, weight file and the resolved tensors.
pub struct ModelWeights {
    config: ModelConfig,
    source: Source,
    rope: RopePairing,
    residual: Residual,
    embed: Matrix,
    layers: Vec<Layer>,
    head: Head,
    output: Matrix,
}

impl std::fmt::Debug for ModelWeights {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ModelWeights")
            .field("format", &self.source.format())
            .field("config", &self.config)
            .field("rope", &self.rope)
            .finish_non_exhaustive()
    }
}

impl ModelWeights {
    /// Opens a model by path: a `.gguf` file, or a `.safetensors` file with `config.json` in the
    /// same directory.
    pub fn open(path: &Path) -> Result<ModelWeights> {
        match path.extension().and_then(|e| e.to_str()) {
            Some("gguf") => Self::from_gguf(GgufFile::open(path)?),
            Some("safetensors") => {
                let config = ModelConfig::from_hf_file(&path.with_file_name("config.json"))?;
                Self::from_safetensors(SafetensorsFile::open(path)?, config)
            }
            _ => Err(EngineError::Unsupported(format!(
                "{}: a model is a .gguf file or a .safetensors file",
                path.display()
            ))),
        }
    }

    pub fn from_gguf(file: GgufFile) -> Result<ModelWeights> {
        let config = ModelConfig::from_gguf(&file)?;
        let arch = config.arch.id();
        if file.has_tensor("rope_freqs.weight") {
            return Err(EngineError::Unsupported(
                "the model has `rope_freqs.weight` (rotary frequency factors, as Llama-3.1 \
                 uses); only plain rotary embeddings are implemented"
                    .to_owned(),
            ));
        }
        let scaling_key = format!("{arch}.rope.scaling.type");
        if let Some(kind) = file.meta_str(&scaling_key) {
            if kind != "none" {
                return Err(EngineError::Unsupported(format!(
                    "`{scaling_key}` = `{kind}`; only unscaled rotary embeddings are implemented"
                )));
            }
        }
        // Qwen4 turns part of each head (`Qwen4Attention::rope_dims`), which its recipe passes
        // on to the attention blocks.
        let dim_key = format!("{arch}.rope.dimension_count");
        if let Some(dim) = file
            .meta_u64(&dim_key)
            .filter(|_| config.qwen4.is_none() && config.arch != ModelArch::KimiLinear)
        {
            if dim != u64::from(config.head_dim()) {
                return Err(EngineError::Unsupported(format!(
                    "`{dim_key}` = {dim}, but the head dimension is {}; partial rotary \
                     embeddings are not implemented",
                    config.head_dim()
                )));
            }
        }
        let rope = match config.arch {
            ModelArch::Llama3 => RopePairing::Adjacent,
            // Qwen4's IMRoPE turns pairs half a turned width apart, as NEOX does.
            ModelArch::Qwen25
            | ModelArch::Qwen3
            | ModelArch::Qwen3Moe
            | ModelArch::KimiLinear
            | ModelArch::Qwen4Exp => RopePairing::HalfSplit,
        };
        Self::resolve(Source::Gguf(file), config, rope)
    }

    pub fn from_safetensors(file: SafetensorsFile, config: ModelConfig) -> Result<ModelWeights> {
        config.validate()?;
        Self::resolve(Source::Safetensors(file), config, RopePairing::HalfSplit)
    }

    fn resolve(source: Source, config: ModelConfig, rope: RopePairing) -> Result<ModelWeights> {
        let gguf = matches!(source, Source::Gguf(_));
        let hidden = config.hidden_size as usize;
        let vocab = config.vocab_size as usize;

        let embed_name = if gguf {
            "token_embd.weight"
        } else {
            "model.embed_tokens.weight"
        };
        let embed = matrix(&source, embed_name, vocab, hidden)?;
        let (norm_name, output_name) = if gguf {
            ("output_norm.weight", "output.weight")
        } else {
            ("model.norm.weight", "lm_head.weight")
        };
        let (layers, residual, head) = match config.arch {
            ModelArch::Llama3 | ModelArch::Qwen25 | ModelArch::Qwen3 | ModelArch::Qwen3Moe => {
                let (layers, residual) = recipe::transformer(&source, &config)?;
                let head = Head::Norm(vector(&source, norm_name, hidden)?);
                (layers, residual, head)
            }
            ModelArch::KimiLinear => recipe::kimi(&source, &config)?,
            ModelArch::Qwen4Exp => recipe::qwen4(&source, &config)?,
        };
        // The KV cache has one layer for each attention layer (`KvLayout`).
        for (i, layer) in layers.iter().enumerate() {
            match &layer.mixer {
                Mixer::Attention(a) if a.kv_layer >= config.kv_layers() => {
                    return Err(EngineError::Config(format!(
                        "layer {i} keeps its keys and values in cache layer {}, past the {} the \
                         cache has",
                        a.kv_layer,
                        config.kv_layers()
                    )));
                }
                Mixer::Attention(_) | Mixer::Kimi(_) | Mixer::DeltaNet(_) => {}
            }
        }
        // A tied output projection is the embedding matrix. GGUF says so by leaving the tensor
        // out; `config.json` says so with a flag, and the file may or may not repeat the tensor.
        let output = if source.tensor(output_name).is_some() {
            matrix(&source, output_name, vocab, hidden)?
        } else if config.tie_word_embeddings {
            embed
        } else {
            return Err(missing(&source, output_name));
        };
        Ok(ModelWeights {
            config,
            source,
            rope,
            residual,
            embed,
            layers,
            head,
            output,
        })
    }

    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    pub fn rope_pairing(&self) -> RopePairing {
        self.rope
    }

    /// "GGUF" or "safetensors".
    pub fn format(&self) -> &'static str {
        self.source.format()
    }

    pub fn embed(&self) -> &Matrix {
        &self.embed
    }

    /// The layers, in order.
    pub fn layers(&self) -> &[Layer] {
        &self.layers
    }

    pub fn residual(&self) -> Residual {
        self.residual
    }

    /// What the output projection reads.
    pub fn head(&self) -> &Head {
        &self.head
    }

    pub fn output(&self) -> &Matrix {
        &self.output
    }

    /// The whole memory-mapped first file (the only one, unless the model is a split GGUF
    /// set). [`Matrix::offset`] indexes it for a matrix whose [`part`](Matrix::part) is 0.
    pub fn file_bytes(&self) -> &[u8] {
        self.source.part_bytes(0)
    }

    /// The files of the model: 1, or a split GGUF set's.
    pub fn part_count(&self) -> usize {
        self.source.part_count()
    }

    /// The whole memory-mapped file `part` of the model. [`Matrix::offset`] indexes it for a
    /// matrix whose [`part`](Matrix::part) is `part`.
    ///
    /// # Panics
    /// If the model has no such file.
    pub fn part_file_bytes(&self, part: u32) -> &[u8] {
        self.source.part_bytes(part)
    }

    /// The bytes of a matrix, from whichever file holds it.
    pub fn matrix_bytes(&self, m: &Matrix) -> &[u8] {
        &self.source.part_bytes(m.part)[m.offset..m.offset + m.len_bytes()]
    }

    /// The bytes of one row of a matrix.
    ///
    /// # Panics
    /// If `row` is out of range.
    pub fn row_bytes(&self, m: &Matrix, row: usize) -> &[u8] {
        let (start, len) = m.row_span(row);
        &self.source.part_bytes(m.part)[start..start + len]
    }

    /// Asks the OS to start reading row `row` of `m` now (`MADV_WILLNEED`), so that rows read
    /// soon after fault in together rather than one after another. A hint: what
    /// [`row_bytes`](Self::row_bytes) reads is the same either way. Allocates nothing.
    ///
    /// # Panics
    /// If `row` is out of range.
    pub fn will_need_row(&self, m: &Matrix, row: usize) -> std::io::Result<()> {
        let (start, len) = m.row_span(row);
        self.source.will_need(m.part, start, len)
    }

    /// What about this model only the CPU backend runs so far, if anything: what the Vulkan
    /// backend refuses a model for (docs/MODEL_SUPPORT_PLAN.md, stage 7).
    pub fn cpu_only(&self) -> Option<&'static str> {
        self.gpu_refusal(false)
    }

    /// What about this model the Metal backend does not run yet, if anything: [`cpu_only`]'s
    /// list less the blocks whose Metal kernels stage 7 has added.
    ///
    /// [`cpu_only`]: ModelWeights::cpu_only
    pub fn metal_refusal(&self) -> Option<&'static str> {
        self.gpu_refusal(true)
    }

    fn gpu_refusal(&self, metal: bool) -> Option<&'static str> {
        // Vulkan uploads weights from the first file only; Metal wraps every file.
        if !metal && self.matrices().any(|m| m.part > 0) {
            return Some("matrices in a later file of a split GGUF set");
        }
        if !metal && let Residual::Hyper { .. } = self.residual {
            return Some("hyper-connections");
        }
        if !metal && self.config.q_dim() != self.config.hidden_size {
            return Some("query heads whose total width is not the hidden size");
        }
        for layer in &self.layers {
            if !metal && layer.ple.is_some() {
                return Some("n-gram embeddings (PLE)");
            }
            match &layer.mixer {
                Mixer::Kimi(_) => return Some("Kimi Linear attention"),
                Mixer::DeltaNet(_) if !metal => return Some("gated delta-net layers"),
                Mixer::DeltaNet(_) => {}
                Mixer::Attention(a) if !metal && a.output_gate => {
                    return Some("gated attention");
                }
                Mixer::Attention(a) if !metal && a.rope_dims != self.config.head_dim() as usize => {
                    return Some("partial rotary embeddings");
                }
                Mixer::Attention(a) if !metal && (a.q_norm.is_some() || a.k_norm.is_some()) => {
                    return Some("query and key head norms");
                }
                // On Metal, past the indexer's budget only: `MetalBackend::new` knows the context.
                Mixer::Attention(a) if !metal && a.indexer.is_some() => {
                    return Some("sparse attention");
                }
                Mixer::Attention(_) => {}
            }
            match &layer.ffn {
                FeedForward::Moe(_) if !metal => return Some("mixture-of-experts feed-forwards"),
                FeedForward::Moe(_) => {}
                FeedForward::SwiGlu(_) => {}
            }
        }
        None
    }

    /// Every matrix of the model, each once (a tied output projection is not repeated).
    pub fn matrices(&self) -> impl Iterator<Item = &Matrix> {
        let tied = self.output == self.embed;
        let head = match &self.head {
            Head::Norm(_) => None,
            Head::Hyper(h) => Some(h.matrices()),
        };
        std::iter::once(&self.embed)
            .chain(self.layers.iter().flat_map(Layer::matrices))
            .chain(head.into_iter().flatten())
            .chain((!tied).then_some(&self.output))
    }
}

pub(crate) fn missing(source: &Source, name: &str) -> EngineError {
    EngineError::format(
        source.format(),
        format!("tensor `{name}` is missing from the model"),
    )
}

fn wrong_shape(source: &Source, t: &TensorView<'_>, expected: &[usize]) -> EngineError {
    EngineError::format(
        source.format(),
        format!(
            "tensor `{}` has shape {:?}, the configuration needs {expected:?}",
            t.name, t.shape
        ),
    )
}

/// Refuses a matrix in a format [`dequantize_row`] does not decode.
fn check_decoded(name: &str, dtype: Dtype) -> Result<()> {
    if weight_dtype_decoded(dtype) {
        return Ok(());
    }
    Err(EngineError::Unsupported(format!(
        "tensor `{name}` is {dtype}; the engine runs f32, f16, bf16, q4_0, q5_0, q8_0, q4_K, \
         q5_K, q6_K and iq4_nl weights (q5_K and iq4_nl on the CPU backend only)"
    )))
}

pub(crate) fn matrix(source: &Source, name: &str, rows: usize, cols: usize) -> Result<Matrix> {
    let t = source.tensor(name).ok_or_else(|| missing(source, name))?;
    if t.shape != [rows as u64, cols as u64] {
        return Err(wrong_shape(source, &t, &[rows, cols]));
    }
    check_decoded(name, t.dtype)?;
    let layout = t.dtype.layout();
    // The readers have already checked that the row length is a whole number of blocks.
    let row_bytes = cols / layout.block_elems as usize * layout.block_bytes as usize;
    debug_assert_eq!(row_bytes * rows, t.data.len());
    Ok(Matrix {
        dtype: t.dtype,
        rows,
        cols,
        part: t.part,
        offset: t.file_offset as usize,
        row_bytes,
    })
}

/// A three-dimensional tensor of `count` matrices of `rows x cols`, one after another (as
/// GGUF stores the experts of a layer), as `count` matrices.
pub(crate) fn matrices(
    source: &Source,
    name: &str,
    count: usize,
    rows: usize,
    cols: usize,
) -> Result<Vec<Matrix>> {
    let t = source.tensor(name).ok_or_else(|| missing(source, name))?;
    if t.shape != [count as u64, rows as u64, cols as u64] {
        return Err(wrong_shape(source, &t, &[count, rows, cols]));
    }
    check_decoded(name, t.dtype)?;
    let layout = t.dtype.layout();
    let row_bytes = cols / layout.block_elems as usize * layout.block_bytes as usize;
    debug_assert_eq!(row_bytes * rows * count, t.data.len());
    Ok((0..count)
        .map(|e| Matrix {
            dtype: t.dtype,
            rows,
            cols,
            part: t.part,
            offset: t.file_offset as usize + e * rows * row_bytes,
            row_bytes,
        })
        .collect())
}

/// A one-dimensional tensor, decoded to `f32`.
pub(crate) fn vector(source: &Source, name: &str, len: usize) -> Result<Vec<f32>> {
    values(source, name, &[&[len]])
}

/// A small tensor of any of the `shapes` (llama.cpp reshapes some tensors on load, so a
/// converter may write either form), decoded to `f32` in file order.
pub(crate) fn values(source: &Source, name: &str, shapes: &[&[usize]]) -> Result<Vec<f32>> {
    let t = source.tensor(name).ok_or_else(|| missing(source, name))?;
    let fits = |shape: &&[usize]| {
        shape.len() == t.shape.len()
            && shape
                .iter()
                .zip(t.shape.iter())
                .all(|(a, b)| *a as u64 == *b)
    };
    let Some(shape) = shapes.iter().copied().find(fits) else {
        return Err(wrong_shape(source, &t, shapes[0]));
    };
    let len: usize = shape.iter().product();
    if !matches!(t.dtype, Dtype::F32 | Dtype::F16 | Dtype::BF16) {
        return Err(EngineError::Unsupported(format!(
            "tensor `{name}` is {}; norm weights and biases must be f32, f16 or bf16",
            t.dtype
        )));
    }
    let mut out = vec![0.0f32; len];
    dequantize_row(t.dtype, t.data, &mut out)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Row spans tile the matrix: each starts where the last ended, from its offset to its
    /// end.
    #[test]
    fn row_spans_tile_the_matrix() {
        let m = Matrix {
            dtype: Dtype::Q8_0,
            rows: 37,
            cols: 64,
            part: 1,
            offset: 4096 + 34,
            row_bytes: 68,
        };
        let mut end = m.offset;
        for row in 0..m.rows {
            let (start, len) = m.row_span(row);
            assert_eq!((start, len), (end, m.row_bytes), "row {row}");
            end = start + len;
        }
        assert_eq!(end, m.offset + m.len_bytes());
    }

    #[test]
    #[should_panic(expected = "row 37 of a matrix with 37 rows")]
    fn a_row_past_the_matrix_has_no_span() {
        let m = Matrix {
            dtype: Dtype::F32,
            rows: 37,
            cols: 4,
            part: 0,
            offset: 0,
            row_bytes: 16,
        };
        m.row_span(37);
    }
}
