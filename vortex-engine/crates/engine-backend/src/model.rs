//! A model's weights as the backends see them: the file, its configuration, and every tensor of
//! the forward pass found by name and checked against the configuration.
//!
//! # A model is a list of layers
//!
//! Each [`Layer`] is a token mixer ([`Mixer`]) followed by a feed-forward ([`FeedForward`]),
//! and the model has one residual style ([`Residual`]). The backends loop over the layers and
//! run each block by its kind. Which blocks a model has, and where its tensors are, is the
//! business of its recipe ([`crate::recipe`]); a new architecture is a new recipe over the
//! blocks that exist, and a new kind of block is a new variant here that every backend must
//! then handle or refuse by name (the compiler sees to that).
//!
//! Two sources are understood: a GGUF file (llama.cpp's tensor names) and a single safetensors
//! file with its `config.json` (Hugging Face's names). Matrices stay in the memory-mapped file
//! and are described by [`Matrix`]; the small one-dimensional tensors (norm weights and biases)
//! are decoded into `f32` vectors when the model is opened.
//!
//! # What is refused, by name
//!
//! - A matrix in a format outside [`SUPPORTED_WEIGHT_DTYPES`](crate::dequant::SUPPORTED_WEIGHT_DTYPES).
//! - A tensor whose shape disagrees with the configuration, or that is missing.
//! - Rotary-embedding variants the forward pass does not implement: a GGUF with
//!   `rope_freqs.weight` (Llama-3.1 frequency factors), a `rope.scaling.type` other than `none`,
//!   or a `rope.dimension_count` that is not the head dimension.
//! - A model split over several safetensors files, or a split GGUF set.

use crate::dequant::{dequantize_row, weight_dtype_supported};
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
    /// Absolute offset of the first byte in the file.
    pub offset: usize,
    /// Bytes one row occupies.
    pub row_bytes: usize,
}

impl Matrix {
    pub fn len_bytes(&self) -> usize {
        self.rows * self.row_bytes
    }
}

/// How a layer's blocks add to the hidden state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Residual {
    /// One stream: each block normalises it, and its output is added back to it.
    Single,
}

/// One layer: a token mixer, then a feed-forward.
#[derive(Debug, Clone)]
pub struct Layer {
    pub mixer: Mixer,
    pub ffn: FeedForward,
}

/// What mixes information between tokens.
#[derive(Debug, Clone)]
pub enum Mixer {
    /// Softmax attention over the paged KV cache, with rotary positions.
    Attention(AttentionBlock),
}

/// What transforms each token on its own.
#[derive(Debug, Clone)]
pub enum FeedForward {
    /// `down(silu(gate(x)) * up(x))`.
    SwiGlu(SwiGluBlock),
}

/// Grouped-query attention: RMS norm, projections to queries, keys and values (each with an
/// optional bias), rotary embedding, attention over the cache, and an output projection.
#[derive(Debug, Clone)]
pub struct AttentionBlock {
    pub norm: Vec<f32>,
    pub q: Matrix,
    pub k: Matrix,
    pub v: Matrix,
    pub o: Matrix,
    pub q_bias: Option<Vec<f32>>,
    pub k_bias: Option<Vec<f32>>,
    pub v_bias: Option<Vec<f32>>,
    pub o_bias: Option<Vec<f32>>,
    /// Which layer of the KV cache holds this block's keys and values.
    pub kv_layer: u32,
}

/// RMS norm, then a SwiGLU feed-forward.
#[derive(Debug, Clone)]
pub struct SwiGluBlock {
    pub norm: Vec<f32>,
    pub gate: Matrix,
    pub up: Matrix,
    pub down: Matrix,
}

impl Layer {
    /// The layer's matrices, in the order of the forward pass.
    pub fn matrices(&self) -> impl Iterator<Item = &Matrix> {
        let mixer = match &self.mixer {
            Mixer::Attention(a) => [&a.q, &a.k, &a.v, &a.o],
        };
        let ffn = match &self.ffn {
            FeedForward::SwiGlu(f) => [&f.gate, &f.up, &f.down],
        };
        mixer.into_iter().chain(ffn)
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

    fn bytes(&self) -> &[u8] {
        match self {
            Source::Gguf(f) => f.as_bytes(),
            Source::Safetensors(f) => f.as_bytes(),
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
    final_norm: Vec<f32>,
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
        // Every backend addresses a matrix as an offset into one mapped file
        // (`Matrix::offset`, `file_bytes`), so a model whose tensors are spread over several
        // files is refused here rather than read from the wrong file.
        if file.part_count() > 1 {
            return Err(EngineError::Unsupported(format!(
                "{} is a split GGUF set of {} files; the reader opens it, but the backends \
                 address weights in one file and do not run split sets yet",
                file.path().display(),
                file.part_count()
            )));
        }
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
        let dim_key = format!("{arch}.rope.dimension_count");
        if let Some(dim) = file.meta_u64(&dim_key) {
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
            ModelArch::Qwen25 => RopePairing::HalfSplit,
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
        let (layers, residual) = match config.arch {
            ModelArch::Llama3 | ModelArch::Qwen25 => recipe::dense(&source, &config)?,
        };
        // The KV cache has one layer for each layer of the configuration (`KvLayout`).
        for (i, layer) in layers.iter().enumerate() {
            match &layer.mixer {
                Mixer::Attention(a) if a.kv_layer >= config.num_layers => {
                    return Err(EngineError::Config(format!(
                        "layer {i} keeps its keys and values in cache layer {}, past the {} the \
                         cache has",
                        a.kv_layer, config.num_layers
                    )));
                }
                Mixer::Attention(_) => {}
            }
        }
        let (norm_name, output_name) = if gguf {
            ("output_norm.weight", "output.weight")
        } else {
            ("model.norm.weight", "lm_head.weight")
        };
        let final_norm = vector(&source, norm_name, hidden)?;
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
            final_norm,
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

    pub fn final_norm(&self) -> &[f32] {
        &self.final_norm
    }

    pub fn output(&self) -> &Matrix {
        &self.output
    }

    /// The whole memory-mapped file. [`Matrix::offset`] indexes it.
    pub fn file_bytes(&self) -> &[u8] {
        self.source.bytes()
    }

    /// The bytes of a matrix.
    pub fn matrix_bytes(&self, m: &Matrix) -> &[u8] {
        &self.source.bytes()[m.offset..m.offset + m.len_bytes()]
    }

    /// The bytes of one row of a matrix.
    ///
    /// # Panics
    /// If `row` is out of range.
    pub fn row_bytes(&self, m: &Matrix, row: usize) -> &[u8] {
        assert!(row < m.rows, "row {row} of a matrix with {} rows", m.rows);
        let start = m.offset + row * m.row_bytes;
        &self.source.bytes()[start..start + m.row_bytes]
    }

    /// Every matrix of the model, each once (a tied output projection is not repeated).
    pub fn matrices(&self) -> impl Iterator<Item = &Matrix> {
        let tied = self.output == self.embed;
        std::iter::once(&self.embed)
            .chain(self.layers.iter().flat_map(Layer::matrices))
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

pub(crate) fn matrix(source: &Source, name: &str, rows: usize, cols: usize) -> Result<Matrix> {
    let t = source.tensor(name).ok_or_else(|| missing(source, name))?;
    if t.shape != [rows as u64, cols as u64] {
        return Err(wrong_shape(source, &t, &[rows, cols]));
    }
    if !weight_dtype_supported(t.dtype) {
        return Err(EngineError::Unsupported(format!(
            "tensor `{name}` is {}; the backends run f32, f16, bf16, q4_0, q5_0, q8_0, q4_K and \
             q6_K weights",
            t.dtype
        )));
    }
    let layout = t.dtype.layout();
    // The readers have already checked that the row length is a whole number of blocks.
    let row_bytes = cols / layout.block_elems as usize * layout.block_bytes as usize;
    debug_assert_eq!(row_bytes * rows, t.data.len());
    Ok(Matrix {
        dtype: t.dtype,
        rows,
        cols,
        offset: t.file_offset as usize,
        row_bytes,
    })
}

/// A one-dimensional tensor, decoded to `f32`.
pub(crate) fn vector(source: &Source, name: &str, len: usize) -> Result<Vec<f32>> {
    let t = source.tensor(name).ok_or_else(|| missing(source, name))?;
    if t.shape != [len as u64] {
        return Err(wrong_shape(source, &t, &[len]));
    }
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
