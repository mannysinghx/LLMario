//! The configuration of a Qwen4 model (`general.architecture = qwen4exp`), read from GGUF
//! metadata.
//!
//! Qwen4 is not the dense transformer [`ModelConfig`](crate::ModelConfig) describes:
//! - most layers are linear attention (a gated delta net) and every fourth is full attention
//!   with a sparse-attention indexer;
//! - every layer has a mixture of experts and a shared expert;
//! - four hyper-connection streams replace the single residual;
//! - one layer adds hashed n-gram embeddings (PLE);
//! - the last layer is a next-token-prediction (MTP) block.
//!
//! Its configuration is therefore a type of its own, carried in
//! [`ModelConfig::qwen4`](crate::ModelConfig::qwen4); the common fields of `ModelConfig`
//! describe its attention layers and experts.
//!
//! The keys, their defaults and the checks follow llama.cpp b13132
//! (`src/models/qwen4exp.cpp`, `llama_model_qwen4exp::load_arch_hparams`). Where llama.cpp falls
//! back on a key this file does not have (`feed_forward_length` for the expert widths), the key
//! is required here instead, so that nothing is inferred silently.

use crate::arch::GgufMetadata;
use crate::error::{EngineError, Result};

/// The value of `general.architecture` for Qwen4.
pub const QWEN4_ARCH: &str = "qwen4exp";
const GGUF: &str = "GGUF";
/// llama.cpp's `LLAMA_MAX_PLE_NGRAM` and `LLAMA_MAX_PLE_HEADS`.
const MAX_PLE_NGRAM: u32 = 8;
const MAX_PLE_HEADS: u32 = 64;
/// llama.cpp's default `full_attention_interval` when the file gives neither it nor
/// `attention.recurrent_layers`.
const DEFAULT_FULL_ATTENTION_INTERVAL: u32 = 4;

/// What mixes tokens in one layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Qwen4Mixer {
    /// Linear attention: the gated delta net, with a per-sequence state.
    DeltaNet,
    /// Full attention. `compress_ratio` is the indexer's pool size (0: attention is dense).
    Attention { compress_ratio: u32 },
}

/// The full-attention layers.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4Attention {
    pub num_heads: u32,
    pub num_kv_heads: u32,
    /// Width of a query, key and value head (they are equal).
    pub head_dim: u32,
    /// Dimensions of a head that the rotary embedding turns (IMRoPE).
    pub rope_dims: u32,
    pub rope_theta: f32,
    /// IMRoPE sections: how the rotated pairs are shared among the position axes.
    pub rope_sections: [u32; 4],
    /// `attention.scale`, if the file gives one; otherwise 1/sqrt(head_dim).
    pub scale: Option<f32>,
}

/// The sparse-attention indexer of the full-attention layers (QSA).
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4Indexer {
    pub num_heads: u32,
    pub head_dim: u32,
    /// Most cells a token attends to, besides the incomplete tail.
    pub top_k: u32,
    /// Cells per pooled indexer key: the one compress ratio all indexed layers share (0 if no
    /// layer is indexed).
    pub pool: u32,
}

/// The gated delta net of the linear-attention layers.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4DeltaNet {
    /// Width of the causal convolution over the projected query, key and value.
    pub conv_kernel: u32,
    /// Key (and query) heads: `ssm.group_count`.
    pub num_k_heads: u32,
    /// Value heads: `ssm.time_step_rank`.
    pub num_v_heads: u32,
    /// Width of a key and of a value head: `ssm.state_size`. The state is
    /// `head_dim × head_dim` per value head.
    pub head_dim: u32,
    /// `ssm.inner_size`: `num_v_heads × head_dim`.
    pub inner_size: u32,
}

impl Qwen4DeltaNet {
    /// Channels of the convolution: query, key and value together.
    pub fn conv_channels(&self) -> u32 {
        2 * self.num_k_heads * self.head_dim + self.num_v_heads * self.head_dim
    }

    /// Bytes of one sequence's recurrent state in one layer, in `f32`: the delta-net state and
    /// the convolution's tail.
    pub fn state_bytes(&self) -> u64 {
        let state = u64::from(self.num_v_heads) * u64::from(self.head_dim).pow(2);
        let tail = u64::from(self.conv_kernel - 1) * u64::from(self.conv_channels());
        (state + tail) * 4
    }
}

/// The mixture of experts of every layer.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4Moe {
    pub num_experts: u32,
    pub experts_per_token: u32,
    /// Width of one expert, per layer (every layer, the MTP block included).
    pub expert_ffn: Vec<u32>,
    /// Width of the shared expert.
    pub shared_ffn: u32,
    /// `expert_weights_scale`, if the file gives one. The router is a softmax and the chosen
    /// experts' weights are renormalised to sum to one.
    pub weights_scale: Option<f32>,
}

/// Hashed n-gram embeddings (PLE), added in one layer.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4Ple {
    pub layer: u32,
    /// Longest n-gram hashed (bigrams up to this).
    pub ngram_size: u32,
    pub heads_per_ngram: u32,
    /// Width of the dilated causal convolution that follows the gather.
    pub conv_kernel: u32,
    /// The token that resets the n-gram window.
    pub eos_token_id: u32,
    /// The token an image position hashes as, if the file says (otherwise `eos_token_id`).
    pub image_token_id: Option<u32>,
    /// Width of one gathered row: `embedding_length_per_layer_input`.
    pub head_dim: u32,
    pub layer_multipliers: Vec<u64>,
    /// First row of each head's range in the shared table.
    pub head_offsets: Vec<u32>,
    /// Rows in each head's range.
    pub head_vocab_sizes: Vec<u32>,
}

impl Qwen4Ple {
    /// Rows gathered per token: `(ngram_size - 1) × heads_per_ngram`.
    pub fn num_heads(&self) -> u32 {
        (self.ngram_size - 1) * self.heads_per_ngram
    }

    /// Fewest rows the table must have to hold every head's range.
    pub fn min_rows(&self) -> u64 {
        self.head_offsets
            .iter()
            .zip(&self.head_vocab_sizes)
            .take(self.num_heads() as usize)
            .map(|(&o, &n)| u64::from(o) + u64::from(n))
            .max()
            .unwrap_or(0)
    }
}

/// A Qwen4 model's configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4Config {
    pub vocab_size: u32,
    pub hidden_size: u32,
    /// Layers of the trunk; the MTP blocks follow them in [`Qwen4Config::layers`].
    pub num_layers: u32,
    /// Next-token-prediction blocks after the trunk (`nextn_predict_layers`).
    pub num_mtp_layers: u32,
    pub max_position_embeddings: u32,
    pub rms_norm_eps: f32,
    /// The token mixer of every layer, trunk then MTP.
    pub layers: Vec<Qwen4Mixer>,
    pub attention: Qwen4Attention,
    pub indexer: Qwen4Indexer,
    pub delta_net: Qwen4DeltaNet,
    pub moe: Qwen4Moe,
    /// Hyper-connection streams.
    pub hc_streams: u32,
    /// Rank of the hyper-connection gates.
    pub hc_low_rank: u32,
    pub ple: Option<Qwen4Ple>,
    pub bos_token_id: Option<u32>,
    pub eos_token_ids: Vec<u32>,
}

/// Reads the metadata of one architecture prefix.
struct Keys<'a> {
    meta: &'a dyn GgufMetadata,
}

impl Keys<'_> {
    fn name(suffix: &str) -> String {
        format!("{QWEN4_ARCH}.{suffix}")
    }

    fn missing(key: &str) -> EngineError {
        EngineError::format(GGUF, format!("missing required key `{key}`"))
    }

    fn narrow(key: &str, v: u64) -> Result<u32> {
        u32::try_from(v).map_err(|_| {
            EngineError::format(GGUF, format!("`{key}` = {v} does not fit in 32 bits"))
        })
    }

    fn opt_u32_at(&self, key: &str) -> Result<Option<u32>> {
        self.meta
            .meta_u64(key)
            .map(|v| Self::narrow(key, v))
            .transpose()
    }

    fn opt_u32(&self, suffix: &str) -> Result<Option<u32>> {
        self.opt_u32_at(&Self::name(suffix))
    }

    fn u32(&self, suffix: &str) -> Result<u32> {
        let key = Self::name(suffix);
        self.opt_u32_at(&key)?.ok_or_else(|| Self::missing(&key))
    }

    /// A required integer that must not be 0 (llama.cpp's `qwen4exp_require_nonzero`).
    fn nonzero(&self, suffix: &str) -> Result<u32> {
        let v = self.u32(suffix)?;
        if v == 0 {
            return Err(EngineError::Config(format!(
                "`{}` must be greater than zero",
                Self::name(suffix)
            )));
        }
        Ok(v)
    }

    fn opt_f32(&self, suffix: &str) -> Option<f32> {
        self.meta.meta_f64(&Self::name(suffix)).map(|v| v as f32)
    }

    fn u64_array(&self, suffix: &str) -> Option<Vec<u64>> {
        self.meta.meta_u64_array(&Self::name(suffix))
    }

    fn u32_array(&self, suffix: &str) -> Result<Option<Vec<u32>>> {
        let key = Self::name(suffix);
        self.u64_array(suffix)
            .map(|a| a.into_iter().map(|v| Self::narrow(&key, v)).collect())
            .transpose()
    }

    /// A per-layer integer: an array of exactly `n` values, or one value for every layer
    /// (llama.cpp's `get_key_or_arr`). `None` if absent.
    fn per_layer(&self, suffix: &str, n: u32) -> Result<Option<Vec<u32>>> {
        let key = Self::name(suffix);
        if let Some(a) = self.u32_array(suffix)? {
            if a.len() != n as usize {
                return Err(EngineError::format(
                    GGUF,
                    format!("`{key}` has {} entries for {n} layers", a.len()),
                ));
            }
            return Ok(Some(a));
        }
        Ok(self.opt_u32(suffix)?.map(|v| vec![v; n as usize]))
    }
}

impl Qwen4Config {
    /// Reads and checks the configuration. Errors name the key at fault.
    pub fn from_gguf(meta: &dyn GgufMetadata) -> Result<Qwen4Config> {
        match meta.meta_str("general.architecture") {
            Some(QWEN4_ARCH) => {}
            Some(other) => {
                return Err(EngineError::Config(format!(
                    "general.architecture is `{other}`, not `{QWEN4_ARCH}`"
                )));
            }
            None => return Err(Keys::missing("general.architecture")),
        }
        let k = Keys { meta };

        let n_all = k.nonzero("block_count")?;
        let num_mtp_layers = k.opt_u32("nextn_predict_layers")?.unwrap_or(0);
        if num_mtp_layers >= n_all {
            return Err(EngineError::Config(format!(
                "{num_mtp_layers} next-token-prediction layers leave no trunk in {n_all} layers"
            )));
        }
        let num_layers = n_all - num_mtp_layers;
        let hidden_size = k.nonzero("embedding_length")?;

        let vocab_size = match k.opt_u32("vocab_size")? {
            Some(n) => n,
            None => {
                let tokens = "tokenizer.ggml.tokens";
                let n = meta.meta_array_len(tokens).ok_or_else(|| {
                    EngineError::format(
                        GGUF,
                        format!(
                            "neither `{}` nor `{tokens}` gives the vocabulary size",
                            Keys::name("vocab_size")
                        ),
                    )
                })?;
                Keys::narrow(tokens, n as u64)?
            }
        };

        // Token mixers: an explicit list, or full attention every `full_attention_interval`-th
        // trunk layer (the MTP blocks are attention).
        let recurrent: Vec<bool> =
            match meta.meta_bool_array(&Keys::name("attention.recurrent_layers")) {
                Some(list) => {
                    if list.len() != n_all as usize {
                        return Err(EngineError::format(
                            GGUF,
                            format!(
                                "`{}` has {} entries for {n_all} layers",
                                Keys::name("attention.recurrent_layers"),
                                list.len()
                            ),
                        ));
                    }
                    list
                }
                None => {
                    let interval = k
                        .opt_u32("full_attention_interval")?
                        .unwrap_or(DEFAULT_FULL_ATTENTION_INTERVAL);
                    if interval == 0 {
                        return Err(EngineError::Config(format!(
                            "`{}` must be greater than zero",
                            Keys::name("full_attention_interval")
                        )));
                    }
                    (0..n_all)
                        .map(|i| i < num_layers && (i + 1) % interval != 0)
                        .collect()
                }
            };
        let ratios = k
            .per_layer("attention.compress_ratios", n_all)?
            .unwrap_or_else(|| vec![0; n_all as usize]);
        let layers: Vec<Qwen4Mixer> = recurrent
            .iter()
            .zip(&ratios)
            .map(|(&r, &compress_ratio)| {
                if r {
                    Qwen4Mixer::DeltaNet
                } else {
                    Qwen4Mixer::Attention { compress_ratio }
                }
            })
            .collect();

        let head_dim = k.nonzero("attention.key_length")?;
        let value_dim = k.nonzero("attention.value_length")?;
        let mut sections = [0u32; 4];
        if let Some(list) = k.u32_array("rope.dimension_sections")? {
            if list.len() > 4 {
                return Err(EngineError::format(
                    GGUF,
                    format!(
                        "`{}` has {} entries; IMRoPE has 4",
                        Keys::name("rope.dimension_sections"),
                        list.len()
                    ),
                ));
            }
            sections[..list.len()].copy_from_slice(&list);
        } else {
            return Err(Keys::missing(&Keys::name("rope.dimension_sections")));
        }
        let attention = Qwen4Attention {
            num_heads: k.nonzero("attention.head_count")?,
            num_kv_heads: k.nonzero("attention.head_count_kv")?,
            head_dim,
            rope_dims: k.opt_u32("rope.dimension_count")?.unwrap_or(head_dim),
            rope_theta: k.opt_f32("rope.freq_base").unwrap_or(10_000.0),
            rope_sections: sections,
            scale: k.opt_f32("attention.scale").filter(|&s| s != 0.0),
        };
        if value_dim != head_dim {
            return Err(EngineError::Config(format!(
                "value heads of {value_dim} and key heads of {head_dim}: Qwen4 needs them equal"
            )));
        }

        let indexer = Qwen4Indexer {
            num_heads: k.nonzero("attention.indexer.head_count")?,
            head_dim: k.nonzero("attention.indexer.key_length")?,
            top_k: k.nonzero("attention.indexer.top_k")?,
            pool: 0,
        };

        let delta_net = Qwen4DeltaNet {
            conv_kernel: k.nonzero("ssm.conv_kernel")?,
            inner_size: k.nonzero("ssm.inner_size")?,
            head_dim: k.nonzero("ssm.state_size")?,
            num_v_heads: k.nonzero("ssm.time_step_rank")?,
            num_k_heads: k.nonzero("ssm.group_count")?,
        };

        let num_experts = k.nonzero("expert_count")?;
        let experts_per_token = k.nonzero("expert_used_count")?;
        let moe = Qwen4Moe {
            num_experts,
            experts_per_token,
            expert_ffn: k
                .per_layer("expert_feed_forward_length", n_all)?
                .ok_or_else(|| Keys::missing(&Keys::name("expert_feed_forward_length")))?,
            shared_ffn: k.nonzero("expert_shared_feed_forward_length")?,
            weights_scale: k.opt_f32("expert_weights_scale").filter(|&s| s != 0.0),
        };

        let ple = Self::read_ple(&k, n_all)?;

        let eps_key = Keys::name("attention.layer_norm_rms_epsilon");
        let rms_norm_eps = meta
            .meta_f64(&eps_key)
            .ok_or_else(|| Keys::missing(&eps_key))? as f32;

        let mut config = Qwen4Config {
            vocab_size,
            hidden_size,
            num_layers,
            num_mtp_layers,
            max_position_embeddings: k.nonzero("context_length")?,
            rms_norm_eps,
            layers,
            attention,
            indexer,
            delta_net,
            moe,
            hc_streams: k.u32("hyper_connection.count")?,
            hc_low_rank: k.nonzero("hyper_connection.low_rank")?,
            ple,
            bos_token_id: k.opt_u32_at("tokenizer.ggml.bos_token_id")?,
            eos_token_ids: k
                .opt_u32_at("tokenizer.ggml.eos_token_id")?
                .into_iter()
                .collect(),
        };
        config.indexer.pool = config.shared_compress_ratio()?;
        config.validate()?;
        Ok(config)
    }

    fn read_ple(k: &Keys<'_>, n_all: u32) -> Result<Option<Qwen4Ple>> {
        let Some(layers) = k.u32_array("ple.layers")? else {
            return Ok(None);
        };
        if layers.is_empty() {
            return Ok(None);
        }
        // llama.cpp holds one set of hash constants, so one PLE layer.
        if layers.len() != 1 {
            return Err(EngineError::Unsupported(format!(
                "`{}` lists {} layers; only one PLE layer is supported",
                Keys::name("ple.layers"),
                layers.len()
            )));
        }
        let layer = layers[0];
        if layer >= n_all {
            return Err(EngineError::Config(format!(
                "PLE layer {layer} is out of range for {n_all} layers"
            )));
        }
        let required_u64 = |suffix: &str| {
            k.u64_array(suffix)
                .ok_or_else(|| Keys::missing(&Keys::name(suffix)))
        };
        let narrow_all = |suffix: &str, values: Vec<u64>| -> Result<Vec<u32>> {
            values
                .into_iter()
                .map(|v| Keys::narrow(&Keys::name(suffix), v))
                .collect()
        };
        Ok(Some(Qwen4Ple {
            layer,
            ngram_size: k.u32("ple.ngram_size")?,
            heads_per_ngram: k.u32("ple.heads_per_ngram")?,
            conv_kernel: k.nonzero("ple.conv_kernel")?,
            eos_token_id: k.u32("ple.eos_token_id")?,
            image_token_id: k.opt_u32("ple.image_token_id")?.filter(|&t| t != 0),
            head_dim: k.nonzero("embedding_length_per_layer_input")?,
            layer_multipliers: required_u64("ple.layer_multipliers")?,
            head_offsets: narrow_all("ple.head_offsets", required_u64("ple.head_offsets")?)?,
            head_vocab_sizes: narrow_all(
                "ple.head_vocab_sizes",
                required_u64("ple.head_vocab_sizes")?,
            )?,
        }))
    }

    /// The one compress ratio every indexed layer shares, or 0 if none is indexed.
    fn shared_compress_ratio(&self) -> Result<u32> {
        let mut pool = 0;
        for (i, layer) in self.layers.iter().enumerate() {
            match *layer {
                Qwen4Mixer::Attention { compress_ratio: 0 } | Qwen4Mixer::DeltaNet => {}
                Qwen4Mixer::Attention { compress_ratio: r } => {
                    if pool != 0 && r != pool {
                        return Err(EngineError::Config(format!(
                            "indexed layers must share one compress ratio; layer {i} has {r}, \
                             an earlier one {pool}"
                        )));
                    }
                    pool = r;
                }
            }
        }
        Ok(pool)
    }

    /// Checks the relations llama.cpp checks, and those the shapes rely on.
    pub fn validate(&self) -> Result<()> {
        let bad = |reason: String| Err(EngineError::Config(reason));
        let a = &self.attention;
        if a.num_heads % a.num_kv_heads != 0 {
            return bad(format!(
                "{} query heads are not a multiple of {} key/value heads",
                a.num_heads, a.num_kv_heads
            ));
        }
        if a.rope_dims == 0 || a.rope_dims > a.head_dim || a.rope_dims % 2 != 0 {
            return bad(format!(
                "{} rotated dimensions in heads of {}: need an even number, at most the head",
                a.rope_dims, a.head_dim
            ));
        }
        // ggml asserts that the sections fit the rotated dimensions.
        let sections: u32 = a.rope_sections.iter().sum();
        if sections == 0 || sections > a.rope_dims {
            return bad(format!(
                "IMRoPE sections {:?} (sum {sections}) for {} rotated dimensions",
                a.rope_sections, a.rope_dims
            ));
        }
        if !(a.rope_theta.is_finite() && a.rope_theta > 0.0) {
            return bad(format!("rope base {} must be positive", a.rope_theta));
        }
        if !(self.rms_norm_eps.is_finite() && self.rms_norm_eps > 0.0) {
            return bad(format!(
                "rms_norm_eps {} must be positive",
                self.rms_norm_eps
            ));
        }

        // A hyper-connection count of 1 has nothing to mix: llama.cpp, transformers, vLLM and
        // SGLang all refuse it.
        if self.hc_streams <= 1 {
            return bad(format!(
                "`{}` must be greater than one, got {}",
                Keys::name("hyper_connection.count"),
                self.hc_streams
            ));
        }

        let d = &self.delta_net;
        if d.num_v_heads * d.head_dim != d.inner_size {
            return bad(format!(
                "delta net: {} value heads of {} are not the inner size {}",
                d.num_v_heads, d.head_dim, d.inner_size
            ));
        }
        if d.num_v_heads % d.num_k_heads != 0 {
            return bad(format!(
                "delta net: {} value heads are not a multiple of {} key heads",
                d.num_v_heads, d.num_k_heads
            ));
        }

        let m = &self.moe;
        if m.experts_per_token > m.num_experts {
            return bad(format!(
                "{} experts per token out of {}",
                m.experts_per_token, m.num_experts
            ));
        }
        if let Some(i) = m.expert_ffn.iter().position(|&w| w == 0) {
            return bad(format!("layer {i} has experts of width 0"));
        }

        // QSA: a pool above 1 that divides the budget.
        let pool = self.indexer.pool;
        if pool == 1 || (pool > 0 && self.indexer.top_k % pool != 0) {
            return bad(format!(
                "QSA needs a compress ratio above 1 that divides the budget, got {pool} and {}",
                self.indexer.top_k
            ));
        }

        if let Some(p) = &self.ple {
            if !(2..=MAX_PLE_NGRAM).contains(&p.ngram_size) {
                return bad(format!("PLE n-gram size {} is out of range", p.ngram_size));
            }
            let heads = p.num_heads();
            if heads == 0 || heads > MAX_PLE_HEADS {
                return bad(format!("PLE head count {heads} is out of range"));
            }
            if p.layer_multipliers.len() < p.ngram_size as usize {
                return bad(format!(
                    "`{}` has {} entries, but at least {} are required",
                    Keys::name("ple.layer_multipliers"),
                    p.layer_multipliers.len(),
                    p.ngram_size
                ));
            }
            for (name, list) in [
                ("ple.head_offsets", &p.head_offsets),
                ("ple.head_vocab_sizes", &p.head_vocab_sizes),
            ] {
                if list.len() < heads as usize {
                    return bad(format!(
                        "`{}` has {} entries, but at least {heads} are required",
                        Keys::name(name),
                        list.len()
                    ));
                }
            }
            // Only the first `heads` ranges are used, and each must fit an i32 row index.
            for h in 0..heads as usize {
                let (o, n) = (p.head_offsets[h], p.head_vocab_sizes[h]);
                if n == 0 || u64::from(o) + u64::from(n) > i32::MAX as u64 {
                    return bad(format!(
                        "PLE head {h} range does not fit the int32 row index"
                    ));
                }
            }
            // The PLE convolution's history is kept in the recurrent state, which only delta-net
            // layers have.
            if self.layers[p.layer as usize] != Qwen4Mixer::DeltaNet {
                return bad(format!(
                    "PLE layer {} is not a linear attention layer",
                    p.layer
                ));
            }
        }

        for id in self.bos_token_id.iter().chain(&self.eos_token_ids) {
            if *id >= self.vocab_size {
                return bad(format!(
                    "special token id {id} is outside the vocabulary of {}",
                    self.vocab_size
                ));
            }
        }
        Ok(())
    }

    /// Number of trunk layers of each kind: (delta net, attention).
    pub fn trunk_mixers(&self) -> (u32, u32) {
        let trunk = &self.layers[..self.num_layers as usize];
        let delta = trunk.iter().filter(|l| **l == Qwen4Mixer::DeltaNet).count() as u32;
        (delta, self.num_layers - delta)
    }

    /// Bytes of one sequence's recurrent state across the trunk, in `f32`: the delta-net states
    /// and convolution tails, and the PLE convolution's tail.
    pub fn recurrent_state_bytes(&self) -> u64 {
        let (delta, _) = self.trunk_mixers();
        let ple = self.ple.as_ref().map_or(0, |p| {
            let history = u64::from(p.conv_kernel - 1) * u64::from(p.ngram_size);
            history * u64::from(self.hc_streams) * u64::from(self.hidden_size) * 4
        });
        u64::from(delta) * self.delta_net.state_bytes() + ple
    }

    /// Bytes of key and value cache per token across the trunk's attention layers, for
    /// elements of `elem_bytes`.
    pub fn kv_bytes_per_token(&self, elem_bytes: u64) -> u64 {
        let (_, attention) = self.trunk_mixers();
        let a = &self.attention;
        u64::from(attention) * 2 * u64::from(a.num_kv_heads) * u64::from(a.head_dim) * elem_bytes
    }

    /// The trunk's attention layers that have an indexer (a compress ratio above 0).
    pub fn indexed_layers(&self) -> u32 {
        self.layers[..self.num_layers as usize]
            .iter()
            .filter(
                |l| matches!(l, Qwen4Mixer::Attention { compress_ratio } if *compress_ratio > 0),
            )
            .count() as u32
    }

    /// Bytes of indexer keys kept per token across the trunk's indexed layers, for elements of
    /// `elem_bytes`: a raw key per token and a pooled key per `indexer.pool` tokens.
    pub fn index_bytes_per_token(&self, elem_bytes: u64) -> u64 {
        if self.indexer.pool == 0 {
            return 0;
        }
        let per_pool = u64::from(self.indexer.pool + 1) * u64::from(self.indexer.head_dim);
        u64::from(self.indexed_layers()) * per_pool * elem_bytes / u64::from(self.indexer.pool)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    /// Metadata held in maps, standing in for a GGUF file.
    #[derive(Default, Clone)]
    struct Meta {
        strings: HashMap<String, String>,
        ints: HashMap<String, u64>,
        floats: HashMap<String, f64>,
        ints_arrays: HashMap<String, Vec<u64>>,
        bool_arrays: HashMap<String, Vec<bool>>,
    }

    impl GgufMetadata for Meta {
        fn meta_str(&self, key: &str) -> Option<&str> {
            self.strings.get(key).map(String::as_str)
        }
        fn meta_u64(&self, key: &str) -> Option<u64> {
            self.ints.get(key).copied()
        }
        fn meta_f64(&self, key: &str) -> Option<f64> {
            self.floats
                .get(key)
                .copied()
                .or_else(|| self.ints.get(key).map(|&v| v as f64))
        }
        fn meta_array_len(&self, key: &str) -> Option<usize> {
            self.ints_arrays.get(key).map(Vec::len)
        }
        fn has_tensor(&self, _: &str) -> bool {
            false
        }
        fn meta_u64_array(&self, key: &str) -> Option<Vec<u64>> {
            self.ints_arrays.get(key).cloned()
        }
        fn meta_bool_array(&self, key: &str) -> Option<Vec<bool>> {
            self.bool_arrays.get(key).cloned()
        }
    }

    impl Meta {
        fn int(&mut self, suffix: &str, v: u64) -> &mut Self {
            self.ints.insert(format!("qwen4exp.{suffix}"), v);
            self
        }
        fn array(&mut self, suffix: &str, v: &[u64]) -> &mut Self {
            self.ints_arrays
                .insert(format!("qwen4exp.{suffix}"), v.to_vec());
            self
        }
        fn remove(&mut self, suffix: &str) -> &mut Self {
            let key = format!("qwen4exp.{suffix}");
            self.ints.remove(&key);
            self.ints_arrays.remove(&key);
            self.bool_arrays.remove(&key);
            self.floats.remove(&key);
            self
        }
    }

    /// The metadata of the Qwen4-35B-A3B file (Unsloth UD-Q4_K_XL), as read from its header on
    /// 2026-12-12; the tokenizer arrays are left out.
    fn qwen4_35b() -> Meta {
        let mut m = Meta::default();
        m.strings
            .insert("general.architecture".into(), "qwen4exp".into());
        for (k, v) in [
            ("block_count", 41),
            ("context_length", 1_048_576),
            ("embedding_length", 2048),
            ("attention.head_count", 16),
            ("attention.head_count_kv", 2),
            ("expert_count", 256),
            ("expert_used_count", 8),
            ("attention.key_length", 256),
            ("attention.value_length", 256),
            ("expert_feed_forward_length", 512),
            ("expert_shared_feed_forward_length", 512),
            ("nextn_predict_layers", 1),
            ("ssm.conv_kernel", 4),
            ("ssm.state_size", 128),
            ("ssm.group_count", 16),
            ("ssm.time_step_rank", 32),
            ("ssm.inner_size", 4096),
            ("full_attention_interval", 4),
            ("rope.dimension_count", 64),
            ("hyper_connection.count", 4),
            ("hyper_connection.low_rank", 256),
            ("attention.indexer.head_count", 4),
            ("attention.indexer.key_length", 128),
            ("attention.indexer.top_k", 2048),
            ("ple.ngram_size", 3),
            ("ple.heads_per_ngram", 8),
            ("ple.conv_kernel", 4),
            ("ple.eos_token_id", 248_044),
            ("ple.image_token_id", 248_056),
            ("embedding_length_per_layer_input", 128),
        ] {
            m.int(k, v);
        }
        m.ints.insert("tokenizer.ggml.eos_token_id".into(), 248_046);
        m.ints.insert("qwen4exp.vocab_size".into(), 248_320);
        m.floats
            .insert("qwen4exp.rope.freq_base".into(), 10_000_000.0);
        m.floats.insert(
            "qwen4exp.attention.layer_norm_rms_epsilon".into(),
            9.999_999_974_752_427e-7,
        );
        m.array("rope.dimension_sections", &[11, 11, 10, 0]);
        let recurrent: Vec<bool> = (0..41u32).map(|i| i < 40 && (i + 1) % 4 != 0).collect();
        m.bool_arrays
            .insert("qwen4exp.attention.recurrent_layers".into(), recurrent);
        let ratios: Vec<u64> = (0..41u64)
            .map(|i| if i == 40 || (i + 1) % 4 == 0 { 4 } else { 0 })
            .collect();
        m.array("attention.compress_ratios", &ratios);
        m.array("ple.layers", &[1]);
        m.array(
            "ple.layer_multipliers",
            &[23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071],
        );
        m.array(
            "ple.head_offsets",
            &[
                0,
                10_000_019,
                20_000_098,
                30_000_201,
                40_000_322,
                50_000_461,
                60_000_602,
                70_000_771,
                80_000_960,
                90_001_183,
                100_001_412,
                110_001_659,
                120_001_912,
                130_002_173,
                140_002_444,
                150_002_747,
            ],
        );
        m.array(
            "ple.head_vocab_sizes",
            &[
                10_000_019, 10_000_079, 10_000_103, 10_000_121, 10_000_139, 10_000_141, 10_000_169,
                10_000_189, 10_000_223, 10_000_229, 10_000_247, 10_000_253, 10_000_261, 10_000_271,
                10_000_303, 10_000_339,
            ],
        );
        m
    }

    fn err(m: &Meta) -> String {
        Qwen4Config::from_gguf(m).unwrap_err().to_string()
    }

    #[test]
    fn reads_qwen4_35b() {
        let c = Qwen4Config::from_gguf(&qwen4_35b()).unwrap();
        assert_eq!((c.num_layers, c.num_mtp_layers), (40, 1));
        assert_eq!((c.hidden_size, c.vocab_size), (2048, 248_320));
        assert_eq!(c.max_position_embeddings, 1_048_576);
        assert_eq!(c.rms_norm_eps, 1e-6);
        assert_eq!(c.layers.len(), 41);
        assert_eq!(c.trunk_mixers(), (30, 10));
        for (i, layer) in c.layers.iter().enumerate() {
            let want = if i == 40 || (i + 1) % 4 == 0 {
                Qwen4Mixer::Attention { compress_ratio: 4 }
            } else {
                Qwen4Mixer::DeltaNet
            };
            assert_eq!(*layer, want, "layer {i}");
        }
        let a = &c.attention;
        assert_eq!((a.num_heads, a.num_kv_heads, a.head_dim), (16, 2, 256));
        assert_eq!((a.rope_dims, a.rope_theta), (64, 1e7));
        assert_eq!(a.rope_sections, [11, 11, 10, 0]);
        assert_eq!(a.scale, None);
        assert_eq!(
            c.indexer,
            Qwen4Indexer {
                num_heads: 4,
                head_dim: 128,
                top_k: 2048,
                pool: 4
            }
        );
        let d = &c.delta_net;
        assert_eq!((d.num_k_heads, d.num_v_heads, d.head_dim), (16, 32, 128));
        assert_eq!(
            (d.conv_kernel, d.inner_size, d.conv_channels()),
            (4, 4096, 8192)
        );
        assert_eq!((c.moe.num_experts, c.moe.experts_per_token), (256, 8));
        assert_eq!(c.moe.expert_ffn, vec![512; 41]);
        assert_eq!((c.moe.shared_ffn, c.moe.weights_scale), (512, None));
        assert_eq!((c.hc_streams, c.hc_low_rank), (4, 256));
        let p = c.ple.as_ref().unwrap();
        assert_eq!((p.layer, p.ngram_size, p.heads_per_ngram), (1, 3, 8));
        assert_eq!((p.num_heads(), p.head_dim, p.conv_kernel), (16, 128, 4));
        assert_eq!((p.eos_token_id, p.image_token_id), (248_044, Some(248_056)));
        // The table in the file has 160,003,584 rows; the head ranges need 160,003,086.
        assert_eq!(p.min_rows(), 160_003_086);
        assert_eq!(c.eos_token_ids, [248_046]);
        assert_eq!(c.bos_token_id, None);

        // The sizes quoted in the plan: 63 MiB of recurrent state per sequence, 20 KiB of
        // half-float KV per token.
        let state = 30 * (32 * 128 * 128 + 3 * 8192) * 4 + 9 * 4 * 2048 * 4;
        assert_eq!(c.recurrent_state_bytes(), state);
        assert_eq!(state / (1 << 20), 63);
        assert_eq!(c.kv_bytes_per_token(2), 20 * 1024);
        assert_eq!(c.indexed_layers(), 10);
        // (4 raw keys + 1 pooled key) of 128 half floats per 4 tokens, in 10 layers.
        assert_eq!(c.index_bytes_per_token(2), 3200);
    }

    #[test]
    fn the_common_config_describes_qwen4_35b() {
        use crate::{ModelArch, ModelConfig};
        let c = ModelConfig::from_gguf(&qwen4_35b()).unwrap();
        assert_eq!(c.arch, ModelArch::Qwen4Exp);
        assert_eq!(
            (c.num_layers, c.hidden_size, c.vocab_size),
            (40, 2048, 248_320)
        );
        assert_eq!(
            (c.num_attention_heads, c.num_kv_heads, c.head_dim),
            (16, 2, 256)
        );
        // Ten attention layers keep keys and values; the thirty delta-net layers do not.
        assert_eq!(c.kv_layers(), 10);
        assert!(c.qk_norm && !c.qkv_bias && !c.o_bias);
        let moe = c.moe.as_ref().unwrap();
        assert_eq!(
            (
                moe.num_experts,
                moe.experts_per_token,
                moe.expert_intermediate_size
            ),
            (256, 8, 512)
        );
        assert!(moe.normalize_weights);
        assert_eq!(moe.weights_scale, 1.0);
        assert_eq!(c.intermediate_size, 512);
        // `has_tensor` says no to everything here, so the output is tied.
        assert!(c.tie_word_embeddings);
        assert_eq!(c.eos_token_ids, [248_046]);
        assert_eq!(c.qwen4, Some(Qwen4Config::from_gguf(&qwen4_35b()).unwrap()));
        // The same file's errors come through.
        let mut bad = qwen4_35b();
        bad.int("hyper_connection.count", 1);
        assert!(ModelConfig::from_gguf(&bad).is_err());
        // The identifier maps both ways.
        assert_eq!(ModelArch::from_id("qwen4exp"), Some(ModelArch::Qwen4Exp));
        assert_eq!(ModelArch::Qwen4Exp.id(), "qwen4exp");
    }

    #[test]
    fn mixers_follow_the_interval_without_a_list() {
        let mut m = qwen4_35b();
        m.remove("attention.recurrent_layers");
        let c = Qwen4Config::from_gguf(&m).unwrap();
        assert_eq!(
            c.layers,
            Qwen4Config::from_gguf(&qwen4_35b()).unwrap().layers
        );
        // Every third layer (2, 5, …, 38) is attention; the MTP block is attention too.
        m.int("full_attention_interval", 3);
        let c = Qwen4Config::from_gguf(&m).unwrap();
        assert_eq!(c.trunk_mixers(), (27, 13));
        assert_eq!(c.layers[40], Qwen4Mixer::Attention { compress_ratio: 4 });
        // Every second layer would make layer 1, the PLE layer, attention: refused.
        m.int("full_attention_interval", 2);
        assert!(err(&m).contains("PLE layer 1 is not a linear attention layer"));
        m.int("full_attention_interval", 0);
        assert!(err(&m).contains("full_attention_interval` must be greater than zero"));
    }

    #[test]
    fn a_scalar_stands_for_every_layer() {
        let mut m = qwen4_35b();
        m.remove("attention.compress_ratios")
            .remove("expert_feed_forward_length");
        m.array("expert_feed_forward_length", &[384; 41]);
        let c = Qwen4Config::from_gguf(&m).unwrap();
        assert_eq!(c.indexer.pool, 0);
        assert!(c.layers.iter().all(|l| matches!(
            l,
            Qwen4Mixer::DeltaNet | Qwen4Mixer::Attention { compress_ratio: 0 }
        )));
        assert_eq!(c.moe.expert_ffn, vec![384; 41]);
        m.array("expert_feed_forward_length", &[384; 40]);
        assert!(err(&m).contains("has 40 entries for 41 layers"));
    }

    #[test]
    fn without_ple_keys_there_is_no_ple() {
        let mut m = qwen4_35b();
        m.remove("ple.layers");
        assert_eq!(Qwen4Config::from_gguf(&m).unwrap().ple, None);
    }

    #[test]
    fn what_llama_cpp_refuses_is_refused() {
        type Edit = Box<dyn Fn(&mut Meta)>;
        let cases: Vec<(Edit, &str)> = vec![
            (
                Box::new(|m| {
                    m.int("hyper_connection.count", 1);
                }),
                "hyper_connection.count` must be greater than one",
            ),
            (
                Box::new(|m| {
                    m.int("ssm.state_size", 0);
                }),
                "ssm.state_size` must be greater than zero",
            ),
            (
                Box::new(|m| {
                    m.int("attention.indexer.top_k", 0);
                }),
                "indexer.top_k` must be greater than zero",
            ),
            (
                Box::new(|m| {
                    m.int("attention.indexer.top_k", 2046);
                }),
                "divides the budget, got 4 and 2046",
            ),
            (
                Box::new(|m| {
                    let mut r = vec![0u64; 41];
                    r[3] = 4;
                    r[7] = 8;
                    m.array("attention.compress_ratios", &r);
                }),
                "layer 7 has 8, an earlier one 4",
            ),
            (
                Box::new(|m| {
                    let mut r = vec![0u64; 41];
                    r[3] = 1;
                    m.array("attention.compress_ratios", &r);
                }),
                "compress ratio above 1",
            ),
            (
                Box::new(|m| {
                    m.array("ple.layers", &[3]);
                }),
                "PLE layer 3 is not a linear attention layer",
            ),
            (
                Box::new(|m| {
                    m.array("ple.layers", &[1, 2]);
                }),
                "only one PLE layer is supported",
            ),
            (
                Box::new(|m| {
                    m.array("ple.layers", &[41]);
                }),
                "PLE layer 41 is out of range",
            ),
            (
                Box::new(|m| {
                    m.int("ple.ngram_size", 9);
                }),
                "PLE n-gram size 9 is out of range",
            ),
            (
                Box::new(|m| {
                    m.int("ple.heads_per_ngram", 40);
                }),
                "PLE head count 80 is out of range",
            ),
            (
                Box::new(|m| {
                    m.array("ple.layer_multipliers", &[3, 5]);
                }),
                "layer_multipliers` has 2 entries, but at least 3 are required",
            ),
            (
                Box::new(|m| {
                    m.array("ple.head_offsets", &[0; 15]);
                }),
                "head_offsets` has 15 entries, but at least 16 are required",
            ),
            (
                Box::new(|m| {
                    let mut sizes = vec![10u64; 16];
                    sizes[5] = 0;
                    m.array("ple.head_vocab_sizes", &sizes);
                }),
                "PLE head 5 range does not fit",
            ),
            (
                Box::new(|m| {
                    let mut offsets = vec![0u64; 16];
                    offsets[2] = i32::MAX as u64;
                    m.array("ple.head_offsets", &offsets);
                }),
                "PLE head 2 range does not fit",
            ),
            (
                Box::new(|m| {
                    m.remove("ple.conv_kernel");
                }),
                "missing required key `qwen4exp.ple.conv_kernel`",
            ),
            (
                Box::new(|m| {
                    m.int("attention.value_length", 128);
                }),
                "value heads of 128 and key heads of 256",
            ),
            (
                Box::new(|m| {
                    m.int("ssm.inner_size", 2048);
                }),
                "are not the inner size 2048",
            ),
            (
                Box::new(|m| {
                    m.int("ssm.group_count", 5);
                }),
                "32 value heads are not a multiple of 5 key heads",
            ),
            (
                Box::new(|m| {
                    m.int("attention.head_count_kv", 3);
                }),
                "16 query heads are not a multiple of 3",
            ),
            (
                Box::new(|m| {
                    m.int("rope.dimension_count", 258);
                }),
                "258 rotated dimensions in heads of 256",
            ),
            (
                Box::new(|m| {
                    m.array("rope.dimension_sections", &[40, 40, 0, 0]);
                }),
                "IMRoPE sections [40, 40, 0, 0] (sum 80) for 64 rotated dimensions",
            ),
            (
                Box::new(|m| {
                    m.int("expert_used_count", 300);
                }),
                "300 experts per token out of 256",
            ),
            (
                Box::new(|m| {
                    m.remove("expert_feed_forward_length");
                }),
                "missing required key `qwen4exp.expert_feed_forward_length`",
            ),
            (
                Box::new(|m| {
                    m.int("nextn_predict_layers", 41);
                }),
                "leave no trunk",
            ),
            (
                Box::new(|m| {
                    m.bool_arrays
                        .insert("qwen4exp.attention.recurrent_layers".into(), vec![true; 40]);
                }),
                "recurrent_layers` has 40 entries for 41 layers",
            ),
            (
                Box::new(|m| {
                    m.ints.insert("tokenizer.ggml.eos_token_id".into(), 300_000);
                }),
                "special token id 300000 is outside the vocabulary",
            ),
        ];
        for (edit, needle) in cases {
            let mut m = qwen4_35b();
            edit(&mut m);
            let e = err(&m);
            assert!(e.contains(needle), "`{e}` does not mention `{needle}`");
        }
    }

    #[test]
    fn another_architecture_is_not_read_as_qwen4() {
        let mut m = qwen4_35b();
        m.strings
            .insert("general.architecture".into(), "qwen2".into());
        assert!(err(&m).contains("is `qwen2`, not `qwen4exp`"));
        m.strings.clear();
        assert!(err(&m).contains("general.architecture"));
    }
}
