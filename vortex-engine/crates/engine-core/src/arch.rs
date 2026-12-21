//! Model architecture configuration for the Llama-3 and Qwen-2.5 families.
//!
//! A [`ModelConfig`] comes from one of two places: a Hugging Face `config.json` next to a
//! safetensors model, or the metadata of a GGUF file. Both paths end in the same validation.
//!
//! Keys that Hugging Face always writes for these two model classes (the dimensions) are required
//! and a missing one is an error. Keys it may leave out take the value the `transformers` config
//! classes default to, which is the same for `LlamaConfig` and `Qwen2Config`:
//! `rms_norm_eps` 1e-6, `rope_theta` 10000, `tie_word_embeddings` false, `attention_bias` false,
//! and `num_key_value_heads` equal to `num_attention_heads`.

use crate::error::{EngineError, Result};
use serde::Deserialize;
use std::path::Path;

const HF: &str = "config.json";
const GGUF: &str = "GGUF";
const DEFAULT_RMS_NORM_EPS: f64 = 1e-6;
const DEFAULT_ROPE_THETA: f64 = 10_000.0;

/// The model families the engine runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModelArch {
    /// `model_type` / `general.architecture` = `llama`.
    Llama3,
    /// `model_type` / `general.architecture` = `qwen2`.
    Qwen25,
    /// `general.architecture` = `qwen3`: dense, with query and key norms. GGUF only so far.
    Qwen3,
    /// `general.architecture` = `qwen3moe`: [`Qwen3`](ModelArch::Qwen3) with mixture-of-experts
    /// feed-forwards. GGUF only so far.
    Qwen3Moe,
    /// `general.architecture` = `qwen4exp`: delta-net and gated attention layers,
    /// hyper-connections, experts with a shared expert, n-gram embeddings. GGUF only; its own
    /// settings are in [`ModelConfig::qwen4`].
    Qwen4Exp,
    KimiLinear,
}

impl ModelArch {
    /// The identifier both Hugging Face (`model_type`) and GGUF (`general.architecture`) use.
    pub fn id(self) -> &'static str {
        match self {
            ModelArch::Llama3 => "llama",
            ModelArch::Qwen25 => "qwen2",
            ModelArch::Qwen3 => "qwen3",
            ModelArch::Qwen3Moe => "qwen3moe",
            ModelArch::KimiLinear => "kimi-linear",
            ModelArch::Qwen4Exp => crate::qwen4::QWEN4_ARCH,
        }
    }

    pub fn from_id(id: &str) -> Option<ModelArch> {
        match id {
            "llama" => Some(ModelArch::Llama3),
            "kimi-linear" => Some(ModelArch::KimiLinear),
            "qwen2" => Some(ModelArch::Qwen25),
            "qwen3" => Some(ModelArch::Qwen3),
            "qwen3moe" => Some(ModelArch::Qwen3Moe),
            crate::qwen4::QWEN4_ARCH => Some(ModelArch::Qwen4Exp),
            _ => None,
        }
    }
}

/// The feed-forward of a mixture-of-experts model: a router picks `experts_per_token` of
/// `num_experts` SwiGLU experts for each token and adds their outputs, weighted.
#[derive(Debug, Clone, PartialEq)]
pub struct MoeConfig {
    pub num_experts: u32,
    pub experts_per_token: u32,
    /// Width of each expert's hidden layer.
    pub expert_intermediate_size: u32,
    /// The chosen experts' weights are divided by their sum.
    pub normalize_weights: bool,
    /// The chosen experts' weights are multiplied by this (1 for none).
    pub weights_scale: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelConfig {
    pub arch: ModelArch,
    pub vocab_size: u32,
    pub hidden_size: u32,
    /// Width of the feed-forward (SwiGLU) hidden layer.
    pub intermediate_size: u32,
    pub num_layers: u32,
    pub num_attention_heads: u32,
    /// Key/value heads (grouped-query attention); divides `num_attention_heads`.
    pub num_kv_heads: u32,
    /// Width of one attention head (queries, keys and values alike). `hidden_size /
    /// num_attention_heads` unless the model says otherwise.
    pub head_dim: u32,
    /// Each query and key head is RMS-normalised (with weights of its own) before rotation.
    pub qk_norm: bool,
    /// The feed-forwards are mixtures of experts.
    pub moe: Option<MoeConfig>,
    /// Longest context the model was trained for, in tokens.
    pub max_position_embeddings: u32,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    /// The output projection shares the token embedding matrix.
    pub tie_word_embeddings: bool,
    /// The query, key and value projections have bias vectors (true for Qwen-2.5).
    pub qkv_bias: bool,
    /// The attention output projection has a bias vector.
    pub o_bias: bool,
    pub bos_token_id: Option<u32>,
    /// Every token that ends generation. May be empty when the source does not say.
    pub eos_token_ids: Vec<u32>,
    /// Qwen4's own settings, for [`ModelArch::Qwen4Exp`] alone. The fields above then describe
    /// its attention layers (`num_layers` counts the trunk, without the next-token-prediction
    /// layers) and its experts (`intermediate_size` is the shared expert's width).
    pub qwen4: Option<crate::qwen4::Qwen4Config>,
}

/// Read access to GGUF metadata, implemented by the GGUF reader in `engine-weights`. It lives
/// here so that this crate does not depend on the reader.
pub trait GgufMetadata {
    fn meta_str(&self, key: &str) -> Option<&str>;
    /// An integer value of any width, if it is not negative.
    fn meta_u64(&self, key: &str) -> Option<u64>;
    /// A float value, or an integer converted to one.
    fn meta_f64(&self, key: &str) -> Option<f64>;
    fn meta_array_len(&self, key: &str) -> Option<usize>;
    fn has_tensor(&self, name: &str) -> bool;
    /// An array of integers, each of any width and not negative. `None` if the key is absent or
    /// is not such an array.
    fn meta_u64_array(&self, key: &str) -> Option<Vec<u64>> {
        let _ = key;
        None
    }
    /// An array of booleans. `None` if the key is absent or is not such an array.
    fn meta_bool_array(&self, key: &str) -> Option<Vec<bool>> {
        let _ = key;
        None
    }
    /// An array of strings. `None` if the key is absent or is not such an array.
    fn meta_str_array(&self, key: &str) -> Option<Vec<&str>> {
        let _ = key;
        None
    }
    /// A boolean value.
    fn meta_bool(&self, key: &str) -> Option<bool> {
        let _ = key;
        None
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
enum TokenIds {
    One(u32),
    Many(Vec<u32>),
}

impl TokenIds {
    fn into_vec(self) -> Vec<u32> {
        match self {
            TokenIds::One(id) => vec![id],
            TokenIds::Many(ids) => ids,
        }
    }
}

#[derive(Deserialize)]
struct RopeParameters {
    rope_theta: Option<f64>,
}

/// The keys of `config.json` the engine reads. Everything else is ignored.
#[derive(Deserialize)]
struct HfConfig {
    model_type: Option<String>,
    vocab_size: Option<u32>,
    hidden_size: Option<u32>,
    intermediate_size: Option<u32>,
    num_hidden_layers: Option<u32>,
    num_attention_heads: Option<u32>,
    num_key_value_heads: Option<u32>,
    max_position_embeddings: Option<u32>,
    rms_norm_eps: Option<f64>,
    rope_theta: Option<f64>,
    /// Newer `transformers` releases nest the RoPE settings here.
    rope_parameters: Option<RopeParameters>,
    tie_word_embeddings: Option<bool>,
    attention_bias: Option<bool>,
    use_sliding_window: Option<bool>,
    bos_token_id: Option<u32>,
    eos_token_id: Option<TokenIds>,
}

fn required<T>(value: Option<T>, format: &'static str, key: &str) -> Result<T> {
    value.ok_or_else(|| EngineError::format(format, format!("missing required key `{key}`")))
}

/// `hidden_size / num_attention_heads`, which must divide exactly. (0 heads is left to
/// [`ModelConfig::validate`] to refuse.)
fn derived_head_dim(hidden_size: u32, num_attention_heads: u32) -> Result<u32> {
    if num_attention_heads == 0 {
        return Ok(0);
    }
    if hidden_size % num_attention_heads != 0 {
        return Err(EngineError::Config(format!(
            "hidden_size {hidden_size} is not divisible by num_attention_heads \
             {num_attention_heads}"
        )));
    }
    Ok(hidden_size / num_attention_heads)
}

fn narrow(value: u64, key: &str) -> Result<u32> {
    u32::try_from(value).map_err(|_| {
        EngineError::format(GGUF, format!("`{key}` = {value} does not fit in 32 bits"))
    })
}

impl ModelConfig {
    /// Parses the text of a Hugging Face `config.json`.
    pub fn from_hf_json(json: &str) -> Result<ModelConfig> {
        let raw: HfConfig =
            serde_json::from_str(json).map_err(|e| EngineError::format(HF, e.to_string()))?;
        let model_type = required(raw.model_type, HF, "model_type")?;
        let arch = ModelArch::from_id(&model_type).ok_or_else(|| {
            EngineError::Unsupported(format!(
                "model_type `{model_type}` (supported: llama, qwen2)"
            ))
        })?;
        if matches!(
            arch,
            ModelArch::Qwen3 | ModelArch::Qwen3Moe | ModelArch::KimiLinear | ModelArch::Qwen4Exp
        ) {
            return Err(EngineError::Unsupported(format!(
                "model_type `{model_type}` from config.json: this family is read from GGUF files \
                 only so far"
            )));
        }
        if raw.use_sliding_window == Some(true) {
            return Err(EngineError::Unsupported(
                "use_sliding_window = true (sliding-window attention is not implemented)".into(),
            ));
        }
        let num_attention_heads = required(raw.num_attention_heads, HF, "num_attention_heads")?;
        let attention_bias = raw.attention_bias.unwrap_or(false);
        let (qkv_bias, o_bias) = match arch {
            // `LlamaAttention` gives all four projections a bias when `attention_bias` is set.
            ModelArch::Llama3 => (attention_bias, attention_bias),
            // `Qwen2Attention` hard-codes a bias on q, k and v and none on the output projection.
            ModelArch::Qwen25 => (true, false),
            ModelArch::Qwen3
            | ModelArch::Qwen3Moe
            | ModelArch::KimiLinear
            | ModelArch::Qwen4Exp => {
                unreachable!("refused above")
            }
        };
        let rope_theta = raw
            .rope_theta
            .or(raw.rope_parameters.and_then(|p| p.rope_theta))
            .unwrap_or(DEFAULT_ROPE_THETA);
        let hidden_size = required(raw.hidden_size, HF, "hidden_size")?;
        let config = ModelConfig {
            arch,
            vocab_size: required(raw.vocab_size, HF, "vocab_size")?,
            hidden_size,
            intermediate_size: required(raw.intermediate_size, HF, "intermediate_size")?,
            num_layers: required(raw.num_hidden_layers, HF, "num_hidden_layers")?,
            num_attention_heads,
            num_kv_heads: raw.num_key_value_heads.unwrap_or(num_attention_heads),
            head_dim: derived_head_dim(hidden_size, num_attention_heads)?,
            qk_norm: false,
            moe: None,
            max_position_embeddings: required(
                raw.max_position_embeddings,
                HF,
                "max_position_embeddings",
            )?,
            rms_norm_eps: raw.rms_norm_eps.unwrap_or(DEFAULT_RMS_NORM_EPS) as f32,
            rope_theta: rope_theta as f32,
            tie_word_embeddings: raw.tie_word_embeddings.unwrap_or(false),
            qkv_bias,
            o_bias,
            bos_token_id: raw.bos_token_id,
            eos_token_ids: raw.eos_token_id.map(TokenIds::into_vec).unwrap_or_default(),
            qwen4: None,
        };
        config.validate()?;
        Ok(config)
    }

    /// Reads and parses a Hugging Face `config.json`.
    pub fn from_hf_file(path: &Path) -> Result<ModelConfig> {
        let json = std::fs::read_to_string(path).map_err(|e| EngineError::io("read", path, e))?;
        ModelConfig::from_hf_json(&json)
    }

    /// Builds the configuration from GGUF metadata, using the keys llama.cpp writes
    /// (`<arch>.block_count` and so on).
    ///
    /// GGUF has no key for weight tying or for attention biases; as llama.cpp does, both are
    /// read off the tensor list: the output projection is tied when `output.weight` is absent,
    /// and a projection has a bias when its bias tensor exists in the first layer.
    pub fn from_gguf(meta: &dyn GgufMetadata) -> Result<ModelConfig> {
        let arch_id = required(
            meta.meta_str("general.architecture"),
            GGUF,
            "general.architecture",
        )?;
        if arch_id == crate::qwen4::QWEN4_ARCH {
            let q = crate::qwen4::Qwen4Config::from_gguf(meta)?;
            return Ok(ModelConfig::for_qwen4(q, meta.has_tensor("output.weight")));
        }
        let arch = ModelArch::from_id(arch_id).ok_or_else(|| {
            EngineError::Unsupported(format!(
                "general.architecture `{arch_id}` (supported: llama, qwen2, qwen3, qwen3moe, qwen4exp, kimi-linear)"
            ))
        })?;
        let int = |suffix: &str| -> Result<u32> {
            let key = format!("{arch_id}.{suffix}");
            narrow(required(meta.meta_u64(&key), GGUF, &key)?, &key)
        };
        let optional_int = |key: &str| -> Result<Option<u32>> {
            meta.meta_u64(key).map(|v| narrow(v, key)).transpose()
        };
        let num_attention_heads = int("attention.head_count")?;
        let kv_key = format!("{arch_id}.attention.head_count_kv");
        let vocab_key = format!("{arch_id}.vocab_size");
        let vocab_size = match optional_int(&vocab_key)? {
            Some(n) => n,
            None => {
                let tokens = "tokenizer.ggml.tokens";
                let n = meta.meta_array_len(tokens).ok_or_else(|| {
                    EngineError::format(
                        GGUF,
                        format!("neither `{vocab_key}` nor `{tokens}` gives the vocabulary size"),
                    )
                })?;
                narrow(n as u64, tokens)?
            }
        };
        let hidden_size = int("embedding_length")?;
        // The compressed MLA key is [latent, position]. Values are obtained
        // from that same latent after attention, so no second head is needed.
        let head_dim = if arch == ModelArch::KimiLinear {
            let pattern: Vec<u64> = (1..=27).map(|i| u64::from(i % 4 == 0 || i == 27)).collect();
            if meta.meta_u64_array(&kv_key).as_ref() != Some(&pattern) {
                return Err(EngineError::Unsupported(
                    "expected Kimi Linear 48B KDA/MLA layout".into(),
                ));
            }
            for (key, expected) in [
                ("block_count", 27),
                ("embedding_length", 2304),
                ("attention.head_count", 32),
                ("kda.head_dim", 128),
                ("ssm.conv_kernel", 4),
                ("attention.kv_lora_rank", 512),
                ("attention.key_length", 576),
                ("attention.key_length_mla", 192),
                ("attention.value_length_mla", 128),
                ("leading_dense_block_count", 1),
                ("expert_shared_count", 1),
                ("expert_gating_func", 2),
                ("expert_count", 256),
                ("expert_used_count", 8),
                ("expert_feed_forward_length", 1024),
                ("feed_forward_length", 9216),
            ] {
                if int(key)? != expected {
                    return Err(EngineError::Unsupported(format!(
                        "Kimi Linear requires {key}={expected}"
                    )));
                }
            }
            576
        } else {
            match optional_int(&format!("{arch_id}.attention.key_length"))? {
                Some(k) => {
                    let v_key = format!("{arch_id}.attention.value_length");
                    if let Some(v) = optional_int(&v_key)?
                        && v != k
                    {
                        return Err(EngineError::Unsupported(format!(
                            "`{v_key}` = {v} differs from the key length {k} (value heads of \
                         another width are not implemented)"
                        )));
                    }
                    k
                }
                None => derived_head_dim(hidden_size, num_attention_heads)?,
            }
        };
        let moe = match arch {
            ModelArch::KimiLinear | ModelArch::Qwen3Moe => {
                let experts_per_token = int("expert_used_count")?;
                let inter = int("feed_forward_length")?;
                let expert_intermediate_size =
                    match optional_int(&format!("{arch_id}.expert_feed_forward_length"))? {
                        Some(n) => n,
                        // As llama.cpp does when the key is absent.
                        None => inter / experts_per_token.max(1),
                    };
                let scale_key = format!("{arch_id}.expert_weights_scale");
                let weights_scale = match meta.meta_f64(&scale_key) {
                    // llama.cpp treats 0 (and 1) as no scale.
                    None | Some(0.0) => 1.0,
                    Some(s) => s as f32,
                };
                Some(MoeConfig {
                    num_experts: int("expert_count")?,
                    experts_per_token,
                    expert_intermediate_size,
                    // llama.cpp's qwen3moe graph always renormalises.
                    normalize_weights: true,
                    weights_scale,
                })
            }
            ModelArch::Llama3 | ModelArch::Qwen25 | ModelArch::Qwen3 => None,
            ModelArch::Qwen4Exp => unreachable!("read above"),
        };
        let eps_key = format!("{arch_id}.attention.layer_norm_rms_epsilon");
        let rms_norm_eps = required(meta.meta_f64(&eps_key), GGUF, &eps_key)?;
        let theta_key = format!("{arch_id}.rope.freq_base");
        let config = ModelConfig {
            arch,
            vocab_size,
            hidden_size,
            intermediate_size: int("feed_forward_length")?,
            num_layers: int("block_count")?,
            num_attention_heads,
            num_kv_heads: if arch == ModelArch::KimiLinear {
                1
            } else {
                optional_int(&kv_key)?.unwrap_or(num_attention_heads)
            },
            head_dim,
            qk_norm: matches!(arch, ModelArch::Qwen3 | ModelArch::Qwen3Moe),
            moe,
            max_position_embeddings: int("context_length")?,
            rms_norm_eps: rms_norm_eps as f32,
            rope_theta: meta.meta_f64(&theta_key).unwrap_or(DEFAULT_ROPE_THETA) as f32,
            tie_word_embeddings: !meta.has_tensor("output.weight"),
            qkv_bias: meta.has_tensor("blk.0.attn_q.bias"),
            o_bias: meta.has_tensor("blk.0.attn_output.bias"),
            bos_token_id: optional_int("tokenizer.ggml.bos_token_id")?,
            eos_token_ids: optional_int("tokenizer.ggml.eos_token_id")?
                .into_iter()
                .collect(),
            qwen4: None,
        };
        config.validate()?;
        Ok(config)
    }

    /// The common description of a Qwen4 model, whose own settings (already checked) are `q`.
    /// `has_output` says whether the file has an output projection of its own.
    fn for_qwen4(q: crate::qwen4::Qwen4Config, has_output: bool) -> ModelConfig {
        let a = &q.attention;
        let widest_expert = q.moe.expert_ffn.iter().copied().max().unwrap_or(0);
        ModelConfig {
            arch: ModelArch::Qwen4Exp,
            vocab_size: q.vocab_size,
            hidden_size: q.hidden_size,
            intermediate_size: q.moe.shared_ffn,
            num_layers: q.num_layers,
            num_attention_heads: a.num_heads,
            num_kv_heads: a.num_kv_heads,
            head_dim: a.head_dim,
            qk_norm: true,
            moe: Some(MoeConfig {
                num_experts: q.moe.num_experts,
                experts_per_token: q.moe.experts_per_token,
                expert_intermediate_size: widest_expert,
                // llama.cpp's qwen4exp graph renormalises the chosen experts' weights.
                normalize_weights: true,
                weights_scale: q.moe.weights_scale.unwrap_or(1.0),
            }),
            max_position_embeddings: q.max_position_embeddings,
            rms_norm_eps: q.rms_norm_eps,
            rope_theta: a.rope_theta,
            tie_word_embeddings: !has_output,
            qkv_bias: false,
            o_bias: false,
            bos_token_id: q.bos_token_id,
            eos_token_ids: q.eos_token_ids.clone(),
            qwen4: Some(q),
        }
    }

    /// Bytes of one sequence's recurrent state, in `f32`: 0 for a model without one, which is
    /// every model but Qwen4 and Kimi Linear so far. A model with one needs a state slot per running sequence
    /// (`BackendOptions::state_slots`).
    pub fn recurrent_state_bytes(&self) -> u64 {
        if self.arch == ModelArch::KimiLinear {
            return 20 * 4 * 4096 * (128 + 3 * 3);
        }
        self.qwen4
            .as_ref()
            .map_or(0, crate::qwen4::Qwen4Config::recurrent_state_bytes)
    }

    /// Layers that keep keys and values: every layer, or for Qwen4 its trunk's attention layers.
    pub fn kv_layers(&self) -> u32 {
        if self.arch == ModelArch::KimiLinear {
            return 7;
        }
        match &self.qwen4 {
            Some(q) => q.trunk_mixers().1,
            None => self.num_layers,
        }
    }

    /// Width of one attention head.
    pub fn head_dim(&self) -> u32 {
        self.head_dim
    }

    /// Width of all query heads together (the attention's input to its output projection).
    pub fn q_dim(&self) -> u32 {
        self.num_attention_heads * self.head_dim
    }

    /// Checks the relations the forward pass relies on.
    pub fn validate(&self) -> Result<()> {
        let bad = |reason: String| Err(EngineError::Config(reason));
        for (name, value) in [
            ("vocab_size", self.vocab_size),
            ("hidden_size", self.hidden_size),
            ("intermediate_size", self.intermediate_size),
            ("num_layers", self.num_layers),
            ("num_attention_heads", self.num_attention_heads),
            ("num_kv_heads", self.num_kv_heads),
            ("head_dim", self.head_dim),
            ("max_position_embeddings", self.max_position_embeddings),
        ] {
            if value == 0 {
                return bad(format!("{name} must not be 0"));
            }
        }
        if u64::from(self.num_attention_heads) * u64::from(self.head_dim) > u64::from(u32::MAX) {
            return bad(format!(
                "{} heads of width {} is too wide",
                self.num_attention_heads, self.head_dim
            ));
        }
        if self.num_attention_heads % self.num_kv_heads != 0 {
            return bad(format!(
                "num_attention_heads {} is not divisible by num_kv_heads {}",
                self.num_attention_heads, self.num_kv_heads
            ));
        }
        if self.head_dim() % 2 != 0 {
            return bad(format!(
                "head dimension {} is odd; rotary embeddings need pairs",
                self.head_dim()
            ));
        }
        if !(self.rms_norm_eps.is_finite() && self.rms_norm_eps > 0.0) {
            return bad(format!(
                "rms_norm_eps {} must be positive",
                self.rms_norm_eps
            ));
        }
        if !(self.rope_theta.is_finite() && self.rope_theta > 0.0) {
            return bad(format!("rope_theta {} must be positive", self.rope_theta));
        }
        if let Some(moe) = &self.moe {
            for (name, value) in [
                ("expert count", moe.num_experts),
                ("experts per token", moe.experts_per_token),
                ("expert width", moe.expert_intermediate_size),
            ] {
                if value == 0 {
                    return bad(format!("{name} must not be 0"));
                }
            }
            if moe.experts_per_token > moe.num_experts {
                return bad(format!(
                    "{} experts per token is more than the {} experts",
                    moe.experts_per_token, moe.num_experts
                ));
            }
            if !(moe.weights_scale.is_finite() && moe.weights_scale > 0.0) {
                return bad(format!(
                    "expert weights scale {} must be positive",
                    moe.weights_scale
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{HashMap, HashSet};

    /// The dimension keys of Meta-Llama-3-8B-Instruct's `config.json`.
    const LLAMA3_8B: &str = r#"{
        "architectures": ["LlamaForCausalLM"],
        "attention_bias": false,
        "bos_token_id": 128000,
        "eos_token_id": 128009,
        "hidden_act": "silu",
        "hidden_size": 4096,
        "intermediate_size": 14336,
        "max_position_embeddings": 8192,
        "model_type": "llama",
        "num_attention_heads": 32,
        "num_hidden_layers": 32,
        "num_key_value_heads": 8,
        "rms_norm_eps": 1e-05,
        "rope_theta": 500000.0,
        "tie_word_embeddings": false,
        "torch_dtype": "bfloat16",
        "vocab_size": 128256
    }"#;

    /// The dimension keys of Qwen2.5-7B-Instruct's `config.json`.
    const QWEN25_7B: &str = r#"{
        "architectures": ["Qwen2ForCausalLM"],
        "bos_token_id": 151643,
        "eos_token_id": 151645,
        "hidden_size": 3584,
        "intermediate_size": 18944,
        "max_position_embeddings": 32768,
        "max_window_layers": 28,
        "model_type": "qwen2",
        "num_attention_heads": 28,
        "num_hidden_layers": 28,
        "num_key_value_heads": 4,
        "rms_norm_eps": 1e-06,
        "rope_theta": 1000000.0,
        "sliding_window": 131072,
        "tie_word_embeddings": false,
        "use_sliding_window": false,
        "vocab_size": 152064
    }"#;

    #[test]
    fn parses_llama3() {
        let c = ModelConfig::from_hf_json(LLAMA3_8B).unwrap();
        assert_eq!(c.arch, ModelArch::Llama3);
        assert_eq!(
            (c.vocab_size, c.hidden_size, c.intermediate_size),
            (128_256, 4096, 14_336)
        );
        assert_eq!(
            (c.num_layers, c.num_attention_heads, c.num_kv_heads),
            (32, 32, 8)
        );
        assert_eq!(c.head_dim(), 128);
        assert_eq!(c.max_position_embeddings, 8192);
        assert_eq!(c.rms_norm_eps, 1e-5);
        assert_eq!(c.rope_theta, 500_000.0);
        assert!(!c.tie_word_embeddings && !c.qkv_bias && !c.o_bias);
        assert_eq!(c.bos_token_id, Some(128_000));
        assert_eq!(c.eos_token_ids, [128_009]);
    }

    #[test]
    fn parses_qwen25() {
        let c = ModelConfig::from_hf_json(QWEN25_7B).unwrap();
        assert_eq!(c.arch, ModelArch::Qwen25);
        assert_eq!(
            (c.vocab_size, c.hidden_size, c.intermediate_size),
            (152_064, 3584, 18_944)
        );
        assert_eq!(
            (c.num_layers, c.num_attention_heads, c.num_kv_heads),
            (28, 28, 4)
        );
        assert_eq!(c.head_dim(), 128);
        assert_eq!(c.rms_norm_eps, 1e-6);
        assert_eq!(c.rope_theta, 1_000_000.0);
        assert!(c.qkv_bias && !c.o_bias);
        assert_eq!(c.eos_token_ids, [151_645]);
    }

    fn edit(base: &str, f: impl FnOnce(&mut serde_json::Map<String, serde_json::Value>)) -> String {
        let mut value: serde_json::Value = serde_json::from_str(base).unwrap();
        f(value.as_object_mut().unwrap());
        value.to_string()
    }

    #[test]
    fn optional_keys_take_the_transformers_defaults() {
        let json = edit(LLAMA3_8B, |m| {
            for key in [
                "num_key_value_heads",
                "rms_norm_eps",
                "rope_theta",
                "tie_word_embeddings",
                "attention_bias",
                "bos_token_id",
                "eos_token_id",
            ] {
                m.remove(key);
            }
        });
        let c = ModelConfig::from_hf_json(&json).unwrap();
        assert_eq!(c.num_kv_heads, 32);
        assert_eq!(c.rms_norm_eps, 1e-6);
        assert_eq!(c.rope_theta, 10_000.0);
        assert!(!c.tie_word_embeddings && !c.qkv_bias);
        assert_eq!(c.bos_token_id, None);
        assert!(c.eos_token_ids.is_empty());
    }

    #[test]
    fn reads_eos_lists_nested_rope_and_llama_bias() {
        let json = edit(LLAMA3_8B, |m| {
            m.insert(
                "eos_token_id".into(),
                serde_json::json!([128001, 128008, 128009]),
            );
            m.remove("rope_theta");
            m.insert(
                "rope_parameters".into(),
                serde_json::json!({"rope_theta": 250000.0, "rope_type": "default"}),
            );
            m.insert("attention_bias".into(), true.into());
        });
        let c = ModelConfig::from_hf_json(&json).unwrap();
        assert_eq!(c.eos_token_ids, [128_001, 128_008, 128_009]);
        assert_eq!(c.rope_theta, 250_000.0);
        assert!(c.qkv_bias && c.o_bias);
    }

    #[test]
    fn missing_required_keys_are_named() {
        for key in [
            "model_type",
            "vocab_size",
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "max_position_embeddings",
        ] {
            let json = edit(QWEN25_7B, |m| {
                m.remove(key);
            });
            match ModelConfig::from_hf_json(&json) {
                Err(EngineError::Format { format, reason }) => {
                    assert_eq!(format, "config.json");
                    assert!(reason.contains(key), "{reason}");
                }
                other => panic!("{key}: expected a format error, got {other:?}"),
            }
        }
    }

    #[test]
    fn unsupported_and_inconsistent_configs_are_refused() {
        let json = edit(LLAMA3_8B, |m| {
            m.insert("model_type".into(), "mamba".into());
        });
        assert!(matches!(
            ModelConfig::from_hf_json(&json),
            Err(EngineError::Unsupported(_))
        ));
        let json = edit(QWEN25_7B, |m| {
            m.insert("use_sliding_window".into(), true.into());
        });
        assert!(matches!(
            ModelConfig::from_hf_json(&json),
            Err(EngineError::Unsupported(_))
        ));
        assert!(matches!(
            ModelConfig::from_hf_json("{ not json"),
            Err(EngineError::Format { .. })
        ));
        let cases: [(&str, serde_json::Value); 6] = [
            ("num_attention_heads", 30.into()),
            ("num_key_value_heads", 5.into()),
            ("hidden_size", 0.into()),
            ("eos_token_id", 999_999.into()),
            ("rope_theta", (-1.0).into()),
            // 4096 / 4096 heads leaves a head dimension of 1, which is odd.
            ("num_attention_heads", 4096.into()),
        ];
        for (key, value) in cases {
            let json = edit(LLAMA3_8B, |m| {
                if key == "num_attention_heads" && value == 4096 {
                    m.insert("num_key_value_heads".into(), 4096.into());
                }
                m.insert(key.into(), value.clone());
            });
            let err = ModelConfig::from_hf_json(&json).unwrap_err();
            assert!(
                matches!(err, EngineError::Config(_)),
                "{key}={value}: {err}"
            );
        }
    }

    #[test]
    fn reads_a_config_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.json");
        std::fs::write(&path, QWEN25_7B).unwrap();
        assert_eq!(
            ModelConfig::from_hf_file(&path).unwrap(),
            ModelConfig::from_hf_json(QWEN25_7B).unwrap()
        );
        let missing = dir.path().join("absent.json");
        assert!(matches!(
            ModelConfig::from_hf_file(&missing),
            Err(EngineError::Io { op: "read", .. })
        ));
    }

    #[derive(Default)]
    struct FakeGguf {
        strings: HashMap<&'static str, &'static str>,
        ints: HashMap<&'static str, u64>,
        floats: HashMap<&'static str, f64>,
        arrays: HashMap<&'static str, usize>,
        tensors: HashSet<&'static str>,
    }

    impl GgufMetadata for FakeGguf {
        fn meta_str(&self, key: &str) -> Option<&str> {
            self.strings.get(key).copied()
        }
        fn meta_u64(&self, key: &str) -> Option<u64> {
            self.ints.get(key).copied()
        }
        fn meta_f64(&self, key: &str) -> Option<f64> {
            self.floats.get(key).copied()
        }
        fn meta_array_len(&self, key: &str) -> Option<usize> {
            self.arrays.get(key).copied()
        }
        fn has_tensor(&self, name: &str) -> bool {
            self.tensors.contains(name)
        }
    }

    fn qwen_gguf() -> FakeGguf {
        FakeGguf {
            strings: HashMap::from([("general.architecture", "qwen2")]),
            ints: HashMap::from([
                ("qwen2.block_count", 28),
                ("qwen2.embedding_length", 3584),
                ("qwen2.feed_forward_length", 18_944),
                ("qwen2.attention.head_count", 28),
                ("qwen2.attention.head_count_kv", 4),
                ("qwen2.context_length", 32_768),
                ("tokenizer.ggml.bos_token_id", 151_643),
                ("tokenizer.ggml.eos_token_id", 151_645),
            ]),
            floats: HashMap::from([
                ("qwen2.attention.layer_norm_rms_epsilon", 1e-6),
                ("qwen2.rope.freq_base", 1_000_000.0),
            ]),
            arrays: HashMap::from([("tokenizer.ggml.tokens", 152_064)]),
            tensors: HashSet::from(["output.weight", "blk.0.attn_q.bias"]),
        }
    }

    #[test]
    fn gguf_metadata_gives_the_same_config_as_config_json() {
        let from_gguf = ModelConfig::from_gguf(&qwen_gguf()).unwrap();
        let from_hf = ModelConfig::from_hf_json(QWEN25_7B).unwrap();
        assert_eq!(from_gguf, from_hf);
    }

    #[test]
    fn gguf_defaults_and_tensor_derived_fields() {
        let mut g = qwen_gguf();
        g.ints.remove("qwen2.attention.head_count_kv");
        g.floats.remove("qwen2.rope.freq_base");
        g.tensors.clear();
        g.ints.insert("qwen2.vocab_size", 1000);
        g.ints.remove("tokenizer.ggml.bos_token_id");
        g.ints.remove("tokenizer.ggml.eos_token_id");
        let c = ModelConfig::from_gguf(&g).unwrap();
        assert_eq!(c.num_kv_heads, 28);
        assert_eq!(c.rope_theta, 10_000.0);
        assert_eq!(c.vocab_size, 1000);
        assert!(c.tie_word_embeddings && !c.qkv_bias && !c.o_bias);
        assert!(c.bos_token_id.is_none() && c.eos_token_ids.is_empty());
    }

    #[test]
    fn gguf_errors() {
        let mut g = qwen_gguf();
        g.strings.insert("general.architecture", "gemma3");
        assert!(matches!(
            ModelConfig::from_gguf(&g),
            Err(EngineError::Unsupported(_))
        ));

        for key in [
            "qwen2.block_count",
            "qwen2.embedding_length",
            "qwen2.feed_forward_length",
            "qwen2.attention.head_count",
            "qwen2.context_length",
        ] {
            let mut g = qwen_gguf();
            g.ints.remove(key);
            match ModelConfig::from_gguf(&g) {
                Err(EngineError::Format {
                    format: "GGUF",
                    reason,
                }) => {
                    assert!(reason.contains(key), "{reason}")
                }
                other => panic!("{key}: expected a format error, got {other:?}"),
            }
        }

        let mut g = qwen_gguf();
        g.floats.remove("qwen2.attention.layer_norm_rms_epsilon");
        assert!(matches!(
            ModelConfig::from_gguf(&g),
            Err(EngineError::Format { .. })
        ));

        let mut g = qwen_gguf();
        g.arrays.clear();
        assert!(matches!(
            ModelConfig::from_gguf(&g),
            Err(EngineError::Format { .. })
        ));

        let mut g = qwen_gguf();
        g.ints.insert("qwen2.block_count", u64::from(u32::MAX) + 1);
        assert!(matches!(
            ModelConfig::from_gguf(&g),
            Err(EngineError::Format { .. })
        ));

        assert!(matches!(
            ModelConfig::from_gguf(&FakeGguf::default()),
            Err(EngineError::Format { .. })
        ));
    }

    /// The keys of Qwen3-8B's GGUF that matter here: heads of 128 at a width of 4096 / 32 =
    /// 128 too, so the key length is given but changes nothing; the 0.6B model has 16 heads of
    /// 128 at a width of 1024, where it does.
    fn qwen3_gguf() -> FakeGguf {
        FakeGguf {
            strings: HashMap::from([("general.architecture", "qwen3")]),
            ints: HashMap::from([
                ("qwen3.block_count", 28),
                ("qwen3.embedding_length", 1024),
                ("qwen3.feed_forward_length", 3072),
                ("qwen3.attention.head_count", 16),
                ("qwen3.attention.head_count_kv", 8),
                ("qwen3.attention.key_length", 128),
                ("qwen3.attention.value_length", 128),
                ("qwen3.context_length", 40_960),
            ]),
            floats: HashMap::from([
                ("qwen3.attention.layer_norm_rms_epsilon", 1e-6),
                ("qwen3.rope.freq_base", 1_000_000.0),
            ]),
            arrays: HashMap::from([("tokenizer.ggml.tokens", 151_936)]),
            tensors: HashSet::new(),
        }
    }

    #[test]
    fn qwen3_has_wider_heads_and_query_key_norms() {
        let c = ModelConfig::from_gguf(&qwen3_gguf()).unwrap();
        assert_eq!(c.arch, ModelArch::Qwen3);
        assert_eq!((c.head_dim(), c.q_dim(), c.hidden_size), (128, 2048, 1024));
        assert!(c.qk_norm && c.moe.is_none() && !c.qkv_bias);

        // Without the key length the width comes from the hidden size, as for Qwen 2.
        let mut g = qwen3_gguf();
        g.ints.remove("qwen3.attention.key_length");
        g.ints.remove("qwen3.attention.value_length");
        assert_eq!(ModelConfig::from_gguf(&g).unwrap().head_dim(), 64);

        // Values of another width than keys are refused, by name.
        let mut g = qwen3_gguf();
        g.ints.insert("qwen3.attention.value_length", 64);
        match ModelConfig::from_gguf(&g) {
            Err(EngineError::Unsupported(r)) => assert!(r.contains("value_length"), "{r}"),
            other => panic!("expected a refusal, got {other:?}"),
        }
        // An odd width cannot be rotated.
        let mut g = qwen3_gguf();
        g.ints.insert("qwen3.attention.key_length", 127);
        g.ints.insert("qwen3.attention.value_length", 127);
        assert!(matches!(
            ModelConfig::from_gguf(&g),
            Err(EngineError::Config(_))
        ));
        // The older families keep no query or key norms.
        assert!(!ModelConfig::from_gguf(&qwen_gguf()).unwrap().qk_norm);
    }

    fn qwen3moe_gguf() -> FakeGguf {
        let mut g = qwen3_gguf();
        g.strings.insert("general.architecture", "qwen3moe");
        g.ints = g
            .ints
            .into_iter()
            .map(|(k, v)| {
                let k: &'static str = Box::leak(k.replace("qwen3.", "qwen3moe.").into_boxed_str());
                (k, v)
            })
            .collect();
        g.floats = g
            .floats
            .into_iter()
            .map(|(k, v)| {
                let k: &'static str = Box::leak(k.replace("qwen3.", "qwen3moe.").into_boxed_str());
                (k, v)
            })
            .collect();
        g.ints.insert("qwen3moe.expert_count", 128);
        g.ints.insert("qwen3moe.expert_used_count", 8);
        g.ints.insert("qwen3moe.expert_feed_forward_length", 768);
        g
    }

    #[test]
    fn qwen3moe_reads_its_experts() {
        let c = ModelConfig::from_gguf(&qwen3moe_gguf()).unwrap();
        assert_eq!(c.arch, ModelArch::Qwen3Moe);
        assert!(c.qk_norm);
        assert_eq!(
            c.moe,
            Some(MoeConfig {
                num_experts: 128,
                experts_per_token: 8,
                expert_intermediate_size: 768,
                normalize_weights: true,
                weights_scale: 1.0,
            })
        );

        // No expert width: llama.cpp's fallback, the feed-forward width over the experts used.
        let mut g = qwen3moe_gguf();
        g.ints.remove("qwen3moe.expert_feed_forward_length");
        assert_eq!(
            ModelConfig::from_gguf(&g)
                .unwrap()
                .moe
                .unwrap()
                .expert_intermediate_size,
            3072 / 8
        );
        // A scale of 0 means none, as in llama.cpp; another is kept.
        for (scale, kept) in [(0.0, 1.0), (2.5, 2.5)] {
            let mut g = qwen3moe_gguf();
            g.floats.insert("qwen3moe.expert_weights_scale", scale);
            assert_eq!(
                ModelConfig::from_gguf(&g)
                    .unwrap()
                    .moe
                    .unwrap()
                    .weights_scale,
                kept
            );
        }
        // The counts are required and must make sense.
        for key in ["qwen3moe.expert_count", "qwen3moe.expert_used_count"] {
            let mut g = qwen3moe_gguf();
            g.ints.remove(key);
            match ModelConfig::from_gguf(&g) {
                Err(EngineError::Format { reason, .. }) => {
                    assert!(reason.contains(key), "{reason}")
                }
                other => panic!("{key}: expected a format error, got {other:?}"),
            }
        }
        for (key, value) in [
            ("qwen3moe.expert_used_count", 129),
            ("qwen3moe.expert_used_count", 0),
            ("qwen3moe.expert_count", 0),
            ("qwen3moe.expert_feed_forward_length", 0),
        ] {
            let mut g = qwen3moe_gguf();
            g.ints.insert(key, value);
            assert!(
                matches!(ModelConfig::from_gguf(&g), Err(EngineError::Config(_))),
                "{key} = {value}"
            );
        }
        let mut g = qwen3moe_gguf();
        g.floats.insert("qwen3moe.expert_weights_scale", -1.0);
        assert!(matches!(
            ModelConfig::from_gguf(&g),
            Err(EngineError::Config(_))
        ));
    }

    #[test]
    fn qwen3_families_are_gguf_only() {
        for family in ["qwen3", "qwen3moe"] {
            let json = edit(QWEN25_7B, |m| {
                m.insert("model_type".into(), family.into());
            });
            match ModelConfig::from_hf_json(&json) {
                Err(EngineError::Unsupported(r)) => assert!(r.contains("GGUF"), "{r}"),
                other => panic!("{family}: expected a refusal, got {other:?}"),
            }
        }
    }
}
