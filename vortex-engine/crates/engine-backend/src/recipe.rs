//! Recipes: which blocks an architecture's layers are made of, and where their tensors are.
//!
//! A recipe turns a weight file and its configuration into the list of [`Layer`]s the backends
//! run. Each finds its tensors by name, checks every shape against the configuration, and says
//! by name what is missing or wrong.
//!
//! | recipe | architectures | layer |
//! |---|---|---|
//! | [`transformer`] | `llama`, `qwen2`, `qwen3` | attention, then SwiGLU, one residual stream |
//! | [`transformer`] | `qwen3moe` | attention, then a mixture of SwiGLU experts |

use crate::model::{
    AttentionBlock, Connect, FeedForward, Layer, Mixer, MoeBlock, Residual, Source, SwiGluBlock,
    matrices, matrix, vector,
};
use engine_core::{EngineError, ModelConfig, Result};

/// The tensor names of one layer in a source's naming scheme.
struct LayerNames {
    attn_norm: String,
    q: String,
    k: String,
    v: String,
    o: String,
    q_norm: String,
    k_norm: String,
    ffn_norm: String,
    gate: String,
    up: String,
    down: String,
}

impl LayerNames {
    fn gguf(i: u32) -> LayerNames {
        let n = |s: &str| format!("blk.{i}.{s}");
        LayerNames {
            attn_norm: n("attn_norm"),
            q: n("attn_q"),
            k: n("attn_k"),
            v: n("attn_v"),
            o: n("attn_output"),
            q_norm: n("attn_q_norm"),
            k_norm: n("attn_k_norm"),
            ffn_norm: n("ffn_norm"),
            gate: n("ffn_gate"),
            up: n("ffn_up"),
            down: n("ffn_down"),
        }
    }

    fn hf(i: u32) -> LayerNames {
        let n = |s: &str| format!("model.layers.{i}.{s}");
        LayerNames {
            attn_norm: n("input_layernorm"),
            q: n("self_attn.q_proj"),
            k: n("self_attn.k_proj"),
            v: n("self_attn.v_proj"),
            o: n("self_attn.o_proj"),
            q_norm: n("self_attn.q_norm"),
            k_norm: n("self_attn.k_norm"),
            ffn_norm: n("post_attention_layernorm"),
            gate: n("mlp.gate_proj"),
            up: n("mlp.up_proj"),
            down: n("mlp.down_proj"),
        }
    }
}

/// The transformer of Llama, Qwen 2 and Qwen 3: every layer is grouped-query attention (biases
/// on the query, key and value projections where `qkv_bias`, on the output where `o_bias`;
/// query and key head norms where `qk_norm`) and a feed-forward (SwiGLU, or a mixture of
/// SwiGLU experts where the configuration has `moe`), each fed through its own RMS norm, around
/// one residual stream.
pub(crate) fn transformer(source: &Source, config: &ModelConfig) -> Result<(Vec<Layer>, Residual)> {
    let gguf = matches!(source, Source::Gguf(_));
    let hidden = config.hidden_size as usize;
    let inter = config.intermediate_size as usize;
    let head_dim = config.head_dim() as usize;
    let q_dim = config.q_dim() as usize;
    let kv_dim = (config.num_kv_heads * config.head_dim()) as usize;
    if config.moe.is_some() && !gguf {
        return Err(EngineError::Unsupported(
            "mixture-of-experts models are read from GGUF files only so far".to_owned(),
        ));
    }
    let mut layers = Vec::with_capacity(config.num_layers as usize);
    for i in 0..config.num_layers {
        let names = if gguf {
            LayerNames::gguf(i)
        } else {
            LayerNames::hf(i)
        };
        let w = |name: &str| format!("{name}.weight");
        let bias = |name: &str, len: usize, wanted: bool| -> Result<Option<Vec<f32>>> {
            if wanted {
                vector(source, &format!("{name}.bias"), len).map(Some)
            } else {
                Ok(None)
            }
        };
        let mixer_in = Connect::Norm(vector(source, &w(&names.attn_norm), hidden)?);
        let head_norm = |name: &str| -> Result<Option<Vec<f32>>> {
            if config.qk_norm {
                vector(source, &w(name), head_dim).map(Some)
            } else {
                Ok(None)
            }
        };
        let mixer = Mixer::Attention(AttentionBlock {
            q: matrix(source, &w(&names.q), q_dim, hidden)?,
            k: matrix(source, &w(&names.k), kv_dim, hidden)?,
            v: matrix(source, &w(&names.v), kv_dim, hidden)?,
            o: matrix(source, &w(&names.o), hidden, q_dim)?,
            q_bias: bias(&names.q, q_dim, config.qkv_bias)?,
            k_bias: bias(&names.k, kv_dim, config.qkv_bias)?,
            v_bias: bias(&names.v, kv_dim, config.qkv_bias)?,
            o_bias: bias(&names.o, hidden, config.o_bias)?,
            q_norm: head_norm(&names.q_norm)?,
            k_norm: head_norm(&names.k_norm)?,
            kv_layer: i,
        });
        let ffn_in = Connect::Norm(vector(source, &w(&names.ffn_norm), hidden)?);
        let ffn = match &config.moe {
            None => FeedForward::SwiGlu(SwiGluBlock {
                gate: matrix(source, &w(&names.gate), inter, hidden)?,
                up: matrix(source, &w(&names.up), inter, hidden)?,
                down: matrix(source, &w(&names.down), hidden, inter)?,
            }),
            Some(moe) => {
                // llama.cpp's names; the experts of a layer are one 3-D tensor per matrix.
                let n = |s: &str| format!("blk.{i}.{s}.weight");
                let (count, width) = (
                    moe.num_experts as usize,
                    moe.expert_intermediate_size as usize,
                );
                let gates = matrices(source, &n("ffn_gate_exps"), count, width, hidden)?;
                let ups = matrices(source, &n("ffn_up_exps"), count, width, hidden)?;
                let downs = matrices(source, &n("ffn_down_exps"), count, hidden, width)?;
                FeedForward::Moe(MoeBlock {
                    router: matrix(source, &n("ffn_gate_inp"), count, hidden)?,
                    experts: gates
                        .into_iter()
                        .zip(ups)
                        .zip(downs)
                        .map(|((gate, up), down)| SwiGluBlock { gate, up, down })
                        .collect(),
                    experts_per_token: moe.experts_per_token as usize,
                    normalize_weights: moe.normalize_weights,
                    weights_scale: moe.weights_scale,
                })
            }
        };
        layers.push(Layer {
            mixer_in,
            mixer,
            ffn_in,
            ffn,
        });
    }
    Ok((layers, Residual::Single))
}
