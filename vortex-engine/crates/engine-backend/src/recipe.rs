//! Recipes: which blocks an architecture's layers are made of, and where their tensors are.
//!
//! A recipe turns a weight file and its configuration into the list of [`Layer`]s the backends
//! run. Each finds its tensors by name, checks every shape against the configuration, and says
//! by name what is missing or wrong.
//!
//! | recipe | architectures | layer |
//! |---|---|---|
//! | [`dense`] | `llama`, `qwen2` | attention, then SwiGLU, one residual stream |

use crate::model::{
    AttentionBlock, FeedForward, Layer, Mixer, Residual, Source, SwiGluBlock, matrix, vector,
};
use engine_core::{ModelConfig, Result};

/// The tensor names of one layer in a source's naming scheme.
struct LayerNames {
    attn_norm: String,
    q: String,
    k: String,
    v: String,
    o: String,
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
            ffn_norm: n("post_attention_layernorm"),
            gate: n("mlp.gate_proj"),
            up: n("mlp.up_proj"),
            down: n("mlp.down_proj"),
        }
    }
}

/// The dense transformer of Llama and Qwen 2: every layer is grouped-query attention (biases on
/// the query, key and value projections where `qkv_bias`, on the output where `o_bias`) and a
/// SwiGLU feed-forward, each after its own RMS norm, around one residual stream.
pub(crate) fn dense(source: &Source, config: &ModelConfig) -> Result<(Vec<Layer>, Residual)> {
    let gguf = matches!(source, Source::Gguf(_));
    let hidden = config.hidden_size as usize;
    let inter = config.intermediate_size as usize;
    let kv_dim = (config.num_kv_heads * config.head_dim()) as usize;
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
        let mixer = Mixer::Attention(AttentionBlock {
            norm: vector(source, &w(&names.attn_norm), hidden)?,
            q: matrix(source, &w(&names.q), hidden, hidden)?,
            k: matrix(source, &w(&names.k), kv_dim, hidden)?,
            v: matrix(source, &w(&names.v), kv_dim, hidden)?,
            o: matrix(source, &w(&names.o), hidden, hidden)?,
            q_bias: bias(&names.q, hidden, config.qkv_bias)?,
            k_bias: bias(&names.k, kv_dim, config.qkv_bias)?,
            v_bias: bias(&names.v, kv_dim, config.qkv_bias)?,
            o_bias: bias(&names.o, hidden, config.o_bias)?,
            kv_layer: i,
        });
        let ffn = FeedForward::SwiGlu(SwiGluBlock {
            norm: vector(source, &w(&names.ffn_norm), hidden)?,
            gate: matrix(source, &w(&names.gate), inter, hidden)?,
            up: matrix(source, &w(&names.up), inter, hidden)?,
            down: matrix(source, &w(&names.down), hidden, inter)?,
        });
        layers.push(Layer { mixer, ffn });
    }
    Ok((layers, Residual::Single))
}
