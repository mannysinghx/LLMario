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
//! | [`qwen4`] | `qwen4exp` | gated delta net or gated attention, then experts with a shared expert, four hyper-connection streams; n-gram embeddings in one layer |

use crate::model::{
    AttentionBlock, Connect, DeltaNetBlock, FeedForward, Head, HyperMix, IndexerBlock, Inject,
    Layer, Mixer, MoeBlock, Pair, PleBlock, Residual, SharedExpert, Source, SwiGluBlock, matrices,
    matrix, missing, values, vector,
};
use engine_core::{EngineError, ModelConfig, Qwen4Mixer, Result};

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
            output_gate: false,
            rope_dims: head_dim,
            scale: 1.0 / (head_dim as f32).sqrt(),
            indexer: None,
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
                    shared: None,
                })
            }
        };
        layers.push(Layer {
            ple: None,
            mixer_in,
            mixer,
            ffn_in,
            ffn,
        });
    }
    Ok((layers, Residual::Single))
}

/// The experts of a layer, from llama.cpp's three 3-D tensors.
fn experts(
    source: &Source,
    i: u32,
    count: usize,
    width: usize,
    hidden: usize,
) -> Result<Vec<SwiGluBlock>> {
    let n = |s: &str| format!("blk.{i}.{s}.weight");
    if source.tensor(&n("ffn_gate_up_exps")).is_some() {
        return Err(EngineError::Unsupported(format!(
            "`{}` (the experts' gate and up matrices in one tensor) is not implemented; the \
             engine reads `ffn_gate_exps` and `ffn_up_exps`",
            n("ffn_gate_up_exps")
        )));
    }
    let gates = matrices(source, &n("ffn_gate_exps"), count, width, hidden)?;
    let ups = matrices(source, &n("ffn_up_exps"), count, width, hidden)?;
    let downs = matrices(source, &n("ffn_down_exps"), count, hidden, width)?;
    Ok(gates
        .into_iter()
        .zip(ups)
        .zip(downs)
        .map(|((gate, up), down)| SwiGluBlock { gate, up, down })
        .collect())
}

/// `joined` (`a + b` rows), or else `first` (`a` rows) and `second` (`b` rows), as llama.cpp's
/// `create_merged` reads them.
fn pair(
    source: &Source,
    (joined, first, second): (&str, &str, &str),
    (a, b): (usize, usize),
    cols: usize,
) -> Result<Pair> {
    if source.tensor(joined).is_some() {
        return Ok(Pair::Joined(matrix(source, joined, a + b, cols)?));
    }
    if source.tensor(first).is_none() {
        return Err(EngineError::format(
            source.format(),
            format!("neither `{joined}` nor `{first}` and `{second}` is in the model"),
        ));
    }
    Ok(Pair::Split(
        matrix(source, first, a, cols)?,
        matrix(source, second, b, cols)?,
    ))
}

/// A hyper-connection mix named `{prefix}_norm`, `{prefix}_down`, `{prefix}_up` and, unless it
/// is the head, `{prefix}_down_inject` (or `{prefix}_inject` beside `{prefix}_down`).
fn hyper_mix(
    source: &Source,
    prefix: &str,
    (streams, hidden, rank): (usize, usize, usize),
    head: bool,
) -> Result<HyperMix> {
    let w = |s: &str| format!("{prefix}_{s}.weight");
    let wide = streams * hidden;
    // llama.cpp reads the norm as [n_embd, hc] and lets it be stored flat.
    let norm = values(source, &w("norm"), &[&[wide], &[streams, hidden]])?;
    let up = matrix(source, &w("up"), wide, rank)?;
    let (down, inject) = if head {
        (matrix(source, &w("down"), rank, wide)?, Inject::None)
    } else {
        match pair(
            source,
            (&w("down_inject"), &w("down"), &w("inject")),
            (rank, streams),
            wide,
        )? {
            Pair::Joined(m) => (m, Inject::InDown),
            Pair::Split(down, inject) => (down, Inject::Separate(inject)),
        }
    };
    Ok(HyperMix {
        norm,
        down,
        up,
        rank,
        inject,
    })
}

/// Qwen4 (`qwen4exp`, llama.cpp b13132 `src/models/qwen4exp.cpp`): every trunk layer is a
/// gated delta net or gated attention, then a mixture of experts with a shared expert, each
/// read through a hyper-connection mix of four residual streams; one delta-net layer first adds
/// the n-gram embeddings; the head is a mix with no norm after it. The next-token-prediction
/// layers after the trunk are not read. Attention layers keep their keys and values in cache
/// layers 0, 1, ... in order, and delta-net layers their states likewise.
///
/// An attention layer with a compress ratio above 0 also reads its sparse-attention indexer
/// (`indexer.{q_proj,k_proj,q_norm,k_norm}`), whose keys go to indexed layers 0, 1, ... of the
/// KV block in order.
pub(crate) fn qwen4(source: &Source, config: &ModelConfig) -> Result<(Vec<Layer>, Residual, Head)> {
    let q = config.qwen4.as_ref().ok_or_else(|| {
        EngineError::Config("the Qwen4 recipe needs Qwen4's configuration".to_owned())
    })?;
    if !matches!(source, Source::Gguf(_)) {
        return Err(EngineError::Unsupported(
            "Qwen4 is read from GGUF files only".to_owned(),
        ));
    }
    let hidden = q.hidden_size as usize;
    let streams = q.hc_streams as usize;
    let rank = q.hc_low_rank as usize;
    let hc = (streams, hidden, rank);
    let wide = streams * hidden;
    let a = &q.attention;
    let head_dim = a.head_dim as usize;
    let q_dim = (a.num_heads * a.head_dim) as usize;
    let kv_dim = (a.num_kv_heads * a.head_dim) as usize;
    let d = &q.delta_net;
    let (nk, nv, dh) = (
        d.num_k_heads as usize,
        d.num_v_heads as usize,
        d.head_dim as usize,
    );
    let channels = 2 * nk * dh + nv * dh;
    let value_dim = nv * dh;
    let kernel = d.conv_kernel as usize;

    let ple = match &q.ple {
        None => None,
        Some(p) => {
            let emb = (p.num_heads() * p.head_dim) as usize;
            if emb != hidden {
                return Err(EngineError::Config(format!(
                    "PLE: {} heads of {} make embeddings {emb} wide; the model's are {hidden}",
                    p.num_heads(),
                    p.head_dim
                )));
            }
            let name = "per_layer_token_embd.weight";
            let t = source.tensor(name).ok_or_else(|| missing(source, name))?;
            let rows = t.shape.first().copied().unwrap_or(0);
            if rows < p.min_rows() {
                return Err(EngineError::format(
                    source.format(),
                    format!(
                        "`{name}` has {rows} rows; the hash settings need at least {}",
                        p.min_rows()
                    ),
                ));
            }
            let table = matrix(source, name, rows as usize, p.head_dim as usize)?;
            let scale_name = "per_layer_token_embd.scale";
            let table_scale = match source.tensor(scale_name) {
                Some(_) => vector(source, scale_name, 1)?[0],
                None => 1.0,
            };
            Some((p.layer, p.conv_kernel as usize, table, table_scale))
        }
    };

    let mut layers = Vec::with_capacity(q.num_layers as usize);
    let (mut kv_layer, mut state, mut index_layer) = (0u32, 0u32, 0u32);
    for i in 0..q.num_layers {
        let w = |s: &str| format!("blk.{i}.{s}.weight");
        let mixer = match q.layers[i as usize] {
            Qwen4Mixer::DeltaNet => {
                let block = DeltaNetBlock {
                    qkvz: pair(
                        source,
                        (&w("attn_qkv_gate"), &w("attn_qkv"), &w("attn_gate")),
                        (channels, value_dim),
                        hidden,
                    )?,
                    beta_alpha: pair(
                        source,
                        (&w("ssm_beta_alpha"), &w("ssm_beta"), &w("ssm_alpha")),
                        (nv, nv),
                        hidden,
                    )?,
                    conv: values(source, &w("ssm_conv1d"), &[&[channels, kernel]])?,
                    dt_bias: vector(source, &format!("blk.{i}.ssm_dt.bias"), nv)?,
                    a: vector(source, &format!("blk.{i}.ssm_a"), nv)?,
                    norm: vector(source, &w("ssm_norm"), dh)?,
                    out: matrix(source, &w("ssm_out"), hidden, value_dim)?,
                    state,
                };
                state += 1;
                Mixer::DeltaNet(block)
            }
            Qwen4Mixer::Attention { compress_ratio } => {
                if source.tensor(&w("attn_qkv")).is_some() {
                    return Err(EngineError::Unsupported(format!(
                        "`{}` (an attention layer's queries, keys and values in one tensor) is \
                         not implemented; the engine reads `attn_q`, `attn_k` and `attn_v`",
                        w("attn_qkv")
                    )));
                }
                let block = AttentionBlock {
                    q: matrix(source, &w("attn_q"), 2 * q_dim, hidden)?,
                    k: matrix(source, &w("attn_k"), kv_dim, hidden)?,
                    v: matrix(source, &w("attn_v"), kv_dim, hidden)?,
                    o: matrix(source, &w("attn_output"), hidden, q_dim)?,
                    q_bias: None,
                    k_bias: None,
                    v_bias: None,
                    o_bias: None,
                    q_norm: Some(vector(source, &w("attn_q_norm"), head_dim)?),
                    k_norm: Some(vector(source, &w("attn_k_norm"), head_dim)?),
                    kv_layer,
                    output_gate: true,
                    rope_dims: a.rope_dims as usize,
                    scale: a.scale.unwrap_or(1.0 / (head_dim as f32).sqrt()),
                    indexer: if compress_ratio > 0 {
                        let x = &q.indexer;
                        let (heads, dim) = (x.num_heads as usize, x.head_dim as usize);
                        let block = IndexerBlock {
                            q: matrix(source, &w("indexer.q_proj"), heads * dim, hidden)?,
                            k: matrix(source, &w("indexer.k_proj"), dim, hidden)?,
                            q_norm: vector(source, &w("indexer.q_norm"), dim)?,
                            k_norm: vector(source, &w("indexer.k_norm"), dim)?,
                            heads,
                            head_dim: dim,
                            top_k: x.top_k as usize,
                            pool: compress_ratio as usize,
                            index_layer,
                        };
                        index_layer += 1;
                        Some(block)
                    } else {
                        None
                    },
                };
                kv_layer += 1;
                Mixer::Attention(block)
            }
        };

        let count = q.moe.num_experts as usize;
        let width = q.moe.expert_ffn[i as usize] as usize;
        let shared_width = q.moe.shared_ffn as usize;
        let ffn = FeedForward::Moe(MoeBlock {
            router: matrix(source, &w("ffn_gate_inp"), count, hidden)?,
            experts: experts(source, i, count, width, hidden)?,
            experts_per_token: q.moe.experts_per_token as usize,
            normalize_weights: true,
            weights_scale: q.moe.weights_scale.unwrap_or(1.0),
            shared: Some(SharedExpert {
                ffn: SwiGluBlock {
                    gate: matrix(source, &w("ffn_gate_shexp"), shared_width, hidden)?,
                    up: matrix(source, &w("ffn_up_shexp"), shared_width, hidden)?,
                    down: matrix(source, &w("ffn_down_shexp"), hidden, shared_width)?,
                },
                gate: vector(source, &w("ffn_gate_inp_shexp"), hidden)?,
            }),
        });

        let ple_block = match &ple {
            Some((layer, kernel, table, table_scale)) if *layer == i => Some(PleBlock {
                table: *table,
                table_scale: *table_scale,
                key: matrix(source, &w("ple_key"), wide, hidden)?,
                value: matrix(source, &w("ple_value"), hidden, hidden)?,
                norm_key: values(source, &w("ple_norm_key"), &[&[wide], &[streams, hidden]])?,
                norm_query: values(source, &w("ple_norm_query"), &[&[wide], &[streams, hidden]])?,
                norm_conv: values(source, &w("ple_norm_conv"), &[&[wide], &[streams, hidden]])?,
                conv: values(
                    source,
                    &w("ple_conv1d"),
                    &[&[wide, *kernel], &[wide, 1, *kernel]],
                )?,
            }),
            _ => None,
        };

        layers.push(Layer {
            ple: ple_block,
            mixer_in: Connect::Hyper(hyper_mix(source, &format!("blk.{i}.hc_attn"), hc, false)?),
            mixer,
            ffn_in: Connect::Hyper(hyper_mix(source, &format!("blk.{i}.hc_ffn"), hc, false)?),
            ffn,
        });
    }
    let head = Head::Hyper(hyper_mix(source, "output_hc", hc, true)?);
    Ok((layers, Residual::Hyper { streams }, head))
}

/// Kimi Linear 48B-A3B: three KDA layers per MLA, ending in an extra MLA.
pub(crate) fn kimi(source: &Source, cfg: &ModelConfig) -> Result<(Vec<Layer>, Residual, Head)> {
    use crate::model::{Kimi, KimiAttention};
    let moe = cfg
        .moe
        .as_ref()
        .ok_or_else(|| EngineError::Config("Kimi needs expert metadata".into()))?;
    let mut layers = Vec::new();
    let (mut recurrent, mut kv) = (0, 0);
    let hidden = 2304;
    for i in 0..27 {
        let n = |s: &str| format!("blk.{i}.{s}.weight");
        let m = |s: &str, r, c| matrix(source, &n(s), r, c);
        let norm = |s: &str| vector(source, &n(s), hidden).map(Connect::Norm);
        let attention = if (i + 1) % 4 == 0 || i == 26 {
            kv += 1;
            KimiAttention::Mla {
                index: kv - 1,
                q: m("attn_q", 6144, hidden)?,
                kv: m("attn_kv_a_mqa", 576, hidden)?,
                norm: vector(source, &n("attn_kv_a_norm"), 512)?,
                key: matrices(source, &n("attn_k_b"), 32, 512, 128)?,
                value: matrices(source, &n("attn_v_b"), 32, 128, 512)?,
            }
        } else {
            recurrent += 1;
            let conv = |s: &str| values(source, &n(s), &[&[4096, 1, 4], &[4096, 4]]);
            KimiAttention::Kda {
                index: recurrent - 1,
                qkv: [
                    m("attn_q", 4096, hidden)?,
                    m("attn_k", 4096, hidden)?,
                    m("attn_v", 4096, hidden)?,
                ],
                conv: [
                    conv("ssm_conv1d_q")?,
                    conv("ssm_conv1d_k")?,
                    conv("ssm_conv1d_v")?,
                ],
                f: [m("ssm_f_a", 128, hidden)?, m("ssm_f_b", 4096, 128)?],
                g: [m("ssm_g_a", 128, hidden)?, m("ssm_g_b", 4096, 128)?],
                beta: m("ssm_beta", 32, hidden)?,
                a: values(source, &format!("blk.{i}.ssm_a"), &[&[32, 1], &[32]])?,
                dt: vector(source, &format!("blk.{i}.ssm_dt.bias"), 4096)?,
                norm: vector(source, &n("ssm_norm"), 128)?,
            }
        };
        let (ffn, bias) = if i == 0 {
            (
                FeedForward::SwiGlu(SwiGluBlock {
                    gate: m("ffn_gate", 9216, hidden)?,
                    up: m("ffn_up", 9216, hidden)?,
                    down: m("ffn_down", hidden, 9216)?,
                }),
                vec![],
            )
        } else {
            (
                FeedForward::Moe(MoeBlock {
                    router: m("ffn_gate_inp", 256, hidden)?,
                    experts: experts(source, i, 256, 1024, hidden)?,
                    experts_per_token: 8,
                    normalize_weights: true,
                    weights_scale: moe.weights_scale,
                    shared: Some(SharedExpert {
                        gate: vec![],
                        ffn: SwiGluBlock {
                            gate: m("ffn_gate_shexp", 1024, hidden)?,
                            up: m("ffn_up_shexp", 1024, hidden)?,
                            down: m("ffn_down_shexp", hidden, 1024)?,
                        },
                    }),
                }),
                vector(source, &format!("blk.{i}.exp_probs_b.bias"), 256)?,
            )
        };
        layers.push(Layer {
            ple: None,
            mixer_in: norm("attn_norm")?,
            ffn_in: norm("ffn_norm")?,
            ffn,
            mixer: Mixer::Kimi(Box::new(Kimi {
                attention,
                out: m("attn_output", hidden, 4096)?,
                bias,
            })),
        });
    }
    Ok((
        layers,
        Residual::Single,
        Head::Norm(vector(source, "output_norm.weight", hidden)?),
    ))
}
