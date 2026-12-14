//! A tiny random Qwen4 model (`qwen4exp`) as a GGUF file that both the engine and llama.cpp
//! b13132 load: four trunk layers (delta net, delta net with the n-gram embeddings, delta net,
//! indexed attention), experts with a shared expert in every layer, four hyper-connection
//! streams. Every tensor is f32.
//!
//! [`Qwen4Spec::joined`] writes the converters' combined tensors (`hc_*_down_inject`,
//! `attn_qkv_gate`, `ssm_beta_alpha`), flat norm weights and a table scale;
//! [`Qwen4Spec::split`] the separate ones, two-dimensional norm weights and no scale.

use super::Rng;
use engine_backend::ModelWeights;
use std::path::PathBuf;
use tempfile::TempDir;

/// The sizes of the tiny model, fixed: the two layouts differ in how tensors are stored only.
pub const VOCAB: u32 = 128;
pub const HIDDEN: usize = 64;
pub const LAYERS: usize = 4;
pub const STREAMS: usize = 4;
pub const RANK: usize = 8;
pub const HEADS: usize = 4;
pub const KV_HEADS: usize = 2;
pub const HEAD_DIM: usize = 32;
pub const ROPE_DIMS: usize = 16;
pub const SECTIONS: [u32; 4] = [3, 3, 2, 0];
pub const IDX_HEADS: usize = 2;
/// The indexer heads of [`Qwen4Spec::sparse`]: with more heads a group's score is less often
/// exactly 0, so fewer choices are ties.
pub const SPARSE_IDX_HEADS: usize = 8;
pub const IDX_DIM: usize = 16;
/// The indexer's budget: up to `TOP_K + POOL - 1` positions, attention is dense.
pub const TOP_K: u32 = 128;
/// The budget of [`Qwen4Spec::sparse`]: its attention is sparse from position 19 on.
pub const SPARSE_TOP_K: u32 = 16;
pub const POOL: u32 = 4;
pub const K_HEADS: usize = 2;
pub const V_HEADS: usize = 4;
pub const SSM_DIM: usize = 16;
pub const CONV: usize = 4;
pub const EXPERTS: usize = 8;
pub const PER_TOKEN: u32 = 2;
pub const EXPERT_WIDTH: usize = 16;
pub const SHARED_WIDTH: usize = 24;
pub const PLE_LAYER: u32 = 1;
pub const NGRAM: usize = 3;
pub const PER_NGRAM: usize = 2;
pub const PLE_DIM: usize = 16;
pub const PLE_CONV: usize = 4;
/// The PLE hash's end-of-sequence token: one the tests put into their prompts.
pub const PLE_EOS: u32 = 7;
pub const MULTIPLIERS: [u64; 3] = [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071];
pub const PLE_VOCAB: [u64; 4] = [37, 41, 43, 47];
pub const EPS: f32 = 1e-6;

/// How the tiny model's tensors are laid out.
#[derive(Debug, Clone, Copy)]
pub struct Qwen4Spec {
    /// Combined tensors, flat norms and a table scale; else separate tensors and 2-D norms.
    pub joined: bool,
    pub seed: u64,
    /// The indexer's budget (`attention.indexer.top_k`).
    pub top_k: u32,
    /// The attention layer has a compress ratio of [`POOL`]; else 0, and its attention is dense
    /// (the indexer's tensors are still written, and not read).
    pub indexed: bool,
    /// The indexer's query heads.
    pub idx_heads: usize,
    /// The indexer's key matrix is zero: every group scores the same, so past the budget the
    /// tie rule (the earlier group wins) chooses.
    pub flat_index: bool,
}

impl Qwen4Spec {
    pub fn joined() -> Qwen4Spec {
        Qwen4Spec {
            joined: true,
            seed: 41,
            top_k: TOP_K,
            indexed: true,
            idx_heads: IDX_HEADS,
            flat_index: false,
        }
    }

    pub fn split() -> Qwen4Spec {
        Qwen4Spec {
            joined: false,
            seed: 43,
            top_k: TOP_K,
            indexed: true,
            idx_heads: IDX_HEADS,
            flat_index: false,
        }
    }

    /// Separate tensors, and a budget of [`SPARSE_TOP_K`] so that attention is sparse in short
    /// prompts.
    pub fn sparse() -> Qwen4Spec {
        Qwen4Spec {
            joined: false,
            seed: 47,
            top_k: SPARSE_TOP_K,
            indexed: true,
            idx_heads: SPARSE_IDX_HEADS,
            flat_index: false,
        }
    }

    /// [`Qwen4Spec::sparse`] with every group scoring the same.
    pub fn flat_index(self) -> Qwen4Spec {
        Qwen4Spec {
            flat_index: true,
            ..self
        }
    }

    /// The same weights with dense attention.
    pub fn dense(self) -> Qwen4Spec {
        Qwen4Spec {
            indexed: false,
            ..self
        }
    }
}

/// The model file in a temporary directory, deleted with this value.
pub struct Qwen4Model {
    pub spec: Qwen4Spec,
    pub path: PathBuf,
    _dir: TempDir,
}

impl Qwen4Model {
    pub fn open(&self) -> ModelWeights {
        ModelWeights::open(&self.path).expect("open the tiny Qwen4 model")
    }
}

enum Value {
    U32(u32),
    F32(f32),
    Str(String),
    U32s(Vec<u32>),
    U64s(Vec<u64>),
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn put_value(out: &mut Vec<u8>, v: &Value) {
    // GGUF value types: 4 u32, 6 f32, 8 string, 9 array, 10 u64.
    let u32s = |out: &mut Vec<u8>, t: u32| out.extend_from_slice(&t.to_le_bytes());
    match v {
        Value::U32(x) => {
            u32s(out, 4);
            out.extend_from_slice(&x.to_le_bytes());
        }
        Value::F32(x) => {
            u32s(out, 6);
            out.extend_from_slice(&x.to_le_bytes());
        }
        Value::Str(s) => {
            u32s(out, 8);
            put_str(out, s);
        }
        Value::U32s(xs) => {
            u32s(out, 9);
            u32s(out, 4);
            out.extend_from_slice(&(xs.len() as u64).to_le_bytes());
            xs.iter()
                .for_each(|x| out.extend_from_slice(&x.to_le_bytes()));
        }
        Value::U64s(xs) => {
            u32s(out, 9);
            u32s(out, 10);
            out.extend_from_slice(&(xs.len() as u64).to_le_bytes());
            xs.iter()
                .for_each(|x| out.extend_from_slice(&x.to_le_bytes()));
        }
    }
}

/// The tensors, in order: name, shape (outermost first, as the engine lists it) and values.
struct Tensors {
    list: Vec<(String, Vec<usize>, Vec<f32>)>,
    rng: Rng,
}

impl Tensors {
    /// Uniform in `[-a, a)`.
    fn random(&mut self, name: &str, shape: &[usize], a: f32) {
        let n = shape.iter().product();
        let v = (0..n).map(|_| self.rng.unit() * a).collect();
        self.list.push((name.to_owned(), shape.to_vec(), v));
    }

    /// Uniform in `[mid - a, mid + a)`.
    fn around(&mut self, name: &str, shape: &[usize], mid: f32, a: f32) {
        let n = shape.iter().product();
        let v = (0..n).map(|_| mid + self.rng.unit() * a).collect();
        self.list.push((name.to_owned(), shape.to_vec(), v));
    }
}

fn tensors(spec: &Qwen4Spec) -> Tensors {
    let mut t = Tensors {
        list: Vec::new(),
        rng: Rng::new(spec.seed),
    };
    let wide = STREAMS * HIDDEN;
    let norm_shape: &[usize] = if spec.joined {
        &[wide]
    } else {
        &[STREAMS, HIDDEN]
    };
    let channels = 2 * K_HEADS * SSM_DIM + V_HEADS * SSM_DIM;
    let value_dim = V_HEADS * SSM_DIM;
    let q_dim = HEADS * HEAD_DIM;
    let kv_dim = KV_HEADS * HEAD_DIM;
    let ple_rows = PLE_VOCAB.iter().sum::<u64>() as usize;

    t.random("token_embd.weight", &[VOCAB as usize, HIDDEN], 1.0);
    t.random("output.weight", &[VOCAB as usize, HIDDEN], 0.2);
    t.around("output_hc_norm.weight", norm_shape, 1.0, 0.2);
    t.random("output_hc_down.weight", &[RANK, wide], 0.15);
    t.random("output_hc_up.weight", &[wide, RANK], 0.4);
    t.random("per_layer_token_embd.weight", &[ple_rows, PLE_DIM], 1.0);
    if spec.joined {
        t.list
            .push(("per_layer_token_embd.scale".into(), vec![1], vec![0.5]));
    }
    for i in 0..LAYERS {
        let n = |s: &str| format!("blk.{i}.{s}");
        for mix in ["hc_attn", "hc_ffn"] {
            t.around(&n(&format!("{mix}_norm.weight")), norm_shape, 1.0, 0.2);
            t.random(&n(&format!("{mix}_up.weight")), &[wide, RANK], 0.4);
            if spec.joined {
                t.random(
                    &n(&format!("{mix}_down_inject.weight")),
                    &[RANK + STREAMS, wide],
                    0.15,
                );
            } else {
                t.random(&n(&format!("{mix}_down.weight")), &[RANK, wide], 0.15);
                t.random(&n(&format!("{mix}_inject.weight")), &[STREAMS, wide], 0.15);
            }
        }
        if i == LAYERS - 1 {
            t.random(&n("attn_q.weight"), &[2 * q_dim, HIDDEN], 0.2);
            t.random(&n("attn_k.weight"), &[kv_dim, HIDDEN], 0.2);
            t.random(&n("attn_v.weight"), &[kv_dim, HIDDEN], 0.2);
            t.random(&n("attn_output.weight"), &[HIDDEN, q_dim], 0.15);
            t.around(&n("attn_q_norm.weight"), &[HEAD_DIM], 1.0, 0.2);
            t.around(&n("attn_k_norm.weight"), &[HEAD_DIM], 1.0, 0.2);
            t.random(
                &n("indexer.q_proj.weight"),
                &[spec.idx_heads * IDX_DIM, HIDDEN],
                0.2,
            );
            t.random(&n("indexer.k_proj.weight"), &[IDX_DIM, HIDDEN], 0.2);
            if spec.flat_index {
                t.list.last_mut().expect("the key matrix").2.fill(0.0);
            }
            t.around(&n("indexer.q_norm.weight"), &[IDX_DIM], 1.0, 0.2);
            t.around(&n("indexer.k_norm.weight"), &[IDX_DIM], 1.0, 0.2);
        } else {
            if spec.joined {
                t.random(
                    &n("attn_qkv_gate.weight"),
                    &[channels + value_dim, HIDDEN],
                    0.2,
                );
                t.random(&n("ssm_beta_alpha.weight"), &[2 * V_HEADS, HIDDEN], 0.3);
            } else {
                t.random(&n("attn_qkv.weight"), &[channels, HIDDEN], 0.2);
                t.random(&n("attn_gate.weight"), &[value_dim, HIDDEN], 0.2);
                t.random(&n("ssm_beta.weight"), &[V_HEADS, HIDDEN], 0.3);
                t.random(&n("ssm_alpha.weight"), &[V_HEADS, HIDDEN], 0.3);
            }
            t.random(&n("ssm_conv1d.weight"), &[channels, CONV], 0.5);
            t.random(&n("ssm_dt.bias"), &[V_HEADS], 0.5);
            // -exp(A_log): negative, so the state decays.
            t.around(&n("ssm_a"), &[V_HEADS], -1.0, 0.6);
            t.around(&n("ssm_norm.weight"), &[SSM_DIM], 1.0, 0.2);
            t.random(&n("ssm_out.weight"), &[HIDDEN, value_dim], 0.2);
        }
        if i as u32 == PLE_LAYER {
            t.random(&n("ple_key.weight"), &[wide, HIDDEN], 0.2);
            t.random(&n("ple_value.weight"), &[HIDDEN, HIDDEN], 0.2);
            for s in ["ple_norm_key", "ple_norm_query", "ple_norm_conv"] {
                t.around(&n(&format!("{s}.weight")), norm_shape, 1.0, 0.2);
            }
            let conv_shape: &[usize] = if spec.joined {
                &[wide, PLE_CONV]
            } else {
                &[wide, 1, PLE_CONV]
            };
            t.random(&n("ple_conv1d.weight"), conv_shape, 0.5);
        }
        t.random(&n("ffn_gate_inp.weight"), &[EXPERTS, HIDDEN], 0.5);
        t.random(
            &n("ffn_gate_exps.weight"),
            &[EXPERTS, EXPERT_WIDTH, HIDDEN],
            0.2,
        );
        t.random(
            &n("ffn_up_exps.weight"),
            &[EXPERTS, EXPERT_WIDTH, HIDDEN],
            0.2,
        );
        t.random(
            &n("ffn_down_exps.weight"),
            &[EXPERTS, HIDDEN, EXPERT_WIDTH],
            0.2,
        );
        t.random(&n("ffn_gate_inp_shexp.weight"), &[HIDDEN], 0.3);
        t.random(&n("ffn_gate_shexp.weight"), &[SHARED_WIDTH, HIDDEN], 0.2);
        t.random(&n("ffn_up_shexp.weight"), &[SHARED_WIDTH, HIDDEN], 0.2);
        t.random(&n("ffn_down_shexp.weight"), &[HIDDEN, SHARED_WIDTH], 0.2);
    }
    t
}

fn metadata(spec: &Qwen4Spec) -> Vec<(String, Value)> {
    let a = |k: &str| format!("qwen4exp.{k}");
    let ple_heads = (NGRAM - 1) * PER_NGRAM;
    let mut offsets = Vec::with_capacity(ple_heads);
    let mut next = 0;
    for v in PLE_VOCAB {
        offsets.push(next);
        next += v;
    }
    let mut m: Vec<(String, Value)> = vec![
        ("general.architecture".into(), Value::Str("qwen4exp".into())),
        ("general.name".into(), Value::Str("Tiny-Qwen4".into())),
        // llama.cpp accepts this in place of a tokenizer.
        ("tokenizer.ggml.model".into(), Value::Str("no_vocab".into())),
    ];
    for (k, v) in [
        ("vocab_size", VOCAB),
        ("block_count", LAYERS as u32),
        ("nextn_predict_layers", 0),
        ("context_length", 4096),
        ("embedding_length", HIDDEN as u32),
        ("feed_forward_length", SHARED_WIDTH as u32),
        ("attention.head_count", HEADS as u32),
        ("attention.head_count_kv", KV_HEADS as u32),
        ("attention.key_length", HEAD_DIM as u32),
        ("attention.value_length", HEAD_DIM as u32),
        ("rope.dimension_count", ROPE_DIMS as u32),
        ("expert_count", EXPERTS as u32),
        ("expert_used_count", PER_TOKEN),
        ("expert_feed_forward_length", EXPERT_WIDTH as u32),
        ("expert_shared_feed_forward_length", SHARED_WIDTH as u32),
        ("ssm.conv_kernel", CONV as u32),
        ("ssm.state_size", SSM_DIM as u32),
        ("ssm.group_count", K_HEADS as u32),
        ("ssm.time_step_rank", V_HEADS as u32),
        ("ssm.inner_size", (V_HEADS * SSM_DIM) as u32),
        ("full_attention_interval", 4),
        ("hyper_connection.count", STREAMS as u32),
        ("hyper_connection.low_rank", RANK as u32),
        ("attention.indexer.head_count", spec.idx_heads as u32),
        ("attention.indexer.key_length", IDX_DIM as u32),
        ("attention.indexer.top_k", spec.top_k),
        ("ple.ngram_size", NGRAM as u32),
        ("ple.heads_per_ngram", PER_NGRAM as u32),
        ("ple.conv_kernel", PLE_CONV as u32),
        ("ple.eos_token_id", PLE_EOS),
        ("embedding_length_per_layer_input", PLE_DIM as u32),
    ] {
        m.push((a(k), Value::U32(v)));
    }
    m.push((a("attention.layer_norm_rms_epsilon"), Value::F32(EPS)));
    m.push((a("rope.freq_base"), Value::F32(1_000_000.0)));
    m.push((a("rope.dimension_sections"), Value::U32s(SECTIONS.to_vec())));
    m.push((
        a("attention.compress_ratios"),
        Value::U32s(
            (0..LAYERS)
                .map(|i| {
                    if i == LAYERS - 1 && spec.indexed {
                        POOL
                    } else {
                        0
                    }
                })
                .collect(),
        ),
    ));
    m.push((a("ple.layers"), Value::U32s(vec![PLE_LAYER])));
    m.push((
        a("ple.layer_multipliers"),
        Value::U64s(MULTIPLIERS.to_vec()),
    ));
    m.push((a("ple.head_offsets"), Value::U64s(offsets)));
    m.push((a("ple.head_vocab_sizes"), Value::U64s(PLE_VOCAB.to_vec())));
    m
}

/// Writes the tiny model, leaving out the tensors named in `omit`.
pub fn write_qwen4_without(spec: &Qwen4Spec, omit: &[&str]) -> Qwen4Model {
    let meta = metadata(spec);
    let mut list = tensors(spec).list;
    list.retain(|(name, _, _)| !omit.contains(&name.as_str()));

    const ALIGN: usize = 32;
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(list.len() as u64).to_le_bytes());
    out.extend_from_slice(&(meta.len() as u64).to_le_bytes());
    for (k, v) in &meta {
        put_str(&mut out, k);
        put_value(&mut out, v);
    }
    let mut offsets = Vec::new();
    let mut next = 0usize;
    for (name, shape, values) in &list {
        let offset = next.next_multiple_of(ALIGN);
        offsets.push(offset);
        next = offset + values.len() * 4;
        put_str(&mut out, name);
        out.extend_from_slice(&(shape.len() as u32).to_le_bytes());
        // GGUF lists dimensions innermost first.
        for d in shape.iter().rev() {
            out.extend_from_slice(&(*d as u64).to_le_bytes());
        }
        out.extend_from_slice(&0u32.to_le_bytes()); // GGML_TYPE_F32
        out.extend_from_slice(&(offset as u64).to_le_bytes());
    }
    let data_start = out.len().next_multiple_of(ALIGN);
    out.resize(data_start, 0);
    for ((_, _, values), offset) in list.iter().zip(offsets) {
        out.resize(data_start + offset, 0);
        values
            .iter()
            .for_each(|v| out.extend_from_slice(&v.to_le_bytes()));
    }

    let dir = tempfile::tempdir().expect("create a temporary directory");
    let path = dir.path().join("tiny-qwen4.gguf");
    std::fs::write(&path, out).expect("write the model");
    Qwen4Model {
        spec: *spec,
        path,
        _dir: dir,
    }
}

/// Writes the tiny model.
pub fn write_qwen4(spec: &Qwen4Spec) -> Qwen4Model {
    write_qwen4_without(spec, &[])
}

/// The committed llama.cpp logits of both tiny models (joined, then split) for
/// [`fixture_schedule`], so that a test that runs by default checks Qwen4's forward pass
/// without llama.cpp. Rewritten by `llamacpp_parity.rs`'s `record_the_qwen4_fixture`.
pub fn fixture_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen4-llamacpp.f32")
}

/// Rows the fixture holds per model: each sequence's prompt, then [`FIXTURE_STEPS`] decodes.
pub const FIXTURE_STEPS: usize = 4;
pub const FIXTURE_ROWS: usize = 2 * (1 + FIXTURE_STEPS);

/// Two prompts (with the n-gram hash's end-of-sequence token in each) and the tokens each
/// sequence then decodes.
fn fixture_tokens() -> [(Vec<u32>, Vec<u32>); 2] {
    let mut rng = Rng::new(2026);
    [30usize, 21].map(|n| {
        let mut prompt = rng.tokens(n, VOCAB);
        prompt[n / 2] = PLE_EOS;
        (prompt, rng.tokens(FIXTURE_STEPS, VOCAB))
    })
}

/// The fixture's schedule in `scripts/llamacpp-logits.c`'s format: both prompts but their last
/// tokens in one batch, then those last tokens, then a token of each sequence per batch.
pub fn fixture_schedule() -> String {
    let seqs = fixture_tokens();
    let mut text = String::new();
    for (s, (prompt, _)) in seqs.iter().enumerate() {
        for (p, t) in prompt[..prompt.len() - 1].iter().enumerate() {
            text += &format!("{t},{p},{s},0 ");
        }
    }
    text.push('\n');
    for step in 0..=FIXTURE_STEPS {
        for (s, (prompt, decode)) in seqs.iter().enumerate() {
            let (pos, t) = match step {
                0 => (prompt.len() - 1, prompt[prompt.len() - 1]),
                _ => (prompt.len() - 1 + step, decode[step - 1]),
            };
            text += &format!("{t},{pos},{s},1 ");
        }
        text.push('\n');
    }
    text
}

/// The same schedule on a backend with a pool of at least 8 slots of 16 tokens and 2 state
/// slots. Returns the rows' logits in the fixture's order.
pub fn fixture_engine(be: &mut dyn engine_backend::ComputeBackend) -> Vec<f32> {
    use super::{Driver, Seq, Work};
    let [(pa, da), (pb, db)] = fixture_tokens();
    let mut driver = Driver::new(16, 8);
    let mut a = Seq {
        state_slot: Some(0),
        ..Seq::default()
    };
    let mut b = Seq {
        state_slot: Some(1),
        ..Seq::default()
    };
    let mut out = Vec::new();
    let (na, nb) = (pa.len() - 1, pb.len() - 1);
    driver.run(
        be,
        &mut [
            Work {
                seq: &mut a,
                tokens: &pa[..na],
                decode: false,
            },
            Work {
                seq: &mut b,
                tokens: &pb[..nb],
                decode: false,
            },
        ],
    );
    let (ta, tb) = ([&pa[na..], &da[..]].concat(), [&pb[nb..], &db[..]].concat());
    for step in 0..=FIXTURE_STEPS {
        driver.run(
            be,
            &mut [
                Work {
                    seq: &mut a,
                    tokens: &ta[step..=step],
                    decode: true,
                },
                Work {
                    seq: &mut b,
                    tokens: &tb[step..=step],
                    decode: true,
                },
            ],
        );
        for row in 0..2 {
            out.extend_from_slice(be.logits(row).expect("logits"));
        }
    }
    out
}

/// The committed llama.cpp logits of [`Qwen4Spec::sparse`] for [`sparse_schedule`]. Rewritten by
/// `llamacpp_parity.rs`'s `record_the_qwen4_sparse_fixture`.
pub fn sparse_fixture_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen4-sparse-llamacpp.f32")
}

/// Prompt lengths of the sparse fixture's sequences: the last dense position (19 tokens), the
/// first two sparse ones, and well past them.
pub const SPARSE_PROMPTS: [usize; 4] = [19, 20, 21, 200];

/// Rows the sparse fixture holds: every prompt position, then [`FIXTURE_STEPS`] decodes each.
pub const SPARSE_ROWS: usize = 19 + 20 + 21 + 200 + SPARSE_PROMPTS.len() * FIXTURE_STEPS;

/// Each sequence's prompt (with the n-gram hash's end-of-sequence token) and decoded tokens.
pub fn sparse_tokens() -> Vec<(Vec<u32>, Vec<u32>)> {
    let mut rng = Rng::new(2027);
    SPARSE_PROMPTS
        .iter()
        .map(|&n| {
            let mut prompt = rng.tokens(n, VOCAB);
            prompt[n / 2] = PLE_EOS;
            (prompt, rng.tokens(FIXTURE_STEPS, VOCAB))
        })
        .collect()
}

/// The sparse fixture's schedule: every prompt in one batch with the logits of every position,
/// then a token of each sequence per batch. Rows: each sequence's prompt positions in turn,
/// then each step's sequences.
pub fn sparse_schedule() -> String {
    let seqs = sparse_tokens();
    let mut text = String::new();
    for (s, (prompt, _)) in seqs.iter().enumerate() {
        for (p, t) in prompt.iter().enumerate() {
            text += &format!("{t},{p},{s},1 ");
        }
    }
    text.push('\n');
    for step in 0..FIXTURE_STEPS {
        for (s, (prompt, decode)) in seqs.iter().enumerate() {
            text += &format!("{},{},{s},1 ", decode[step], prompt.len() + step);
        }
        text.push('\n');
    }
    text
}

/// The same rows on a backend (a pool of at least 24 slots of 16 tokens, 4 state slots and a
/// context of at least 204), one token per sequence per batch, every sequence in each batch
/// while it has tokens left. Returns the rows in the fixture's order.
pub fn sparse_engine(be: &mut dyn engine_backend::ComputeBackend) -> Vec<f32> {
    use super::{Driver, Seq, Work};
    let seqs = sparse_tokens();
    let streams: Vec<Vec<u32>> = seqs
        .iter()
        .map(|(p, d)| [&p[..], &d[..]].concat())
        .collect();
    let mut driver = Driver::new(16, 32);
    let mut state: Vec<Seq> = (0..seqs.len())
        .map(|s| Seq {
            state_slot: Some(s as u32),
            ..Seq::default()
        })
        .collect();
    let mut rows: Vec<Vec<Vec<f32>>> = vec![Vec::new(); seqs.len()];
    let longest = streams.iter().map(Vec::len).max().unwrap();
    for pos in 0..longest {
        let live: Vec<usize> = (0..seqs.len())
            .filter(|&s| pos < streams[s].len())
            .collect();
        let mut work: Vec<Work<'_>> = state
            .iter_mut()
            .enumerate()
            .filter(|(s, _)| live.contains(s))
            .map(|(s, seq)| Work {
                seq,
                tokens: &streams[s][pos..=pos],
                decode: true,
            })
            .collect();
        driver.run(be, &mut work);
        for (row, &s) in live.iter().enumerate() {
            rows[s].push(be.logits(row).expect("logits").to_vec());
        }
    }
    let mut out = Vec::new();
    for (s, (prompt, _)) in seqs.iter().enumerate() {
        rows[s][..prompt.len()]
            .iter()
            .for_each(|r| out.extend_from_slice(r));
    }
    for step in 0..FIXTURE_STEPS {
        for (s, (prompt, _)) in seqs.iter().enumerate() {
            out.extend_from_slice(&rows[s][prompt.len() + step]);
        }
    }
    out
}
