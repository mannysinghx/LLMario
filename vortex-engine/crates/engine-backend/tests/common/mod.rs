//! Shared test kit for the backends.
//!
//! - [`TinyModel`]: writes a small random model to a temporary directory, as GGUF in any weight
//!   format or as safetensors with its `config.json`. Nothing is stored in the repository.
//! - [`Oracle`]: a second implementation of the forward pass, in `f64`, with no KV cache and no
//!   batching: it recomputes the whole sequence for every answer. The CPU backend is checked
//!   against it; the two share only the weight decoders (tested on their own) and the model file.
//! - [`Driver`]: builds `ExecutionBatch`es for sequences and hands out KV slots, standing in for
//!   the scheduler and the cache where a test does not need the real cache.

#![allow(dead_code)]

pub mod parity;
pub mod qwen4;

use engine_backend::dequant::dequantize_row;
use engine_backend::f16::{f16_to_f32, f32_to_f16};
use engine_backend::{
    ComputeBackend, Connect, FeedForward, Head, KvDtype, Matrix, Mixer, ModelWeights, Residual,
    RopePairing, SwiGluBlock,
};
use engine_core::ModelArch;
use engine_proto::{ExecutionBatch, ExecutionResult};
use engine_weights::Dtype;
use std::path::{Path, PathBuf};
use tempfile::TempDir;

// ---------------------------------------------------------------------------------------------
// Random numbers
// ---------------------------------------------------------------------------------------------

pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    pub fn below(&mut self, n: u64) -> u64 {
        (self.next() >> 11) % n
    }

    /// Uniform in `[-1, 1)`.
    pub fn unit(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    pub fn tokens(&mut self, n: usize, vocab: u32) -> Vec<u32> {
        (0..n)
            .map(|_| self.below(u64::from(vocab)) as u32)
            .collect()
    }
}

// ---------------------------------------------------------------------------------------------
// Tiny models
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct TinySpec {
    pub arch: ModelArch,
    pub vocab: u32,
    pub hidden: u32,
    pub inter: u32,
    pub layers: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub max_positions: u32,
    pub theta: f32,
    pub eps: f32,
    /// The output projection is the embedding matrix.
    pub tied: bool,
    /// Format of every matrix.
    pub dtype: Dtype,
    pub seed: u64,
    /// Width of a head, when it is not `hidden / heads` (written as `attention.key_length`).
    pub head_width: Option<u32>,
    /// Mixture-of-experts feed-forwards, in place of the dense one.
    pub experts: Option<TinyExperts>,
    /// The token embeddings' format, when it is not `dtype` (a table read on the host, as the
    /// real Qwen4's IQ4_NL one; its own random values, so the other tensors are unchanged).
    /// The table is then written between the matrices, not first, so a range of the file
    /// shared with the GPU must leave out a table in its middle (stage 8 part D1).
    pub embed_dtype: Option<Dtype>,
}

#[derive(Debug, Clone, Copy)]
pub struct TinyExperts {
    pub count: u32,
    pub per_token: u32,
    pub width: u32,
    /// Every row of the router is its first: all experts score the same for every token, so
    /// the tie rule (the earlier expert wins) chooses them.
    pub same_router_rows: bool,
}

impl TinySpec {
    /// Rows of 64 and 96 elements: fits the 32-element block formats.
    pub fn small(arch: ModelArch, dtype: Dtype) -> TinySpec {
        TinySpec {
            arch,
            vocab: 80,
            hidden: 64,
            inter: 96,
            layers: 2,
            heads: 4,
            kv_heads: 2,
            max_positions: 256,
            theta: 10_000.0,
            eps: 1e-5,
            tied: false,
            dtype,
            seed: 7,
            // Qwen 3's heads are wider than the hidden size over the head count; so are these.
            head_width: matches!(arch, ModelArch::Qwen3 | ModelArch::Qwen3Moe).then_some(32),
            experts: (arch == ModelArch::Qwen3Moe).then_some(TinyExperts {
                count: 6,
                per_token: 2,
                width: 32,
                same_router_rows: false,
            }),
            embed_dtype: None,
        }
    }

    /// Rows of 256 and 512 elements, for the 256-element block formats (q4_K, q6_K).
    pub fn wide(arch: ModelArch, dtype: Dtype) -> TinySpec {
        TinySpec {
            hidden: 256,
            inter: 512,
            heads: 8,
            kv_heads: 2,
            vocab: 48,
            // Expert rows (the down projection's) in whole 256-element blocks too.
            experts: (arch == ModelArch::Qwen3Moe).then_some(TinyExperts {
                count: 4,
                per_token: 2,
                width: 256,
                same_router_rows: false,
            }),
            ..TinySpec::small(arch, dtype)
        }
    }

    /// The smallest spec whose rows are whole blocks of `dtype`.
    pub fn for_dtype(arch: ModelArch, dtype: Dtype) -> TinySpec {
        if dtype.layout().block_elems == 256 {
            TinySpec::wide(arch, dtype)
        } else {
            TinySpec::small(arch, dtype)
        }
    }

    fn qkv_bias(&self) -> bool {
        self.arch == ModelArch::Qwen25
    }

    fn head_dim(&self) -> u32 {
        self.head_width.unwrap_or(self.hidden / self.heads)
    }

    fn qk_norm(&self) -> bool {
        matches!(self.arch, ModelArch::Qwen3 | ModelArch::Qwen3Moe)
    }
}

/// A model file in a temporary directory, deleted with this value.
pub struct TinyModel {
    pub spec: TinySpec,
    pub path: PathBuf,
    _dir: TempDir,
}

impl TinyModel {
    pub fn open(&self) -> ModelWeights {
        ModelWeights::open(&self.path).expect("open the generated model")
    }
}

fn half_bytes(x: f32) -> [u8; 2] {
    f32_to_f16(x).to_le_bytes()
}

/// Random bytes of a `rows x cols` matrix in `dtype` whose decoded values are spread over
/// roughly `[-a, a]`. Quantised blocks get random codes and scales that keep them in that range.
pub fn matrix_bytes(dtype: Dtype, rows: usize, cols: usize, a: f32, rng: &mut Rng) -> Vec<u8> {
    let n = rows * cols;
    let mut out = Vec::new();
    // Scales vary from block to block, between half and all of the nominal one.
    let scale = |rng: &mut Rng, nominal: f32| nominal * (0.75 + 0.25 * rng.unit());
    match dtype {
        Dtype::F32 => (0..n).for_each(|_| out.extend_from_slice(&(a * rng.unit()).to_le_bytes())),
        Dtype::F16 => (0..n).for_each(|_| out.extend_from_slice(&half_bytes(a * rng.unit()))),
        Dtype::BF16 => (0..n).for_each(|_| {
            let top = ((a * rng.unit()).to_bits() >> 16) as u16;
            out.extend_from_slice(&top.to_le_bytes());
        }),
        Dtype::Q4_0 => {
            for _ in 0..n / 32 {
                out.extend_from_slice(&half_bytes(scale(rng, a / 8.0)));
                (0..16).for_each(|_| out.push(rng.next() as u8));
            }
        }
        Dtype::Q5_0 => {
            for _ in 0..n / 32 {
                out.extend_from_slice(&half_bytes(scale(rng, a / 16.0)));
                (0..20).for_each(|_| out.push(rng.next() as u8));
            }
        }
        Dtype::Q8_0 => {
            for _ in 0..n / 32 {
                out.extend_from_slice(&half_bytes(scale(rng, a / 128.0)));
                (0..32).for_each(|_| out.push(rng.next() as u8));
            }
        }
        Dtype::Q4_K => {
            // value = d * scale6 * q4 - dmin * min6: with these, roughly within [-a, a].
            for _ in 0..n / 256 {
                out.extend_from_slice(&half_bytes(scale(rng, a / 480.0)));
                out.extend_from_slice(&half_bytes(scale(rng, a / 64.0)));
                (0..12 + 128).for_each(|_| out.push(rng.next() as u8));
            }
        }
        Dtype::Q5_K => {
            // value = d * scale6 * q5 - dmin * min6: with these, roughly within [-a, a].
            for _ in 0..n / 256 {
                out.extend_from_slice(&half_bytes(scale(rng, a / 960.0)));
                out.extend_from_slice(&half_bytes(scale(rng, a / 64.0)));
                (0..12 + 32 + 128).for_each(|_| out.push(rng.next() as u8));
            }
        }
        Dtype::IQ4_NL => {
            // value = d * table[q4], the table within [-127, 113].
            for _ in 0..n / 32 {
                out.extend_from_slice(&half_bytes(scale(rng, a / 128.0)));
                (0..16).for_each(|_| out.push(rng.next() as u8));
            }
        }
        Dtype::Q6_K => {
            // value = d * scale8 * (q6 - 32).
            for _ in 0..n / 256 {
                (0..128 + 64 + 16).for_each(|_| out.push(rng.next() as u8));
                out.extend_from_slice(&half_bytes(scale(rng, a / 4096.0)));
            }
        }
        // Deliberately writable, so tests can build files the backends must refuse.
        other => {
            let layout = other.layout();
            let bytes = n / layout.block_elems as usize * layout.block_bytes as usize;
            // Zeros decode to finite values in every block format.
            out.resize(bytes, 0);
        }
    }
    out
}

struct TensorData {
    /// The name in GGUF and in safetensors.
    names: (String, String),
    shape: Vec<u64>,
    dtype: Dtype,
    bytes: Vec<u8>,
}

fn f32_bytes(values: impl Iterator<Item = f32>) -> Vec<u8> {
    values.flat_map(f32::to_le_bytes).collect()
}

/// Every tensor of the model, in a fixed order, with both naming schemes.
fn tensors(spec: &TinySpec, vector_dtype: Dtype) -> Vec<TensorData> {
    let mut rng = Rng::new(spec.seed);
    let (hidden, inter, vocab) = (
        spec.hidden as usize,
        spec.inter as usize,
        spec.vocab as usize,
    );
    let kv_dim = (spec.kv_heads * spec.head_dim()) as usize;
    let q_dim = (spec.heads * spec.head_dim()) as usize;
    let mut out = Vec::new();
    // `count` matrices of `rows x cols` in one tensor where `count` is given (experts).
    let mut mat =
        |g: &str, h: &str, count: Option<usize>, rows: usize, cols: usize, rng: &mut Rng| {
            // Spread chosen so a projection of a normalised vector has entries of order 1.
            let a = 1.7 / (cols as f32).sqrt();
            let n = count.unwrap_or(1);
            out.push(TensorData {
                names: (g.to_owned(), h.to_owned()),
                shape: match count {
                    Some(c) => vec![c as u64, rows as u64, cols as u64],
                    None => vec![rows as u64, cols as u64],
                },
                dtype: spec.dtype,
                bytes: matrix_bytes(spec.dtype, n * rows, cols, a, rng),
            });
        };
    mat(
        "token_embd.weight",
        "model.embed_tokens.weight",
        None,
        vocab,
        hidden,
        &mut rng,
    );
    let mut vectors = Vec::new();
    let mut vec1 = |g: String, h: String, len: usize, centre: f32, spread: f32, rng: &mut Rng| {
        let values: Vec<f32> = (0..len).map(|_| centre + spread * rng.unit()).collect();
        let bytes = match vector_dtype {
            Dtype::F32 => f32_bytes(values.into_iter()),
            Dtype::F16 => values.into_iter().flat_map(half_bytes).collect(),
            Dtype::BF16 => values
                .into_iter()
                .flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes())
                .collect(),
            other => panic!("vectors cannot be {other}"),
        };
        vectors.push(TensorData {
            names: (g, h),
            shape: vec![len as u64],
            dtype: vector_dtype,
            bytes,
        });
    };
    for i in 0..spec.layers {
        let g = |s: &str| format!("blk.{i}.{s}");
        let h = |s: &str| format!("model.layers.{i}.{s}");
        let dense = [
            ("ffn_gate", "mlp.gate_proj", inter, hidden),
            ("ffn_up", "mlp.up_proj", inter, hidden),
            ("ffn_down", "mlp.down_proj", hidden, inter),
        ];
        for (gn, hn, rows, cols) in [
            ("attn_q", "self_attn.q_proj", q_dim, hidden),
            ("attn_k", "self_attn.k_proj", kv_dim, hidden),
            ("attn_v", "self_attn.v_proj", kv_dim, hidden),
            ("attn_output", "self_attn.o_proj", hidden, q_dim),
        ]
        .into_iter()
        .chain(dense.into_iter().filter(|_| spec.experts.is_none()))
        {
            mat(
                &g(&format!("{gn}.weight")),
                &h(&format!("{hn}.weight")),
                None,
                rows,
                cols,
                &mut rng,
            );
        }
        if let Some(x) = spec.experts {
            // llama.cpp's names; no Hugging Face names (those models are GGUF only here).
            let (count, width) = (x.count as usize, x.width as usize);
            mat(&g("ffn_gate_inp.weight"), "", None, count, hidden, &mut rng);
            for (gn, rows, cols) in [
                ("ffn_gate_exps", width, hidden),
                ("ffn_up_exps", width, hidden),
                ("ffn_down_exps", hidden, width),
            ] {
                mat(
                    &g(&format!("{gn}.weight")),
                    "",
                    Some(count),
                    rows,
                    cols,
                    &mut rng,
                );
            }
        }
        vec1(
            g("attn_norm.weight"),
            h("input_layernorm.weight"),
            hidden,
            1.0,
            0.2,
            &mut rng,
        );
        vec1(
            g("ffn_norm.weight"),
            h("post_attention_layernorm.weight"),
            hidden,
            1.0,
            0.2,
            &mut rng,
        );
        if spec.qkv_bias() {
            vec1(
                g("attn_q.bias"),
                h("self_attn.q_proj.bias"),
                hidden,
                0.0,
                0.3,
                &mut rng,
            );
            vec1(
                g("attn_k.bias"),
                h("self_attn.k_proj.bias"),
                kv_dim,
                0.0,
                0.3,
                &mut rng,
            );
            vec1(
                g("attn_v.bias"),
                h("self_attn.v_proj.bias"),
                kv_dim,
                0.0,
                0.3,
                &mut rng,
            );
        }
        if spec.qk_norm() {
            let d = spec.head_dim() as usize;
            vec1(
                g("attn_q_norm.weight"),
                h("self_attn.q_norm.weight"),
                d,
                1.0,
                0.2,
                &mut rng,
            );
            vec1(
                g("attn_k_norm.weight"),
                h("self_attn.k_norm.weight"),
                d,
                1.0,
                0.2,
                &mut rng,
            );
        }
    }
    vec1(
        "output_norm.weight".into(),
        "model.norm.weight".into(),
        hidden,
        1.0,
        0.2,
        &mut rng,
    );
    if !spec.tied {
        mat(
            "output.weight",
            "lm_head.weight",
            None,
            vocab,
            hidden,
            &mut rng,
        );
    }
    if let Some(dtype) = spec.embed_dtype {
        let a = 1.7 / (hidden as f32).sqrt();
        let mut rng = Rng::new(spec.seed + 101);
        let t = out
            .iter_mut()
            .find(|t| t.names.0 == "token_embd.weight")
            .expect("the embeddings");
        t.dtype = dtype;
        t.bytes = matrix_bytes(dtype, vocab, hidden, a, &mut rng);
        let at = out
            .iter()
            .position(|t| t.names.0 == "token_embd.weight")
            .expect("the embeddings");
        let table = out.remove(at);
        out.insert(out.len() / 2, table);
    }
    if let Some(x) = spec.experts
        && x.same_router_rows
    {
        // Rows of whole blocks, so a row is a slice of the bytes.
        for t in out
            .iter_mut()
            .filter(|t| t.names.0.ends_with("ffn_gate_inp.weight"))
        {
            let row = t.bytes.len() / x.count as usize;
            t.bytes = t.bytes[..row].repeat(x.count as usize);
        }
    }
    out.extend(vectors);
    out
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

/// A GGUF metadata pair. Value types: 4 = u32, 6 = f32, 8 = string.
fn kv_u32(out: &mut Vec<u8>, key: &str, v: u32) {
    put_str(out, key);
    out.extend_from_slice(&4u32.to_le_bytes());
    out.extend_from_slice(&v.to_le_bytes());
}

fn kv_f32(out: &mut Vec<u8>, key: &str, v: f32) {
    put_str(out, key);
    out.extend_from_slice(&6u32.to_le_bytes());
    out.extend_from_slice(&v.to_le_bytes());
}

fn kv_str(out: &mut Vec<u8>, key: &str, v: &str) {
    put_str(out, key);
    out.extend_from_slice(&8u32.to_le_bytes());
    put_str(out, v);
}

/// A GGUF array (value type 9) of strings.
fn kv_str_array(out: &mut Vec<u8>, key: &str, v: &[String]) {
    put_str(out, key);
    out.extend_from_slice(&9u32.to_le_bytes());
    out.extend_from_slice(&8u32.to_le_bytes());
    out.extend_from_slice(&(v.len() as u64).to_le_bytes());
    v.iter().for_each(|s| put_str(out, s));
}

/// A GGUF array (value type 9) of u32.
fn kv_u32_array(out: &mut Vec<u8>, key: &str, v: &[u32]) {
    put_str(out, key);
    out.extend_from_slice(&9u32.to_le_bytes());
    out.extend_from_slice(&4u32.to_le_bytes());
    out.extend_from_slice(&(v.len() as u64).to_le_bytes());
    v.iter()
        .for_each(|x| out.extend_from_slice(&x.to_le_bytes()));
}

/// Extra things a test can put into a GGUF to make it unusual or wrong.
#[derive(Default)]
pub struct GgufExtras {
    pub string_meta: Vec<(String, String)>,
    pub u32_meta: Vec<(String, u32)>,
    /// Arrays of strings (such as `tokenizer.ggml.tokens`).
    pub string_arrays: Vec<(String, Vec<String>)>,
    /// Arrays of u32 (such as `tokenizer.ggml.token_type`).
    pub u32_arrays: Vec<(String, Vec<u32>)>,
    /// Extra f32 tensors: name and shape.
    pub tensors: Vec<(String, Vec<u64>)>,
    /// Tensors to leave out.
    pub omit: Vec<String>,
    /// Tensors to write with a different format: name and format.
    pub retype: Vec<(String, Dtype)>,
}

fn gguf_bytes(spec: &TinySpec, extras: &GgufExtras) -> Vec<u8> {
    let arch = spec.arch.id();
    let mut list = tensors(spec, Dtype::F32);
    list.retain(|t| !extras.omit.contains(&t.names.0));
    for (name, dtype) in &extras.retype {
        let t = list
            .iter_mut()
            .find(|t| &t.names.0 == name)
            .expect("tensor to retype");
        let (rows, cols) = (t.shape[0] as usize, t.shape[1] as usize);
        t.dtype = *dtype;
        t.bytes = matrix_bytes(*dtype, rows, cols, 0.1, &mut Rng::new(99));
    }
    for (name, shape) in &extras.tensors {
        let n: u64 = shape.iter().product();
        list.push(TensorData {
            names: (name.clone(), name.clone()),
            shape: shape.clone(),
            dtype: Dtype::F32,
            bytes: f32_bytes((0..n).map(|_| 1.0)),
        });
    }

    let mut meta = Vec::new();
    let mut count = 0u64;
    let mut u = |meta: &mut Vec<u8>, key: &str, v: u32| {
        kv_u32(meta, key, v);
        count += 1;
    };
    u(&mut meta, &format!("{arch}.vocab_size"), spec.vocab);
    u(&mut meta, &format!("{arch}.embedding_length"), spec.hidden);
    u(
        &mut meta,
        &format!("{arch}.feed_forward_length"),
        spec.inter,
    );
    u(&mut meta, &format!("{arch}.block_count"), spec.layers);
    u(
        &mut meta,
        &format!("{arch}.attention.head_count"),
        spec.heads,
    );
    u(
        &mut meta,
        &format!("{arch}.attention.head_count_kv"),
        spec.kv_heads,
    );
    u(
        &mut meta,
        &format!("{arch}.context_length"),
        spec.max_positions,
    );
    if let Some(d) = spec.head_width {
        u(&mut meta, &format!("{arch}.attention.key_length"), d);
        u(&mut meta, &format!("{arch}.attention.value_length"), d);
    }
    if let Some(x) = spec.experts {
        u(&mut meta, &format!("{arch}.expert_count"), x.count);
        u(&mut meta, &format!("{arch}.expert_used_count"), x.per_token);
        u(
            &mut meta,
            &format!("{arch}.expert_feed_forward_length"),
            x.width,
        );
    }
    for (key, v) in &extras.u32_meta {
        u(&mut meta, key, *v);
    }
    kv_str(&mut meta, "general.architecture", arch);
    kv_f32(
        &mut meta,
        &format!("{arch}.attention.layer_norm_rms_epsilon"),
        spec.eps,
    );
    kv_f32(&mut meta, &format!("{arch}.rope.freq_base"), spec.theta);
    count += 3;
    for (key, v) in &extras.string_meta {
        kv_str(&mut meta, key, v);
        count += 1;
    }
    for (key, v) in &extras.string_arrays {
        kv_str_array(&mut meta, key, v);
        count += 1;
    }
    for (key, v) in &extras.u32_arrays {
        kv_u32_array(&mut meta, key, v);
        count += 1;
    }

    const ALIGN: usize = 32;
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(list.len() as u64).to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&meta);
    let mut offsets = Vec::new();
    let mut next = 0usize;
    for t in &list {
        let offset = next.next_multiple_of(ALIGN);
        offsets.push(offset);
        next = offset + t.bytes.len();
        put_str(&mut out, &t.names.0);
        out.extend_from_slice(&(t.shape.len() as u32).to_le_bytes());
        // GGUF lists dimensions innermost first.
        for d in t.shape.iter().rev() {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&t.dtype.ggml_id().expect("a GGUF type").to_le_bytes());
        out.extend_from_slice(&(offset as u64).to_le_bytes());
    }
    let data_start = out.len().next_multiple_of(ALIGN);
    out.resize(data_start, 0);
    for (t, offset) in list.iter().zip(offsets) {
        out.resize(data_start + offset, 0);
        out.extend_from_slice(&t.bytes);
    }
    out
}

/// Writes `spec` as a GGUF file.
pub fn write_gguf(spec: &TinySpec) -> TinyModel {
    write_gguf_with(spec, &GgufExtras::default())
}

pub fn write_gguf_with(spec: &TinySpec, extras: &GgufExtras) -> TinyModel {
    let dir = tempfile::tempdir().expect("create a temporary directory");
    let path = dir.path().join("model.gguf");
    std::fs::write(&path, gguf_bytes(spec, extras)).expect("write the model");
    TinyModel {
        spec: spec.clone(),
        path,
        _dir: dir,
    }
}

/// Writes `spec` as `model.safetensors` plus `config.json`. Matrices are `spec.dtype` (f32, f16
/// or bf16) and so are the vectors, as in a model exported by `transformers`.
pub fn write_safetensors(spec: &TinySpec) -> TinyModel {
    use safetensors::tensor::{Dtype as St, TensorView};
    let st = match spec.dtype {
        Dtype::F32 => St::F32,
        Dtype::F16 => St::F16,
        Dtype::BF16 => St::BF16,
        other => panic!("safetensors models are not written as {other}"),
    };
    let list = tensors(spec, spec.dtype);
    let views: Vec<(String, TensorView<'_>)> = list
        .iter()
        .map(|t| {
            let shape = t.shape.iter().map(|&d| d as usize).collect();
            (
                t.names.1.clone(),
                TensorView::new(st, shape, &t.bytes).expect("a consistent tensor"),
            )
        })
        .collect();
    let dir = tempfile::tempdir().expect("create a temporary directory");
    let path = dir.path().join("model.safetensors");
    safetensors::serialize_to_file(views, None, &path).expect("write the model");
    let config = format!(
        r#"{{"model_type":"{}","vocab_size":{},"hidden_size":{},"intermediate_size":{},
            "num_hidden_layers":{},"num_attention_heads":{},"num_key_value_heads":{},
            "max_position_embeddings":{},"rms_norm_eps":{:e},"rope_theta":{:.1},
            "tie_word_embeddings":{},"attention_bias":{}}}"#,
        spec.arch.id(),
        spec.vocab,
        spec.hidden,
        spec.inter,
        spec.layers,
        spec.heads,
        spec.kv_heads,
        spec.max_positions,
        spec.eps,
        spec.theta,
        spec.tied,
        spec.qkv_bias(),
    );
    std::fs::write(dir.path().join("config.json"), config).expect("write config.json");
    TinyModel {
        spec: spec.clone(),
        path,
        _dir: dir,
    }
}

// ---------------------------------------------------------------------------------------------
// The oracle
// ---------------------------------------------------------------------------------------------

struct OracleLayer {
    attn_norm: Vec<f64>,
    q: Vec<Vec<f64>>,
    k: Vec<Vec<f64>>,
    v: Vec<Vec<f64>>,
    o: Vec<Vec<f64>>,
    q_bias: Option<Vec<f64>>,
    k_bias: Option<Vec<f64>>,
    v_bias: Option<Vec<f64>>,
    o_bias: Option<Vec<f64>>,
    q_norm: Option<Vec<f64>>,
    k_norm: Option<Vec<f64>>,
    ffn_norm: Vec<f64>,
    ffn: OracleFfn,
}

struct OracleSwiGlu {
    gate: Vec<Vec<f64>>,
    up: Vec<Vec<f64>>,
    down: Vec<Vec<f64>>,
}

impl OracleSwiGlu {
    fn new(w: &ModelWeights, f: &SwiGluBlock) -> OracleSwiGlu {
        OracleSwiGlu {
            gate: rows_of(w, &f.gate),
            up: rows_of(w, &f.up),
            down: rows_of(w, &f.down),
        }
    }

    fn apply(&self, x: &[f64]) -> Vec<f64> {
        let gate = matvec(&self.gate, x, None);
        let up = matvec(&self.up, x, None);
        let act: Vec<f64> = gate
            .iter()
            .zip(&up)
            .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
            .collect();
        matvec(&self.down, &act, None)
    }
}

enum OracleFfn {
    Dense(OracleSwiGlu),
    Moe {
        router: Vec<Vec<f64>>,
        experts: Vec<OracleSwiGlu>,
        per_token: usize,
        normalize: bool,
        scale: f64,
    },
}

impl OracleFfn {
    fn apply(&self, x: &[f64]) -> Vec<f64> {
        match self {
            OracleFfn::Dense(f) => f.apply(x),
            OracleFfn::Moe {
                router,
                experts,
                per_token,
                normalize,
                scale,
            } => {
                let logits = matvec(router, x, None);
                let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let total: f64 = logits.iter().map(|l| (l - max).exp()).sum();
                let probs: Vec<f64> = logits.iter().map(|l| (l - max).exp() / total).collect();
                // The largest first; a stable sort keeps the lower index first among equals.
                let mut order: Vec<usize> = (0..probs.len()).collect();
                order.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap());
                let chosen = &order[..*per_token];
                let sum: f64 = chosen.iter().map(|&e| probs[e]).sum();
                let mut out = vec![0.0; x.len()];
                for &e in chosen {
                    let mut weight = probs[e];
                    if *normalize {
                        weight /= sum.max(6.103_515_625e-5);
                    }
                    weight *= scale;
                    for (o, y) in out.iter_mut().zip(experts[e].apply(x)) {
                        *o += weight * y;
                    }
                }
                out
            }
        }
    }
}

/// The forward pass again, as plainly as it can be written: `f64` everywhere, the whole
/// sequence recomputed on every call, no cache, no batch, no table of rotations.
pub struct Oracle {
    hidden: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    eps: f64,
    theta: f64,
    half_split: bool,
    embed: Vec<Vec<f64>>,
    layers: Vec<OracleLayer>,
    final_norm: Vec<f64>,
    output: Vec<Vec<f64>>,
    /// Round keys and values through half floats, as a pool of `KvDtype::F16` does.
    pub kv_dtype: KvDtype,
}

fn rows_of(w: &ModelWeights, m: &Matrix) -> Vec<Vec<f64>> {
    let mut row = vec![0.0f32; m.cols];
    (0..m.rows)
        .map(|r| {
            dequantize_row(m.dtype, w.row_bytes(m, r), &mut row).expect("a supported format");
            row.iter().map(|&x| f64::from(x)).collect()
        })
        .collect()
}

fn wide(v: &[f32]) -> Vec<f64> {
    v.iter().map(|&x| f64::from(x)).collect()
}

fn matvec(m: &[Vec<f64>], x: &[f64], bias: Option<&Vec<f64>>) -> Vec<f64> {
    m.iter()
        .enumerate()
        .map(|(r, row)| {
            let dot: f64 = row.iter().zip(x).map(|(a, b)| a * b).sum();
            dot + bias.map_or(0.0, |b| b[r])
        })
        .collect()
}

fn rms_norm(x: &[f64], w: &[f64], eps: f64) -> Vec<f64> {
    let mean = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let scale = 1.0 / (mean + eps).sqrt();
    x.iter().zip(w).map(|(v, w)| v * scale * w).collect()
}

impl Oracle {
    pub fn new(w: &ModelWeights, kv_dtype: KvDtype) -> Oracle {
        let cfg = w.config();
        let bias = |b: &Option<Vec<f32>>| b.as_ref().map(|b| wide(b));
        Oracle {
            hidden: cfg.hidden_size as usize,
            heads: cfg.num_attention_heads as usize,
            kv_heads: cfg.num_kv_heads as usize,
            head_dim: cfg.head_dim() as usize,
            eps: f64::from(cfg.rms_norm_eps),
            theta: f64::from(cfg.rope_theta),
            half_split: w.rope_pairing() == RopePairing::HalfSplit,
            embed: rows_of(w, w.embed()),
            layers: w
                .layers()
                .iter()
                .map(|l| match (&l.mixer_in, &l.mixer, &l.ffn_in) {
                    (Connect::Norm(attn_norm), Mixer::Attention(a), Connect::Norm(ffn_norm)) => {
                        assert_eq!(w.residual(), Residual::Single);
                        let ffn = match &l.ffn {
                            FeedForward::SwiGlu(f) => OracleFfn::Dense(OracleSwiGlu::new(w, f)),
                            FeedForward::Moe(m) => OracleFfn::Moe {
                                router: rows_of(w, &m.router),
                                experts: m
                                    .experts
                                    .iter()
                                    .map(|f| OracleSwiGlu::new(w, f))
                                    .collect(),
                                per_token: m.experts_per_token,
                                normalize: m.normalize_weights,
                                scale: f64::from(m.weights_scale),
                            },
                        };
                        OracleLayer {
                            attn_norm: wide(attn_norm),
                            q: rows_of(w, &a.q),
                            k: rows_of(w, &a.k),
                            v: rows_of(w, &a.v),
                            o: rows_of(w, &a.o),
                            q_bias: bias(&a.q_bias),
                            k_bias: bias(&a.k_bias),
                            v_bias: bias(&a.v_bias),
                            o_bias: bias(&a.o_bias),
                            q_norm: bias(&a.q_norm),
                            k_norm: bias(&a.k_norm),
                            ffn_norm: wide(ffn_norm),
                            ffn,
                        }
                    }
                    // Qwen4 has llama.cpp as its reference (`llamacpp_parity.rs`).
                    _ => panic!("the oracle runs single-stream attention layers only"),
                })
                .collect(),
            final_norm: match w.head() {
                Head::Norm(n) => wide(n),
                Head::Hyper(_) => panic!("the oracle runs a final norm only"),
            },
            output: rows_of(w, w.output()),
            kv_dtype,
        }
    }

    /// Rotates every head of `x` (a concatenation of heads) for position `pos`.
    fn rope(&self, x: &mut [f64], pos: usize) {
        let d = self.head_dim;
        for head in x.chunks_exact_mut(d) {
            for i in 0..d / 2 {
                let angle = pos as f64 * self.theta.powf(-2.0 * i as f64 / d as f64);
                let (ia, ib) = if self.half_split {
                    (i, i + d / 2)
                } else {
                    (2 * i, 2 * i + 1)
                };
                let (a, b) = (head[ia], head[ib]);
                head[ia] = a * angle.cos() - b * angle.sin();
                head[ib] = a * angle.sin() + b * angle.cos();
            }
        }
    }

    fn stored(&self, x: &mut [f64]) {
        for v in x {
            *v = match self.kv_dtype {
                KvDtype::F16 => f64::from(f16_to_f32(f32_to_f16(*v as f32))),
                KvDtype::F32 => f64::from(*v as f32),
            };
        }
    }

    /// The logits after the last of `tokens`.
    pub fn logits(&self, tokens: &[u32]) -> Vec<f64> {
        let n = tokens.len();
        let d = self.head_dim;
        let group = self.heads / self.kv_heads;
        let mut xs: Vec<Vec<f64>> = tokens
            .iter()
            .map(|&t| self.embed[t as usize].clone())
            .collect();
        for layer in &self.layers {
            let normed: Vec<Vec<f64>> = xs
                .iter()
                .map(|x| rms_norm(x, &layer.attn_norm, self.eps))
                .collect();
            let mut qs = Vec::new();
            let mut ks = Vec::new();
            let mut vs = Vec::new();
            for (pos, x) in normed.iter().enumerate() {
                let mut q = matvec(&layer.q, x, layer.q_bias.as_ref());
                let mut k = matvec(&layer.k, x, layer.k_bias.as_ref());
                let mut v = matvec(&layer.v, x, layer.v_bias.as_ref());
                for (heads, norm) in [(&mut q, &layer.q_norm), (&mut k, &layer.k_norm)] {
                    if let Some(w) = norm {
                        for head in heads.chunks_exact_mut(d) {
                            let normed = rms_norm(head, w, self.eps);
                            head.copy_from_slice(&normed);
                        }
                    }
                }
                self.rope(&mut q, pos);
                self.rope(&mut k, pos);
                self.stored(&mut k);
                self.stored(&mut v);
                qs.push(q);
                ks.push(k);
                vs.push(v);
            }
            for i in 0..n {
                let mut attn = vec![0.0f64; self.heads * d];
                for h in 0..self.heads {
                    let g = h / group;
                    let q = &qs[i][h * d..(h + 1) * d];
                    let scores: Vec<f64> = (0..=i)
                        .map(|j| {
                            let k = &ks[j][g * d..(g + 1) * d];
                            q.iter().zip(k).map(|(a, b)| a * b).sum::<f64>() / (d as f64).sqrt()
                        })
                        .collect();
                    let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let total: f64 = scores.iter().map(|s| (s - max).exp()).sum();
                    for (j, s) in scores.iter().enumerate() {
                        let w = (s - max).exp() / total;
                        for e in 0..d {
                            attn[h * d + e] += w * vs[j][g * d + e];
                        }
                    }
                }
                let o = matvec(&layer.o, &attn, layer.o_bias.as_ref());
                for (x, o) in xs[i].iter_mut().zip(o) {
                    *x += o;
                }
                let n2 = rms_norm(&xs[i], &layer.ffn_norm, self.eps);
                let down = layer.ffn.apply(&n2);
                for (x, dn) in xs[i].iter_mut().zip(down) {
                    *x += dn;
                }
            }
        }
        let last = rms_norm(&xs[n - 1], &self.final_norm, self.eps);
        matvec(&self.output, &last, None)
    }
}

/// Largest absolute difference between `f32` logits and `f64` reference logits.
pub fn max_abs_diff64(got: &[f32], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    got.iter()
        .zip(want)
        .map(|(g, w)| (f64::from(*g) - w).abs())
        .fold(0.0, f64::max)
}

pub fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

pub fn argmax64(logits: &[f64]) -> u32 {
    let mut best = 0;
    for (i, v) in logits.iter().enumerate() {
        if *v > logits[best] {
            best = i;
        }
    }
    best as u32
}

// ---------------------------------------------------------------------------------------------
// Driving a backend without the real cache
// ---------------------------------------------------------------------------------------------

/// A sequence the driver feeds to a backend.
#[derive(Debug, Clone, Default)]
pub struct Seq {
    /// Every token computed so far.
    pub tokens: Vec<u32>,
    /// The pool slot of each block.
    pub table: Vec<u32>,
    /// The backend's recurrent-state slot, for a model that keeps one (Qwen4).
    pub state_slot: Option<u32>,
}

/// Hands out pool slots in order and builds batches.
pub struct Driver {
    pub block_tokens: u32,
    next_slot: u32,
    pool_slots: u32,
    next_batch: u64,
    pub batch: ExecutionBatch,
    pub result: ExecutionResult,
}

/// What one row of a step is to do.
pub struct Work<'a> {
    pub seq: &'a mut Seq,
    /// New tokens. For a decode row, exactly one.
    pub tokens: &'a [u32],
    pub decode: bool,
}

/// The sequence a draft's decode rows belong to.
pub enum Drafted<'a> {
    /// A sequence with no other row in the batch.
    Seq(&'a mut Seq),
    /// The sequence of `work[i]`: its prefill row and the draft share the batch.
    RowOf(usize),
}

impl Driver {
    pub fn new(block_tokens: u32, pool_slots: u32) -> Driver {
        Driver {
            block_tokens,
            next_slot: 0,
            pool_slots,
            next_batch: 1,
            batch: ExecutionBatch::with_capacity(4096, 64, 4096),
            result: ExecutionResult::with_capacity(64),
        }
    }

    /// Slots handed out so far.
    pub fn slots_used(&self) -> u32 {
        self.next_slot
    }

    fn slot(&mut self) -> u32 {
        assert!(
            self.next_slot < self.pool_slots,
            "the test's pool is too small"
        );
        self.next_slot += 1;
        self.next_slot - 1
    }

    /// Gives `seq` a private copy of its last, partly filled block (what the cache does when a
    /// sequence that shares a tail block appends to it). Returns `(old slot, new slot)`.
    pub fn fork(&mut self, seq: &Seq) -> (Seq, Option<(u32, u32)>) {
        let mut fork = seq.clone();
        let b = self.block_tokens as usize;
        let copied = if seq.tokens.len() % b != 0 {
            let new = self.slot();
            let old = std::mem::replace(fork.table.last_mut().expect("a tail block"), new);
            Some((old, new))
        } else {
            None
        };
        (fork, copied)
    }

    /// Fills the batch with `work` (prefill rows must come first) and appends the tokens to
    /// their sequences. The batch is in `self.batch`.
    pub fn build(&mut self, work: &mut [Work<'_>]) {
        self.build_with_draft(work, None);
    }

    /// As [`build`](Self::build), followed by one decode row per token of `draft.1`, all rows
    /// of the one sequence `draft.0` at consecutive positions. That is how a speculative draft
    /// is checked: row `i` attends over what rows `0..i` of the same batch stored.
    pub fn build_with_draft(
        &mut self,
        work: &mut [Work<'_>],
        draft: Option<(Drafted<'_>, &[u32])>,
    ) {
        let b = self.block_tokens;
        self.batch.clear();
        self.batch.batch_id = self.next_batch;
        self.next_batch += 1;
        for w in work.iter_mut() {
            let first = w.seq.tokens.len() as u32;
            let slots = self.extend(w.seq, w.tokens);
            match w.seq.state_slot {
                Some(state) => self.batch.push_row_with_state(
                    first,
                    w.tokens,
                    &slots,
                    &w.seq.table,
                    w.decode,
                    state,
                ),
                None => self
                    .batch
                    .push_row(first, w.tokens, &slots, &w.seq.table, w.decode),
            }
            .expect("a valid row");
        }
        if let Some((drafted, tokens)) = draft {
            let seq = match drafted {
                Drafted::Seq(seq) => seq,
                Drafted::RowOf(i) => &mut *work[i].seq,
            };
            for token in tokens {
                let first = seq.tokens.len() as u32;
                let slots = self.extend(seq, std::slice::from_ref(token));
                let one = std::slice::from_ref(token);
                match seq.state_slot {
                    Some(state) => self
                        .batch
                        .push_row_with_state(first, one, &slots, &seq.table, true, state),
                    None => self.batch.push_row(first, one, &slots, &seq.table, true),
                }
                .expect("a valid draft row");
            }
        }
        self.batch.validate(b).expect("a valid batch");
    }

    /// Appends `tokens` to `seq`, giving it a new slot at every block boundary. Returns each
    /// token's place in the pool.
    fn extend(&mut self, seq: &mut Seq, tokens: &[u32]) -> Vec<u32> {
        let b = self.block_tokens;
        let first = seq.tokens.len() as u32;
        let mut slots = Vec::with_capacity(tokens.len());
        for (i, &token) in tokens.iter().enumerate() {
            let pos = first + i as u32;
            if pos % b == 0 {
                let slot = self.slot();
                seq.table.push(slot);
            }
            slots.push(seq.table[(pos / b) as usize] * b + pos % b);
            seq.tokens.push(token);
        }
        slots
    }

    /// Builds the batch for `work` and runs it. The result is in `self.result`.
    pub fn run(&mut self, backend: &mut dyn ComputeBackend, work: &mut [Work<'_>]) {
        self.build(work);
        backend
            .execute_batch_into(&self.batch, &mut self.result)
            .expect("execute the batch");
        self.result
            .validate_for(&self.batch)
            .expect("a result for this batch");
    }

    /// Runs `work`, then a draft of `tokens` for `seq` as decode rows of the same batch (see
    /// [`build_with_draft`](Self::build_with_draft)).
    pub fn run_with_draft(
        &mut self,
        backend: &mut dyn ComputeBackend,
        work: &mut [Work<'_>],
        drafted: Drafted<'_>,
        tokens: &[u32],
    ) {
        self.build_with_draft(work, Some((drafted, tokens)));
        backend
            .execute_batch_into(&self.batch, &mut self.result)
            .expect("execute the batch");
        self.result
            .validate_for(&self.batch)
            .expect("a result for this batch");
    }

    /// Feeds `prompt` to a new sequence in one batch, the last token as a decode row. Returns
    /// the sequence; the backend holds the logits of row 1 (row 0 if the prompt is one token).
    pub fn prompt(&mut self, backend: &mut dyn ComputeBackend, prompt: &[u32]) -> Seq {
        let mut seq = Seq::default();
        self.prompt_into(backend, &mut seq, prompt);
        seq
    }

    /// As [`prompt`](Self::prompt), continuing `seq`.
    pub fn prompt_into(&mut self, backend: &mut dyn ComputeBackend, seq: &mut Seq, more: &[u32]) {
        let (body, last) = more.split_at(more.len() - 1);
        if body.is_empty() {
            self.run(
                backend,
                &mut [Work {
                    seq,
                    tokens: last,
                    decode: true,
                }],
            );
        } else {
            // The body goes first, in a batch of its own (`Work` borrows the sequence, so one
            // call cannot hold two rows of it; `run_with_draft` can).
            self.run(
                backend,
                &mut [Work {
                    seq,
                    tokens: body,
                    decode: false,
                }],
            );
            self.run(
                backend,
                &mut [Work {
                    seq,
                    tokens: last,
                    decode: true,
                }],
            );
        }
    }

    /// One decode step of one sequence. Returns the chosen token.
    pub fn decode(&mut self, backend: &mut dyn ComputeBackend, seq: &mut Seq, token: u32) -> u32 {
        self.run(
            backend,
            &mut [Work {
                seq,
                tokens: &[token],
                decode: true,
            }],
        );
        self.result.sampled_tokens[0].1
    }
}

pub fn file_name(path: &Path) -> String {
    path.file_name().unwrap().to_string_lossy().into_owned()
}

// ---------------------------------------------------------------------------------------------
// Driving a backend through the real cache
// ---------------------------------------------------------------------------------------------

use engine_core::{EngineError, Watermarks};
use engine_kv::io::IoEngineKind;
use engine_kv::{HashDomain, KvCache, KvConfig, NvmeConfig, SeqId, SeqStatus, Tier0Store};

#[derive(Debug, Clone)]
pub struct RigOpts {
    pub block_tokens: u32,
    pub tier1_slots: u32,
    /// 0 = no NVMe tier.
    pub nvme_slots: u32,
    pub watermarks: Watermarks,
    pub max_sequences: u32,
}

impl Default for RigOpts {
    fn default() -> Self {
        RigOpts {
            block_tokens: 16,
            tier1_slots: 0,
            nvme_slots: 64,
            watermarks: Watermarks::default(),
            max_sequences: 8,
        }
    }
}

/// One row of a [`CacheRig::step`].
#[derive(Clone, Copy)]
pub struct RigRow<'a> {
    pub seq: SeqId,
    pub tokens: &'a [u32],
    pub decode: bool,
}

/// The cache, a batch and a result: the smallest thing that plays the scheduler's part. Its
/// `step` allocates nothing, so the zero-allocation test can run it under a counting allocator.
pub struct CacheRig<S: Tier0Store> {
    pub cache: KvCache<S>,
    pub batch: ExecutionBatch,
    pub result: ExecutionResult,
    slots: Vec<u32>,
    next_batch: u64,
    _dir: TempDir,
}

impl<S: Tier0Store> CacheRig<S> {
    /// A cache over `store` for blocks of `block_bytes` bytes of `kv_dtype` elements.
    pub fn new(store: S, block_bytes: usize, kv_dtype: KvDtype, opts: &RigOpts) -> CacheRig<S> {
        let dir = tempfile::tempdir().expect("create a temporary directory");
        let nvme = (opts.nvme_slots > 0).then(|| NvmeConfig {
            path: dir.path().join("kv_cache.bin"),
            slots: opts.nvme_slots,
            direct_io: true,
            engine: IoEngineKind::ThreadPool,
            io_depth: 4,
            io_threads: 2,
        });
        let cfg = KvConfig {
            block_tokens: opts.block_tokens,
            block_bytes,
            tier1_slots: opts.tier1_slots,
            pin_tier1: false,
            nvme,
            max_sequences: opts.max_sequences,
            max_blocks_per_seq: 64,
            max_unsealed_tokens: 512,
            watermarks: opts.watermarks,
        };
        let domain = HashDomain::new(1, kv_dtype.hash_tag(), 0, HashDomain::SINGLE_USER_SALT);
        CacheRig {
            cache: KvCache::new(cfg, domain, store).expect("build the cache"),
            batch: ExecutionBatch::with_capacity(1024, 16, 1024),
            result: ExecutionResult::with_capacity(16),
            slots: vec![0; 1024],
            next_batch: 1,
            _dir: dir,
        }
    }

    /// Begins a sequence for `prompt` and waits until every cached block it reuses is back in
    /// tier 0. Returns the handle and how many prompt tokens the cache already had.
    pub fn begin(&mut self, prompt: &[u32]) -> (SeqId, usize) {
        let (seq, matched) = self.cache.begin_sequence(prompt).expect("begin a sequence");
        self.cache.wait_io().expect("restore the reused blocks");
        assert_eq!(self.cache.status(seq).unwrap(), SeqStatus::Ready);
        (seq, matched)
    }

    /// Reserves slots for every row, runs the batch, commits, and lets the cache do its
    /// housekeeping. Prefill rows must come first. Returns an error only for `KvExhausted`
    /// that persists after housekeeping; everything else panics.
    pub fn step(
        &mut self,
        backend: &mut dyn ComputeBackend,
        rows: &[RigRow<'_>],
    ) -> Result<(), EngineError> {
        self.batch.clear();
        self.batch.batch_id = self.next_batch;
        self.next_batch += 1;
        for row in rows {
            let n = row.tokens.len();
            let first = self.cache.len(row.seq).expect("a live sequence") as u32;
            let mut attempts = 0;
            loop {
                match self.cache.append(row.seq, row.tokens, &mut self.slots[..n]) {
                    Ok(()) => break,
                    Err(EngineError::KvExhausted { .. }) if attempts < 8 => {
                        attempts += 1;
                        self.cache.maintain().expect("maintain");
                        self.cache.wait_io().expect("finish the transfers");
                    }
                    Err(e @ EngineError::KvExhausted { .. }) => return Err(e),
                    Err(e) => panic!("append: {e}"),
                }
            }
            self.batch
                .push_row(
                    first,
                    row.tokens,
                    &self.slots[..n],
                    self.cache.block_table(row.seq).expect("a live sequence"),
                    row.decode,
                )
                .expect("a valid row");
        }
        backend
            .execute_batch_into(&self.batch, &mut self.result)
            .expect("execute the batch");
        for row in rows {
            self.cache
                .commit(row.seq, row.tokens.len())
                .expect("commit");
        }
        self.cache.advance_tick();
        self.cache.maintain().expect("maintain");
        Ok(())
    }

    /// Feeds what is left of `prompt` after `matched` tokens: the body as a prefill row in
    /// chunks of `chunk`, the last token as a decode row. The backend then holds the logits of
    /// row 0.
    pub fn feed_prompt(
        &mut self,
        backend: &mut dyn ComputeBackend,
        seq: SeqId,
        prompt: &[u32],
        matched: usize,
        chunk: usize,
    ) {
        let (body, last) = prompt[matched..].split_at(prompt.len() - matched - 1);
        for part in body.chunks(chunk) {
            self.step(
                backend,
                &[RigRow {
                    seq,
                    tokens: part,
                    decode: false,
                }],
            )
            .unwrap();
        }
        self.step(
            backend,
            &[RigRow {
                seq,
                tokens: last,
                decode: true,
            }],
        )
        .unwrap();
    }
}

/// The logits a fresh backend gives for `tokens`, with no cache involved: the plain driver, a
/// prefill of everything but the last token, then the last token.
pub fn fresh_logits(
    backend: &mut dyn ComputeBackend,
    block_tokens: u32,
    pool_slots: u32,
    tokens: &[u32],
) -> Vec<f32> {
    let mut driver = Driver::new(block_tokens, pool_slots);
    driver.prompt(backend, tokens);
    backend
        .logits(driver.batch.num_rows() - 1)
        .expect("logits")
        .to_vec()
}

// ---------------------------------------------------------------------------------------------
// Split sets
// ---------------------------------------------------------------------------------------------

/// A GGUF file cut into a split set the way `llama-gguf-split` lays one out: the first part
/// keeps the whole metadata, and every part has `split.no` and `split.count` (`u16`) and
/// `split.tensors.count` (`i32`). Tensor `i` (in the file's order) goes to part
/// `part_of(i, name)`. The parts are `model-0000k-of-0000n.gguf` in a temporary directory.
pub struct SplitSet {
    pub first: PathBuf,
    pub parts: usize,
    _dir: TempDir,
}

fn read_u32(b: &[u8], at: &mut usize) -> u32 {
    let v = u32::from_le_bytes(b[*at..*at + 4].try_into().unwrap());
    *at += 4;
    v
}

fn read_u64(b: &[u8], at: &mut usize) -> u64 {
    let v = u64::from_le_bytes(b[*at..*at + 8].try_into().unwrap());
    *at += 8;
    v
}

fn skip_str(b: &[u8], at: &mut usize) -> String {
    let n = read_u64(b, at) as usize;
    let s = String::from_utf8(b[*at..*at + n].to_vec()).unwrap();
    *at += n;
    s
}

/// Skips one GGUF metadata value of type `kind`.
fn skip_value(b: &[u8], at: &mut usize, kind: u32) {
    match kind {
        0 | 1 | 7 => *at += 1,
        2 | 3 => *at += 2,
        4..=6 => *at += 4,
        10..=12 => *at += 8,
        8 => {
            skip_str(b, at);
        }
        9 => {
            let inner = read_u32(b, at);
            for _ in 0..read_u64(b, at) {
                skip_value(b, at, inner);
            }
        }
        _ => panic!("GGUF value type {kind}"),
    }
}

pub fn split_gguf(path: &Path, parts: usize, part_of: impl Fn(usize, &str) -> usize) -> SplitSet {
    let bytes = std::fs::read(path).expect("read the model");
    let file = engine_weights::GgufFile::open(path).expect("open the model");
    let mut at = 8;
    let n_tensors = read_u64(&bytes, &mut at) as usize;
    let n_kv = read_u64(&bytes, &mut at);
    let kv_start = at;
    let mut alignment = 32u64;
    for _ in 0..n_kv {
        let key = skip_str(&bytes, &mut at);
        let kind = read_u32(&bytes, &mut at);
        if key == "general.alignment" {
            alignment = u64::from(read_u32(&bytes, &mut { at }));
        }
        assert!(!key.starts_with("split."), "the model is already split");
        skip_value(&bytes, &mut at, kind);
    }
    let kv = &bytes[kv_start..at];
    // Each tensor's information as it is written (name, dimensions, type), less its offset.
    let mut infos: Vec<(String, Vec<u8>)> = Vec::with_capacity(n_tensors);
    for _ in 0..n_tensors {
        let start = at;
        let name = skip_str(&bytes, &mut at);
        let dims = read_u32(&bytes, &mut at);
        at += 8 * dims as usize + 4;
        infos.push((name, bytes[start..at].to_vec()));
        at += 8;
    }
    let dir = tempfile::tempdir().expect("create a temporary directory");
    let name = |k: usize| {
        dir.path()
            .join(format!("model-{:05}-of-{parts:05}.gguf", k + 1))
    };
    let split_kv = |out: &mut Vec<u8>, k: usize| {
        for (key, kind, value) in [
            ("split.no", 2u32, (k as u64).to_le_bytes()[..2].to_vec()),
            ("split.count", 2, (parts as u64).to_le_bytes()[..2].to_vec()),
            (
                "split.tensors.count",
                5,
                (n_tensors as u64).to_le_bytes()[..4].to_vec(),
            ),
        ] {
            put_str(out, key);
            out.extend_from_slice(&kind.to_le_bytes());
            out.extend_from_slice(&value);
        }
    };
    for k in 0..parts {
        let mine: Vec<&(String, Vec<u8>)> = infos
            .iter()
            .enumerate()
            .filter(|(i, (name, _))| part_of(*i, name) == k)
            .map(|(_, t)| t)
            .collect();
        // Later parts carry no `general.alignment`, so they use the default.
        let align = if k == 0 { alignment } else { 32 } as usize;
        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(mine.len() as u64).to_le_bytes());
        let kvs = if k == 0 { n_kv + 3 } else { 3 };
        out.extend_from_slice(&kvs.to_le_bytes());
        if k == 0 {
            out.extend_from_slice(kv);
        }
        split_kv(&mut out, k);
        let mut next = 0usize;
        let mut placed = Vec::with_capacity(mine.len());
        for (name, info) in &mine {
            let data = file.tensor(name).expect("a tensor of the model").data;
            let offset = next.next_multiple_of(align);
            next = offset + data.len();
            out.extend_from_slice(info);
            out.extend_from_slice(&(offset as u64).to_le_bytes());
            placed.push((offset, data));
        }
        let data_start = out.len().next_multiple_of(align);
        out.resize(data_start, 0);
        for (offset, data) in placed {
            out.resize(data_start + offset, 0);
            out.extend_from_slice(data);
        }
        std::fs::write(name(k), out).expect("write a part");
    }
    SplitSet {
        first: name(0),
        parts,
        _dir: dir,
    }
}
