//! Gate 1 of `CLAUDE.md`: parse a synthetic tiny model in each format and validate every
//! tensor's shape and dtype.
//!
//! The model is a two-layer transformer with the tensor set and naming of a real Llama-3
//! (GGUF, mixed quantisation as llama.cpp's Q4_K_M files have) and of a real Qwen-2.5
//! (safetensors, with attention biases). Expected byte sizes are written out here by hand
//! instead of being asked of the code under test.

mod common;

use common::{GgufBuilder, ggml, pattern, write_temp};
use engine_core::{ModelArch, ModelConfig};
use engine_weights::{Dtype, GgufFile, SafetensorsFile, TensorView};
use std::collections::HashMap;

const VOCAB: u64 = 96;
const HIDDEN: u64 = 256;
const FF: u64 = 512;
const HEADS: u64 = 4;
const KV_HEADS: u64 = 2;
const HEAD_DIM: u64 = HIDDEN / HEADS;
const KV_DIM: u64 = KV_HEADS * HEAD_DIM;
const LAYERS: u64 = 2;

/// Bytes of a tensor, from the block sizes in ggml's headers (a Q8_0 block is 32 weights in
/// 34 bytes, Q4_0 32 in 18, Q4_K 256 in 144).
fn expected_bytes(dtype: Dtype, shape: &[u64]) -> u64 {
    let elements: u64 = shape.iter().product();
    match dtype {
        Dtype::F32 => elements * 4,
        Dtype::F16 | Dtype::BF16 => elements * 2,
        Dtype::I64 => elements * 8,
        Dtype::Q8_0 => elements / 32 * 34,
        Dtype::Q4_0 => elements / 32 * 18,
        Dtype::Q4_K => elements / 256 * 144,
        other => panic!("no expectation written for {other}"),
    }
}

fn ggml_id(dtype: Dtype) -> u32 {
    match dtype {
        Dtype::F32 => ggml::F32,
        Dtype::F16 => ggml::F16,
        Dtype::Q4_0 => ggml::Q4_0,
        Dtype::Q8_0 => ggml::Q8_0,
        Dtype::Q4_K => ggml::Q4_K,
        other => panic!("no GGUF id written for {other}"),
    }
}

struct Spec {
    name: String,
    shape: Vec<u64>,
    dtype: Dtype,
}

fn spec(name: impl Into<String>, shape: &[u64], dtype: Dtype) -> Spec {
    Spec {
        name: name.into(),
        shape: shape.to_vec(),
        dtype,
    }
}

/// The tensors of a tiny Llama-3, named as llama.cpp names them.
fn llama_gguf_specs() -> Vec<Spec> {
    let mut specs = vec![spec("token_embd.weight", &[VOCAB, HIDDEN], Dtype::F32)];
    for l in 0..LAYERS {
        let p = format!("blk.{l}");
        specs.extend([
            spec(format!("{p}.attn_norm.weight"), &[HIDDEN], Dtype::F32),
            spec(format!("{p}.attn_q.weight"), &[HIDDEN, HIDDEN], Dtype::Q8_0),
            spec(format!("{p}.attn_k.weight"), &[KV_DIM, HIDDEN], Dtype::Q8_0),
            spec(format!("{p}.attn_v.weight"), &[KV_DIM, HIDDEN], Dtype::Q8_0),
            spec(
                format!("{p}.attn_output.weight"),
                &[HIDDEN, HIDDEN],
                Dtype::Q4_0,
            ),
            spec(format!("{p}.ffn_norm.weight"), &[HIDDEN], Dtype::F32),
            spec(format!("{p}.ffn_gate.weight"), &[FF, HIDDEN], Dtype::Q4_K),
            spec(format!("{p}.ffn_up.weight"), &[FF, HIDDEN], Dtype::Q4_K),
            spec(format!("{p}.ffn_down.weight"), &[HIDDEN, FF], Dtype::Q4_K),
        ]);
    }
    specs.push(spec("output_norm.weight", &[HIDDEN], Dtype::F32));
    specs.push(spec("output.weight", &[VOCAB, HIDDEN], Dtype::F16));
    specs
}

fn check_view(view: &TensorView<'_>, s: &Spec, seed: u64, mapping: &[u8]) {
    assert_eq!(view.name, s.name);
    assert_eq!(view.dtype, s.dtype, "{}", s.name);
    assert_eq!(view.shape, s.shape, "{}", s.name);
    let bytes = expected_bytes(s.dtype, &s.shape);
    assert_eq!(view.data.len() as u64, bytes, "{}", s.name);
    assert_eq!(view.data, pattern(bytes as usize, seed), "{}", s.name);
    // Zero-copy: the view points into the mapping at the offset it reports.
    let base = mapping.as_ptr() as usize;
    assert_eq!(
        view.data.as_ptr() as usize,
        base + view.file_offset as usize,
        "{}",
        s.name
    );
    assert!(view.file_offset + bytes <= mapping.len() as u64);
}

#[test]
fn tiny_llama3_gguf() {
    let specs = llama_gguf_specs();
    let tokens: Vec<String> = (0..VOCAB).map(|i| format!("<tok{i}>")).collect();
    let mut builder = GgufBuilder::new()
        .str("general.architecture", "llama")
        .str("general.name", "tiny-llama3")
        .u32("llama.block_count", LAYERS as u32)
        .u32("llama.embedding_length", HIDDEN as u32)
        .u32("llama.feed_forward_length", FF as u32)
        .u32("llama.attention.head_count", HEADS as u32)
        .u32("llama.attention.head_count_kv", KV_HEADS as u32)
        .u32("llama.context_length", 8192)
        .f32("llama.attention.layer_norm_rms_epsilon", 1e-5)
        .f32("llama.rope.freq_base", 500_000.0)
        .str_array("tokenizer.ggml.tokens", &tokens)
        .u32("tokenizer.ggml.bos_token_id", 1)
        .u32("tokenizer.ggml.eos_token_id", 2);
    for (i, s) in specs.iter().enumerate() {
        let bytes = expected_bytes(s.dtype, &s.shape) as usize;
        builder = builder.tensor(
            &s.name,
            &s.shape,
            ggml_id(s.dtype),
            pattern(bytes, i as u64),
        );
    }
    let (_dir, path) = write_temp("tiny-llama3.gguf", &builder.build());

    let file = GgufFile::open(&path).unwrap();
    assert_eq!(file.version(), 3);
    assert_eq!(file.alignment(), 32);
    assert_eq!(file.path(), path);
    assert_eq!(file.file_len(), std::fs::metadata(&path).unwrap().len());
    assert_eq!(file.data_offset() % 32, 0);

    // Every tensor: present, in file order, with the shape, dtype, size and bytes written.
    assert_eq!(file.entries().len(), specs.len());
    assert_eq!(specs.len(), 1 + 9 * LAYERS as usize + 2);
    for (i, s) in specs.iter().enumerate() {
        let view = file
            .tensor(&s.name)
            .unwrap_or_else(|| panic!("{} missing", s.name));
        check_view(&view, s, i as u64, file.as_bytes());
        assert_eq!(
            (view.file_offset - file.data_offset()) % 32,
            0,
            "{}",
            s.name
        );
        let entry = &file.entries()[i];
        assert_eq!(
            (entry.name.as_str(), entry.offset),
            (view.name, view.file_offset)
        );
        assert_eq!(entry.num_elements(), s.shape.iter().product::<u64>());
    }
    let listed: Vec<&str> = file.tensors().map(|v| v.name).collect();
    let wanted: Vec<&str> = specs.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(listed, wanted);
    assert!(file.tensor("blk.2.attn_q.weight").is_none());

    // Tensors do not overlap and stay inside the file.
    let mut previous_end = file.data_offset();
    for e in file.entries() {
        assert!(
            e.offset >= previous_end,
            "{} overlaps its predecessor",
            e.name
        );
        previous_end = e.offset + e.len;
    }
    assert!(previous_end <= file.file_len());

    // The metadata gives the model configuration, and the tensor shapes agree with it.
    let config = ModelConfig::from_gguf(&file).unwrap();
    assert_eq!(config.arch, ModelArch::Llama3);
    assert_eq!(u64::from(config.vocab_size), VOCAB);
    assert_eq!(u64::from(config.hidden_size), HIDDEN);
    assert_eq!(u64::from(config.intermediate_size), FF);
    assert_eq!(u64::from(config.num_layers), LAYERS);
    assert_eq!(u64::from(config.num_attention_heads), HEADS);
    assert_eq!(u64::from(config.num_kv_heads), KV_HEADS);
    assert_eq!(config.max_position_embeddings, 8192);
    assert_eq!(config.rms_norm_eps, 1e-5);
    assert_eq!(config.rope_theta, 500_000.0);
    assert_eq!(
        (config.bos_token_id, config.eos_token_ids.as_slice()),
        (Some(1), &[2][..])
    );
    // `output.weight` exists, so the output projection is not tied; there are no bias tensors.
    assert!(!config.tie_word_embeddings && !config.qkv_bias && !config.o_bias);

    let (vocab, hidden) = (u64::from(config.vocab_size), u64::from(config.hidden_size));
    let kv_dim = u64::from(config.num_kv_heads * config.head_dim());
    let ff = u64::from(config.intermediate_size);
    assert_eq!(
        file.tensor("token_embd.weight").unwrap().shape,
        [vocab, hidden]
    );
    assert_eq!(file.tensor("output.weight").unwrap().shape, [vocab, hidden]);
    for l in 0..config.num_layers {
        let shape = |name: &str| {
            file.tensor(&format!("blk.{l}.{name}"))
                .unwrap()
                .shape
                .to_vec()
        };
        assert_eq!(shape("attn_q.weight"), [hidden, hidden]);
        assert_eq!(shape("attn_k.weight"), [kv_dim, hidden]);
        assert_eq!(shape("attn_v.weight"), [kv_dim, hidden]);
        assert_eq!(shape("attn_output.weight"), [hidden, hidden]);
        assert_eq!(shape("ffn_gate.weight"), [ff, hidden]);
        assert_eq!(shape("ffn_up.weight"), [ff, hidden]);
        assert_eq!(shape("ffn_down.weight"), [hidden, ff]);
        assert_eq!(shape("attn_norm.weight"), [hidden]);
        assert_eq!(shape("ffn_norm.weight"), [hidden]);
    }
}

/// The tensors of a tiny Qwen-2.5, named as `transformers` names them.
fn qwen_safetensors_specs() -> Vec<Spec> {
    let mut specs = vec![spec(
        "model.embed_tokens.weight",
        &[VOCAB, HIDDEN],
        Dtype::BF16,
    )];
    for l in 0..LAYERS {
        let p = format!("model.layers.{l}");
        specs.extend([
            spec(format!("{p}.input_layernorm.weight"), &[HIDDEN], Dtype::F32),
            spec(
                format!("{p}.self_attn.q_proj.weight"),
                &[HIDDEN, HIDDEN],
                Dtype::BF16,
            ),
            spec(format!("{p}.self_attn.q_proj.bias"), &[HIDDEN], Dtype::BF16),
            spec(
                format!("{p}.self_attn.k_proj.weight"),
                &[KV_DIM, HIDDEN],
                Dtype::BF16,
            ),
            spec(format!("{p}.self_attn.k_proj.bias"), &[KV_DIM], Dtype::BF16),
            spec(
                format!("{p}.self_attn.v_proj.weight"),
                &[KV_DIM, HIDDEN],
                Dtype::BF16,
            ),
            spec(format!("{p}.self_attn.v_proj.bias"), &[KV_DIM], Dtype::BF16),
            spec(
                format!("{p}.self_attn.o_proj.weight"),
                &[HIDDEN, HIDDEN],
                Dtype::F16,
            ),
            spec(
                format!("{p}.post_attention_layernorm.weight"),
                &[HIDDEN],
                Dtype::F32,
            ),
            spec(
                format!("{p}.mlp.gate_proj.weight"),
                &[FF, HIDDEN],
                Dtype::F16,
            ),
            spec(format!("{p}.mlp.up_proj.weight"), &[FF, HIDDEN], Dtype::F16),
            spec(
                format!("{p}.mlp.down_proj.weight"),
                &[HIDDEN, FF],
                Dtype::F16,
            ),
        ]);
    }
    specs.push(spec("model.norm.weight", &[HIDDEN], Dtype::F32));
    specs.push(spec("lm_head.weight", &[VOCAB, HIDDEN], Dtype::BF16));
    // Not part of a real checkpoint: a scalar and an integer tensor, to cover those shapes.
    specs.push(spec("extra.step", &[], Dtype::I64));
    specs.push(spec("extra.position_ids", &[1, 8], Dtype::I64));
    specs
}

fn st_dtype(dtype: Dtype) -> safetensors::Dtype {
    match dtype {
        Dtype::F32 => safetensors::Dtype::F32,
        Dtype::F16 => safetensors::Dtype::F16,
        Dtype::BF16 => safetensors::Dtype::BF16,
        Dtype::I64 => safetensors::Dtype::I64,
        other => panic!("no safetensors dtype written for {other}"),
    }
}

#[test]
fn tiny_qwen25_safetensors() {
    let specs = qwen_safetensors_specs();
    let data: Vec<Vec<u8>> = specs
        .iter()
        .enumerate()
        .map(|(i, s)| pattern(expected_bytes(s.dtype, &s.shape) as usize, 1000 + i as u64))
        .collect();
    let views: Vec<(&str, safetensors::tensor::TensorView<'_>)> = specs
        .iter()
        .zip(&data)
        .map(|(s, bytes)| {
            let shape = s.shape.iter().map(|&d| d as usize).collect();
            let view = safetensors::tensor::TensorView::new(st_dtype(s.dtype), shape, bytes);
            (s.name.as_str(), view.unwrap())
        })
        .collect();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.safetensors");
    // Written by the reference implementation, so the reader is tested against a real writer.
    let info = HashMap::from([("format".to_string(), "pt".to_string())]);
    safetensors::serialize_to_file(views, Some(info), &path).unwrap();

    let file = SafetensorsFile::open(&path).unwrap();
    assert_eq!(file.path(), path);
    assert_eq!(file.file_len(), std::fs::metadata(&path).unwrap().len());
    assert_eq!(
        file.metadata().get("format").map(String::as_str),
        Some("pt")
    );
    assert_eq!(file.entries().len(), specs.len());
    assert_eq!(specs.len(), 1 + 12 * LAYERS as usize + 4);

    for (i, s) in specs.iter().enumerate() {
        let view = file
            .tensor(&s.name)
            .unwrap_or_else(|| panic!("{} missing", s.name));
        check_view(&view, s, 1000 + i as u64, file.as_bytes());
    }
    assert!(file.tensor("model.layers.2.mlp.up_proj.weight").is_none());
    assert_eq!(file.tensors().count(), specs.len());

    // Entries are in file order and tile the data section exactly.
    let mut next = file.data_offset();
    for e in file.entries() {
        assert_eq!(e.offset, next, "{}", e.name);
        next += e.len;
    }
    assert_eq!(next, file.file_len());

    // The matching `config.json` gives a configuration the tensor shapes agree with.
    let config = ModelConfig::from_hf_json(&format!(
        r#"{{"model_type": "qwen2", "vocab_size": {VOCAB}, "hidden_size": {HIDDEN},
            "intermediate_size": {FF}, "num_hidden_layers": {LAYERS},
            "num_attention_heads": {HEADS}, "num_key_value_heads": {KV_HEADS},
            "max_position_embeddings": 32768, "rms_norm_eps": 1e-06,
            "rope_theta": 1000000.0, "tie_word_embeddings": false,
            "bos_token_id": 1, "eos_token_id": [2, 3]}}"#
    ))
    .unwrap();
    assert_eq!(config.arch, ModelArch::Qwen25);
    let (vocab, hidden) = (u64::from(config.vocab_size), u64::from(config.hidden_size));
    let kv_dim = u64::from(config.num_kv_heads * config.head_dim());
    let ff = u64::from(config.intermediate_size);
    assert_eq!(
        file.tensor("model.embed_tokens.weight").unwrap().shape,
        [vocab, hidden]
    );
    assert_eq!(
        file.tensor("lm_head.weight").unwrap().shape,
        [vocab, hidden]
    );
    for l in 0..config.num_layers {
        let shape = |name: &str| {
            let name = format!("model.layers.{l}.{name}");
            file.tensor(&name).unwrap().shape.to_vec()
        };
        assert_eq!(shape("self_attn.q_proj.weight"), [hidden, hidden]);
        assert_eq!(shape("self_attn.k_proj.weight"), [kv_dim, hidden]);
        assert_eq!(shape("self_attn.v_proj.weight"), [kv_dim, hidden]);
        assert_eq!(shape("self_attn.o_proj.weight"), [hidden, hidden]);
        assert_eq!(shape("mlp.gate_proj.weight"), [ff, hidden]);
        assert_eq!(shape("mlp.up_proj.weight"), [ff, hidden]);
        assert_eq!(shape("mlp.down_proj.weight"), [hidden, ff]);
        // Qwen-2.5 has biases on q, k and v and none on the output projection.
        assert!(config.qkv_bias && !config.o_bias);
        assert_eq!(shape("self_attn.q_proj.bias"), [hidden]);
        assert_eq!(shape("self_attn.k_proj.bias"), [kv_dim]);
        assert_eq!(shape("self_attn.v_proj.bias"), [kv_dim]);
        assert!(
            file.tensor(&format!("model.layers.{l}.self_attn.o_proj.bias"))
                .is_none()
        );
    }
    // A scalar has an empty shape and one element.
    let step = file.tensor("extra.step").unwrap();
    assert!(step.shape.is_empty());
    assert_eq!(step.data.len(), 8);
}
