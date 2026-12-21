//! What the recipes build: the list of layers a model file becomes.

mod common;

use common::*;
use engine_backend::{Connect, FeedForward, Head, Mixer, ModelWeights, Residual};
use engine_core::ModelArch;
use engine_weights::Dtype;

fn layers_of(w: &ModelWeights) -> Vec<(u32, bool, bool)> {
    w.layers()
        .iter()
        .map(|l| match (&l.mixer_in, &l.mixer, &l.ffn_in, &l.ffn) {
            (
                Connect::Norm(attn_norm),
                Mixer::Attention(a),
                Connect::Norm(ffn_norm),
                FeedForward::SwiGlu(f),
            ) => {
                assert_eq!(attn_norm.len(), w.config().hidden_size as usize);
                assert_eq!(ffn_norm.len(), w.config().hidden_size as usize);
                assert_eq!(
                    (f.gate.rows, f.up.rows, f.down.cols),
                    (
                        w.config().intermediate_size as usize,
                        w.config().intermediate_size as usize,
                        w.config().intermediate_size as usize
                    )
                );
                (a.kv_layer, a.q_bias.is_some(), a.o_bias.is_some())
            }
            _ => panic!("a dense layer"),
        })
        .collect()
}

#[test]
fn qwen3_adds_head_norms_and_wider_queries() {
    let w = write_gguf(&TinySpec::small(ModelArch::Qwen3, Dtype::Q8_0)).open();
    let (hidden, q_dim) = (64, 128);
    for (i, layer) in w.layers().iter().enumerate() {
        let Mixer::Attention(a) = &layer.mixer else {
            panic!("an attention layer");
        };
        assert_eq!(
            (a.q.rows, a.q.cols, a.o.rows, a.o.cols),
            (q_dim, hidden, hidden, q_dim)
        );
        assert_eq!(a.q_norm.as_ref().map(Vec::len), Some(32));
        assert_eq!(a.k_norm.as_ref().map(Vec::len), Some(32));
        assert!(a.q_bias.is_none() && a.kv_layer == i as u32);
        assert!(matches!(layer.ffn, FeedForward::SwiGlu(_)));
    }
    // The older families have none.
    let w = write_gguf(&TinySpec::small(ModelArch::Qwen25, Dtype::Q8_0)).open();
    let Mixer::Attention(a) = &w.layers()[0].mixer else {
        panic!("an attention layer");
    };
    assert!(a.q_norm.is_none() && a.k_norm.is_none());
}

#[test]
fn qwen3moe_slices_its_experts_out_of_one_tensor() {
    let spec = TinySpec::small(ModelArch::Qwen3Moe, Dtype::Q8_0);
    let w = write_gguf(&spec).open();
    for layer in w.layers() {
        let FeedForward::Moe(m) = &layer.ffn else {
            panic!("every qwen3moe layer has experts");
        };
        assert_eq!((m.router.rows, m.router.cols), (6, 64));
        assert_eq!((m.experts.len(), m.experts_per_token), (6, 2));
        assert!(m.normalize_weights && m.weights_scale == 1.0);
        // Expert e is the e-th slice of each tensor: consecutive, without gaps.
        for pair in m.experts.windows(2) {
            for (a, b) in pair[0].matrices().zip(pair[1].matrices()) {
                assert_eq!((a.rows, a.cols, a.dtype), (b.rows, b.cols, b.dtype));
                assert_eq!(b.offset, a.offset + a.len_bytes());
            }
        }
        let e = &m.experts[0];
        assert_eq!(
            (e.gate.rows, e.gate.cols, e.down.rows, e.down.cols),
            (32, 64, 64, 32)
        );
    }
    // Every matrix is listed once: the embedding, then per layer 4 + router + 3 per expert,
    // then the output.
    assert_eq!(w.matrices().count(), 1 + 2 * (4 + 1 + 3 * 6) + 1);
}

#[test]
fn the_dense_recipe_makes_attention_and_swiglu_layers() {
    // Llama: no biases. Each layer keeps its keys and values in its own cache layer.
    let w = write_gguf(&TinySpec::small(ModelArch::Llama3, Dtype::Q8_0)).open();
    assert_eq!(w.residual(), Residual::Single);
    assert_eq!(layers_of(&w), [(0, false, false), (1, false, false)]);
    let Head::Norm(final_norm) = w.head() else {
        panic!("a final norm");
    };
    assert_eq!(final_norm.len(), w.config().hidden_size as usize);

    // Qwen 2: biases on the query, key and value projections, none on the output.
    let w = write_gguf(&TinySpec::small(ModelArch::Qwen25, Dtype::Q8_0)).open();
    assert_eq!(layers_of(&w), [(0, true, false), (1, true, false)]);
    for layer in w.layers() {
        let Mixer::Attention(a) = &layer.mixer else {
            panic!("an attention layer");
        };
        assert!(a.k_bias.is_some() && a.v_bias.is_some());
    }

    // The same recipe reads Hugging Face's names.
    let w = write_safetensors(&TinySpec::small(ModelArch::Llama3, Dtype::F32)).open();
    assert_eq!(w.format(), "safetensors");
    assert_eq!(layers_of(&w), [(0, false, false), (1, false, false)]);
}

#[test]
fn every_matrix_is_listed_once_in_the_order_of_the_pass() {
    let w = write_gguf(&TinySpec::small(ModelArch::Llama3, Dtype::Q8_0)).open();
    let offsets: Vec<usize> = w.matrices().map(|m| m.offset).collect();
    let mut want = vec![w.embed().offset];
    for layer in w.layers() {
        want.extend(layer.matrices().map(|m| m.offset));
    }
    want.push(w.output().offset);
    assert_eq!(offsets, want);
    // Seven matrices a layer: query, key, value, output; gate, up, down.
    assert_eq!(want.len(), 1 + 2 * 7 + 1);
}
