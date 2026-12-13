//! What the recipes build: the list of layers a model file becomes.

mod common;

use common::*;
use engine_backend::{FeedForward, Mixer, ModelWeights, Residual};
use engine_core::ModelArch;
use engine_weights::Dtype;

fn layers_of(w: &ModelWeights) -> Vec<(u32, bool, bool)> {
    w.layers()
        .iter()
        .map(|l| match (&l.mixer, &l.ffn) {
            (Mixer::Attention(a), FeedForward::SwiGlu(f)) => {
                assert_eq!(a.norm.len(), w.config().hidden_size as usize);
                assert_eq!(f.norm.len(), w.config().hidden_size as usize);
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
        })
        .collect()
}

#[test]
fn the_dense_recipe_makes_attention_and_swiglu_layers() {
    // Llama: no biases. Each layer keeps its keys and values in its own cache layer.
    let w = write_gguf(&TinySpec::small(ModelArch::Llama3, Dtype::Q8_0)).open();
    assert_eq!(w.residual(), Residual::Single);
    assert_eq!(layers_of(&w), [(0, false, false), (1, false, false)]);

    // Qwen 2: biases on the query, key and value projections, none on the output.
    let w = write_gguf(&TinySpec::small(ModelArch::Qwen25, Dtype::Q8_0)).open();
    assert_eq!(layers_of(&w), [(0, true, false), (1, true, false)]);
    for layer in w.layers() {
        let Mixer::Attention(a) = &layer.mixer;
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
