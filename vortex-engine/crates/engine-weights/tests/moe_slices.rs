//! The MoE expert slice index over real files in both layouts: every slice must hold exactly the
//! bytes written for that expert, and its 4 KiB-aligned range must be readable from the file by
//! offset and contain the same bytes.

mod common;

use common::{GgufBuilder, ggml, pattern, write_temp};
use engine_core::DIRECT_IO_ALIGN;
use engine_weights::{ExpertProj, ExpertSlice, GgufFile, MoeSliceIndex, SafetensorsFile};
use std::collections::HashMap;
use std::path::Path;

const LAYERS: u32 = 2;
const EXPERTS: u32 = 4;
const HIDDEN: u64 = 32;
const FF: u64 = 96;

/// A different seed for every (layer, expert, projection).
fn seed(layer: u32, expert: u32, proj: ExpertProj) -> u64 {
    u64::from(layer) * 1000 + u64::from(expert) * 10 + proj as u64
}

fn check_alignment(s: &ExpertSlice) {
    assert_eq!(s.aligned_offset % DIRECT_IO_ALIGN, 0);
    assert_eq!(s.aligned_len % DIRECT_IO_ALIGN, 0);
    assert!(s.aligned_offset <= s.offset);
    assert!(s.aligned_offset + s.aligned_len >= s.offset + s.len);
    assert!(s.lead() < DIRECT_IO_ALIGN);
    // The aligned range is the smallest one: less than a page of slack at each end.
    assert!(s.aligned_offset + s.aligned_len - (s.offset + s.len) < DIRECT_IO_ALIGN);
}

/// Reads the slice's aligned range from the file by offset, as the Direct-I/O path will, and
/// returns the weight bytes found in it.
#[cfg(unix)]
fn read_aligned(path: &Path, s: &ExpertSlice) -> Vec<u8> {
    use std::os::unix::fs::FileExt;
    let file = std::fs::File::open(path).unwrap();
    let mut buf = vec![0u8; s.aligned_len as usize];
    let mut filled = 0;
    // The range may reach past the end of the file; the read then comes back short.
    while filled < buf.len() {
        let n = file
            .read_at(&mut buf[filled..], s.aligned_offset + filled as u64)
            .unwrap();
        if n == 0 {
            break;
        }
        filled += n;
    }
    let lead = s.lead() as usize;
    assert!(
        filled >= lead + s.len as usize,
        "the read did not cover the weights"
    );
    buf[lead..lead + s.len as usize].to_vec()
}

fn check_index(
    index: &MoeSliceIndex,
    mapping: &[u8],
    path: &Path,
    bytes_of: impl Fn(ExpertProj) -> usize,
) {
    assert_eq!((index.num_layers(), index.num_experts()), (LAYERS, EXPERTS));
    assert_eq!(index.slices().len(), (LAYERS * EXPERTS * 3) as usize);
    for layer in 0..LAYERS {
        for expert in 0..EXPERTS {
            let slices = index.expert(layer, expert).unwrap();
            let mut total = 0;
            for proj in ExpertProj::ALL {
                let s = &slices[proj as usize];
                assert_eq!(index.slice(layer, expert, proj), Some(s));
                check_alignment(s);
                let expected = pattern(bytes_of(proj), seed(layer, expert, proj));
                assert_eq!(s.len as usize, expected.len(), "{layer}/{expert}/{proj:?}");
                let start = s.offset as usize;
                assert_eq!(
                    &mapping[start..start + expected.len()],
                    expected,
                    "{layer}/{expert}/{proj:?}"
                );
                #[cfg(unix)]
                assert_eq!(read_aligned(path, s), expected, "{layer}/{expert}/{proj:?}");
                total += s.len;
            }
            assert_eq!(index.expert_bytes(layer, expert), Some(total));
        }
    }
    assert!(index.expert(LAYERS, 0).is_none());
    assert!(index.expert(0, EXPERTS).is_none());
    // No two slices share a byte.
    let mut ranges: Vec<(u64, u64)> = index.slices().iter().map(|s| (s.offset, s.len)).collect();
    ranges.sort_unstable();
    for pair in ranges.windows(2) {
        assert!(pair[0].0 + pair[0].1 <= pair[1].0);
    }
}

/// llama.cpp layout: per layer, three tensors of shape [experts, rows, columns]. Layer 0 is
/// F32 and layer 1 is Q8_0, so both a plain and a block-quantised tensor are sliced.
#[test]
fn stacked_gguf_experts() {
    let per_expert = |layer: u32| -> usize {
        let elements = (HIDDEN * FF) as usize;
        match layer {
            0 => elements * 4,
            // Q8_0: 32 weights in 34 bytes. Both row lengths (32 and 96) are whole blocks.
            _ => elements / 32 * 34,
        }
    };
    let mut builder = GgufBuilder::new()
        .str("general.architecture", "qwen3moe")
        .tensor(
            "token_embd.weight",
            &[50, HIDDEN],
            ggml::F32,
            pattern(50 * 32 * 4, 9001),
        );
    for layer in 0..LAYERS {
        let type_id = if layer == 0 { ggml::F32 } else { ggml::Q8_0 };
        // The router is named like an expert tensor but is not one.
        builder = builder.tensor(
            &format!("blk.{layer}.ffn_gate_inp.weight"),
            &[u64::from(EXPERTS), HIDDEN],
            ggml::F32,
            pattern((u64::from(EXPERTS) * HIDDEN * 4) as usize, 9002),
        );
        for proj in ExpertProj::ALL {
            let (name, rows, cols) = match proj {
                ExpertProj::Gate => ("ffn_gate_exps", FF, HIDDEN),
                ExpertProj::Up => ("ffn_up_exps", FF, HIDDEN),
                ExpertProj::Down => ("ffn_down_exps", HIDDEN, FF),
            };
            let mut data = Vec::new();
            for expert in 0..EXPERTS {
                data.extend(pattern(per_expert(layer), seed(layer, expert, proj)));
            }
            builder = builder.tensor(
                &format!("blk.{layer}.{name}.weight"),
                &[u64::from(EXPERTS), rows, cols],
                type_id,
                data,
            );
        }
    }
    let (_dir, path) = write_temp("tiny-moe.gguf", &builder.build());
    let file = GgufFile::open(&path).unwrap();
    let index = MoeSliceIndex::build(file.entries())
        .unwrap()
        .expect("a MoE model");

    // Layers differ in size, so check each with its own expectation.
    for layer in 0..LAYERS {
        for expert in 0..EXPERTS {
            for proj in ExpertProj::ALL {
                let s = index.slice(layer, expert, proj).unwrap();
                assert_eq!(s.len as usize, per_expert(layer));
                let tensor = file
                    .tensor(&format!(
                        "blk.{layer}.{}.weight",
                        match proj {
                            ExpertProj::Gate => "ffn_gate_exps",
                            ExpertProj::Up => "ffn_up_exps",
                            ExpertProj::Down => "ffn_down_exps",
                        }
                    ))
                    .unwrap();
                assert_eq!(s.offset, tensor.file_offset + u64::from(expert) * s.len);
                check_alignment(s);
                let expected = pattern(s.len as usize, seed(layer, expert, proj));
                let start = s.offset as usize;
                assert_eq!(&file.as_bytes()[start..start + expected.len()], expected);
                #[cfg(unix)]
                assert_eq!(read_aligned(&path, s), expected);
            }
        }
    }
    assert_eq!((index.num_layers(), index.num_experts()), (LAYERS, EXPERTS));
    // GGUF aligns tensors to 32 bytes, so the exact ranges are generally not 4 KiB-aligned.
    assert!(index.slices().iter().any(|s| s.lead() != 0));
}

/// Hugging Face layout: one tensor per expert and projection.
#[test]
fn per_expert_safetensors() {
    let shape_of = |proj: ExpertProj| match proj {
        ExpertProj::Gate | ExpertProj::Up => vec![FF as usize, HIDDEN as usize],
        ExpertProj::Down => vec![HIDDEN as usize, FF as usize],
    };
    let bytes_of = |_proj: ExpertProj| (HIDDEN * FF * 2) as usize; // F16
    let mut named: Vec<(String, Vec<usize>, Vec<u8>)> = vec![(
        "model.embed_tokens.weight".into(),
        vec![50, HIDDEN as usize],
        pattern(50 * 32 * 2, 9001),
    )];
    for layer in 0..LAYERS {
        named.push((
            format!("model.layers.{layer}.mlp.gate.weight"),
            vec![EXPERTS as usize, HIDDEN as usize],
            pattern((u64::from(EXPERTS) * HIDDEN * 2) as usize, 9002),
        ));
        for expert in 0..EXPERTS {
            for proj in ExpertProj::ALL {
                let name = match proj {
                    ExpertProj::Gate => "gate_proj",
                    ExpertProj::Up => "up_proj",
                    ExpertProj::Down => "down_proj",
                };
                named.push((
                    format!("model.layers.{layer}.mlp.experts.{expert}.{name}.weight"),
                    shape_of(proj),
                    pattern(bytes_of(proj), seed(layer, expert, proj)),
                ));
            }
        }
    }
    let views: Vec<(&str, safetensors::tensor::TensorView<'_>)> = named
        .iter()
        .map(|(name, shape, data)| {
            let view =
                safetensors::tensor::TensorView::new(safetensors::Dtype::F16, shape.clone(), data);
            (name.as_str(), view.unwrap())
        })
        .collect();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.safetensors");
    safetensors::serialize_to_file(views, None::<HashMap<String, String>>, &path).unwrap();

    let file = SafetensorsFile::open(&path).unwrap();
    let index = MoeSliceIndex::build(file.entries())
        .unwrap()
        .expect("a MoE model");
    check_index(&index, file.as_bytes(), &path, bytes_of);
    // Each slice is exactly one tensor of the file.
    let s = index.slice(1, 3, ExpertProj::Down).unwrap();
    let tensor = file
        .tensor("model.layers.1.mlp.experts.3.down_proj.weight")
        .unwrap();
    assert_eq!(
        (s.offset, s.len),
        (tensor.file_offset, tensor.data.len() as u64)
    );
}

#[test]
fn dense_models_have_no_index() {
    let bytes = GgufBuilder::new()
        .tensor("token_embd.weight", &[8, 32], ggml::F32, pattern(1024, 1))
        .tensor(
            "blk.0.ffn_gate.weight",
            &[64, 32],
            ggml::F32,
            pattern(8192, 2),
        )
        .build();
    let (_dir, path) = write_temp("dense.gguf", &bytes);
    let file = GgufFile::open(&path).unwrap();
    assert_eq!(MoeSliceIndex::build(file.entries()).unwrap(), None);
}
