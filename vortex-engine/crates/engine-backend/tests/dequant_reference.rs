//! The decoder against llama.cpp's own (`ggml`'s `to_float`), on rows of a real model file.
//!
//! Ignored by default: it needs reference data made outside the test, from a model file and a
//! llama.cpp build. Run it with
//!
//! ```text
//! VORTEX_DEQUANT_REF=<dir> cargo test -p engine-backend --test dequant_reference -- --ignored
//! ```
//!
//! where every subdirectory of `<dir>` holds `blocks.bin` (whole rows of one tensor, as stored),
//! `ref.f32` (ggml's decoding of them, little-endian `f32`) and `type` (the GGUF type id).
//! `scripts/dequant-reference.c` writes them; its header says how to build and run it.

use engine_backend::dequant::dequantize_row;
use engine_weights::Dtype;
use std::path::Path;

fn check(dir: &Path) -> (Dtype, usize, f32, usize) {
    let read = |name: &str| std::fs::read(dir.join(name)).expect("read reference data");
    let id: u32 = String::from_utf8(read("type"))
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    let dtype = Dtype::from_ggml_id(id).expect("a known type id");
    let blocks = read("blocks.bin");
    let want: Vec<f32> = read("ref.f32")
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let mut got = vec![0.0f32; want.len()];
    dequantize_row(dtype, &blocks, &mut got).expect("decode");
    let mut worst = 0.0f32;
    let mut differing = 0;
    for (g, w) in got.iter().zip(&want) {
        if g.to_bits() != w.to_bits() {
            differing += 1;
            worst = worst.max((g - w).abs() / w.abs().max(f32::MIN_POSITIVE));
        }
    }
    (dtype, want.len(), worst, differing)
}

#[test]
#[ignore = "needs reference data: set VORTEX_DEQUANT_REF"]
fn matches_ggml_on_real_rows() {
    let root = std::env::var("VORTEX_DEQUANT_REF").expect("VORTEX_DEQUANT_REF names a directory");
    let mut dirs: Vec<_> = std::fs::read_dir(&root)
        .expect("read the reference directory")
        .map(|e| e.unwrap().path())
        .filter(|p| p.join("ref.f32").exists())
        .collect();
    dirs.sort();
    assert!(!dirs.is_empty(), "no reference data under {root}");
    for dir in dirs {
        let (dtype, n, worst, differing) = check(&dir);
        println!(
            "{}: {dtype}, {n} values, {differing} not bit-identical, worst relative difference {worst:e}",
            dir.file_name().unwrap().to_string_lossy()
        );
        assert_eq!(differing, 0, "{}: {dtype} differs from ggml", dir.display());
    }
}
