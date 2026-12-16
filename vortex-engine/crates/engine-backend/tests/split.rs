//! A model in a split GGUF set: the CPU and Metal backends read each matrix from the file that
//! holds it, and give bit for bit what they give for the same model in one file. The Vulkan
//! backend, which addresses weights in the first file only, refuses a model with a matrix in
//! another file by name (stage 7 of docs/MODEL_SUPPORT_PLAN.md) and accepts one whose later
//! files hold only vectors.

mod common;

use common::qwen4::{Qwen4Spec, TOP_K, fixture_engine, write_qwen4};
use common::*;
use engine_backend::cpu::{CpuBackend, SimdLevel};
use engine_backend::{BackendOptions, ComputeBackend, KvDtype, ModelWeights};
use engine_core::ModelArch;
use engine_weights::Dtype;
use std::path::Path;
use std::sync::Arc;

fn options() -> BackendOptions {
    BackendOptions {
        block_tokens: 16,
        kv_dtype: KvDtype::F16,
        max_batch_tokens: 64,
        max_batch_rows: 4,
        max_context: 128,
        state_slots: 0,
    }
}

/// The logits of a 40-token prompt and six decode steps.
fn logits(weights: Arc<ModelWeights>, level: SimdLevel) -> Vec<f32> {
    let mut be = CpuBackend::with_simd(weights.clone(), options(), level).unwrap();
    let bytes = be.kv_layout().block_bytes();
    be.alloc_kv_pool(16, bytes).unwrap();
    prompt_and_decode(&mut be, &weights)
}

/// As [`logits`], on Metal.
#[cfg(target_os = "macos")]
fn metal_logits(weights: Arc<ModelWeights>) -> Vec<f32> {
    let mut be = engine_backend::metal::MetalBackend::new(weights.clone(), options()).unwrap();
    let bytes = be.kv_layout().block_bytes();
    be.alloc_kv_pool(16, bytes).unwrap();
    prompt_and_decode(&mut be, &weights)
}

fn prompt_and_decode(be: &mut dyn ComputeBackend, weights: &ModelWeights) -> Vec<f32> {
    let vocab = weights.config().vocab_size;
    let mut driver = Driver::new(16, 16);
    let prompt = Rng::new(5).tokens(40, vocab);
    let mut seq = driver.prompt(be, &prompt);
    let mut out = be.logits(0).unwrap().to_vec();
    for t in Rng::new(6).tokens(6, vocab) {
        driver.decode(be, &mut seq, t);
        out.extend_from_slice(be.logits(0).unwrap());
    }
    out
}

fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// Opens a split set of `parts` files and checks that its matrices hold the bytes of the
/// one-file model's. Returns the model and the files that hold a matrix.
fn open_split(one: &ModelWeights, first: &Path, parts: u32) -> (Arc<ModelWeights>, Vec<u32>) {
    let split = ModelWeights::open(first).expect("a split set opens");
    let mut used: Vec<u32> = split.matrices().map(|m| m.part).collect();
    used.sort_unstable();
    used.dedup();
    assert!(used.iter().all(|&p| p < parts), "{used:?} of {parts}");
    for (a, b) in one.matrices().zip(split.matrices()) {
        assert_eq!((a.dtype, a.rows, a.cols), (b.dtype, b.rows, b.cols));
        assert_eq!(one.matrix_bytes(a), split.matrix_bytes(b));
        assert_eq!(one.row_bytes(a, a.rows - 1), split.row_bytes(b, b.rows - 1));
    }
    (Arc::new(split), used)
}

#[test]
fn a_split_set_gives_what_one_file_gives() {
    for dtype in [Dtype::Q8_0, Dtype::Q4_K, Dtype::F16] {
        let model = write_gguf(&TinySpec::for_dtype(ModelArch::Qwen25, dtype));
        let one = Arc::new(model.open());
        let set = split_gguf(&model.path, 3, |i, _| i % 3);
        let (split, used) = open_split(&one, &set.first, 3);
        assert_eq!(used, [0, 1, 2], "matrices in every file");
        for level in [SimdLevel::best(), SimdLevel::Scalar] {
            let want = logits(one.clone(), level);
            assert!(
                same_bits(&logits(split.clone(), level), &want),
                "{dtype}, {level:?}: the split set's logits differ"
            );
        }
        #[cfg(target_os = "macos")]
        assert!(
            same_bits(&metal_logits(split.clone()), &metal_logits(one.clone())),
            "{dtype}, Metal: the split set's logits differ"
        );
    }
}

/// The tiny Qwen4 laid out as the real file is (its n-gram table alone in the second file),
/// and spread over three: the forward pass is unchanged.
#[test]
fn a_split_qwen4_gives_what_one_file_gives() {
    let model = write_qwen4(&Qwen4Spec::joined());
    let one = Arc::new(model.open());
    let opts = BackendOptions {
        kv_dtype: KvDtype::F32,
        max_context: TOP_K as usize,
        state_slots: 2,
        ..options()
    };
    let run = |weights: Arc<ModelWeights>| {
        let mut be = CpuBackend::with_simd(weights, opts, SimdLevel::best()).unwrap();
        let bytes = be.kv_layout().block_bytes();
        be.alloc_kv_pool(8, bytes).unwrap();
        let logits = fixture_engine(&mut be);
        // The n-gram table's rows are hinted in the file that holds them.
        let hints = be.row_advice();
        assert!(hints.ngram_rows > 0 && hints.embed_rows > 0, "{hints:?}");
        assert_eq!(hints.failures, 0, "{hints:?}");
        logits
    };
    let want = run(one.clone());
    #[cfg(target_os = "macos")]
    let metal_run = |weights: Arc<ModelWeights>| {
        let mut be = engine_backend::metal::MetalBackend::new(weights, opts).unwrap();
        let bytes = be.kv_layout().block_bytes();
        be.alloc_kv_pool(8, bytes).unwrap();
        let logits = fixture_engine(&mut be);
        let hints = be.row_advice();
        assert!(hints.ngram_rows > 0 && hints.embed_rows > 0, "{hints:?}");
        assert_eq!(hints.failures, 0, "{hints:?}");
        logits
    };
    #[cfg(target_os = "macos")]
    let metal_want = metal_run(one.clone());
    let like_the_real_file = split_gguf(&model.path, 2, |_, name| {
        usize::from(name == "per_layer_token_embd.weight")
    });
    let spread = split_gguf(&model.path, 3, |i, _| i % 3);
    for (set, parts) in [(&like_the_real_file, 2), (&spread, 3)] {
        let (split, used) = open_split(&one, &set.first, parts);
        assert_eq!(
            used,
            (0..parts).collect::<Vec<_>>(),
            "matrices in every file"
        );
        #[cfg(target_os = "macos")]
        assert!(
            same_bits(&metal_run(split.clone()), &metal_want),
            "Metal, {parts} files"
        );
        assert!(same_bits(&run(split), &want), "{parts} files");
    }
}

/// Vulkan refuses a matrix outside the first file by name, and runs a set whose later files
/// hold only vectors; Metal runs both.
#[test]
fn vulkan_refuses_a_matrix_outside_the_first_file_by_name() {
    let model = write_gguf(&TinySpec::for_dtype(ModelArch::Qwen25, Dtype::Q8_0));
    let spread = split_gguf(&model.path, 2, |i, _| i % 2);
    let vectors_apart = split_gguf(&model.path, 2, |_, name| usize::from(name.contains("norm")));
    let spread = Arc::new(ModelWeights::open(&spread.first).unwrap());
    let vectors_apart = Arc::new(ModelWeights::open(&vectors_apart.first).unwrap());
    let why = "matrices in a later file of a split GGUF set";
    assert_eq!(spread.cpu_only(), Some(why));
    assert_eq!(vectors_apart.cpu_only(), None);
    #[cfg(target_os = "macos")]
    {
        use engine_backend::metal::MetalBackend;
        assert!(MetalBackend::new(spread.clone(), options()).is_ok());
        assert!(MetalBackend::new(vectors_apart.clone(), options()).is_ok());
    }
    if std::env::var_os("VORTEX_VULKAN_LOADER").is_some() || cfg!(target_os = "linux") {
        use engine_backend::vulkan::VulkanBackend;
        let err = VulkanBackend::new(spread.clone(), options())
            .err()
            .expect("Vulkan refuses");
        assert!(err.to_string().contains(why), "{err}");
        assert!(VulkanBackend::new(vectors_apart.clone(), options()).is_ok());
    }
    let _ = (&spread, &vectors_apart);
}

/// The test kit's splitter against llama.cpp's own: the same model cut by `llama-gguf-split`
/// opens, and every matrix holds the one file's bytes.
///
/// `VORTEX_GGUF_SPLIT=<llama.cpp's llama-gguf-split> cargo test --release -p engine-backend
/// --test split -- --ignored`
#[test]
#[ignore = "needs VORTEX_GGUF_SPLIT=<llama-gguf-split>"]
fn a_set_cut_by_llama_cpp_gives_what_one_file_gives() {
    let tool = std::env::var("VORTEX_GGUF_SPLIT").expect("set VORTEX_GGUF_SPLIT");
    for model in [
        write_gguf(&TinySpec::for_dtype(ModelArch::Qwen25, Dtype::Q4_K)).path,
        write_qwen4(&Qwen4Spec::joined()).path,
    ] {
        let dir = tempfile::tempdir().unwrap();
        let prefix = dir.path().join("cut");
        let status = std::process::Command::new(&tool)
            .args(["--split", "--split-max-tensors", "7"])
            .arg(&model)
            .arg(&prefix)
            .stdout(std::process::Stdio::null())
            .status()
            .unwrap();
        assert!(status.success(), "{tool} failed");
        let mut parts: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect();
        parts.sort();
        assert!(parts.len() >= 3, "{parts:?}");
        let one = ModelWeights::open(&model).unwrap();
        let (split, used) = open_split(&one, &parts[0], parts.len() as u32);
        assert!(used.len() >= 2, "matrices in more than one file: {used:?}");
        let _ = split;
        println!(
            "{}: {} files from llama-gguf-split open, matrices in files {used:?}",
            model.display(),
            parts.len()
        );
    }
}
