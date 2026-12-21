//! Records the logits of a fixed run, or checks them against a recording bit for bit. Not run by
//! default. It is how a change meant to leave every output alone (a restructuring) is proved to
//! have done so: record on the commit before, check on the commit after.
//!
//! ```text
//! VORTEX_LOGITS_DIR=<dir> VORTEX_LOGITS_MODE=record|check \
//!     [VORTEX_TEST_MODEL=<file.gguf>] [VORTEX_VULKAN_LOADER=<libvulkan>] \
//!     cargo test --release -p engine-backend --test logits_record -- --ignored --nocapture
//! ```
//!
//! The run: three sequences, two prefilled together, then mixed batches of prefill and decode
//! rows, a speculative draft (several decode rows of one sequence) and plain decode steps. The
//! tokens are fixed in advance, not chosen from the logits, so a difference shows where it
//! starts and does not steer what follows. Every decode row's logits are kept, in order.
//!
//! It runs on every tiny model of `common` (both architectures, every supported weight format, a
//! safetensors model and one with a tied output), with `f32` and half-float keys and values; on
//! the CPU (its best SIMD level and scalar), Metal on macOS, and Vulkan when a loader is found;
//! and on `VORTEX_TEST_MODEL` if it is set. One file per case: `<backend>-<model>-<kv>.f32`.

mod common;

use common::*;
use engine_backend::cpu::{CpuBackend, SimdLevel};
use engine_backend::dequant::SUPPORTED_WEIGHT_DTYPES;
use engine_backend::{BackendOptions, ComputeBackend, KvDtype, KvLayout, ModelWeights};
use engine_core::ModelArch;
use std::path::{Path, PathBuf};
use std::sync::Arc;

type Build = fn(Arc<ModelWeights>, BackendOptions) -> engine_core::Result<Box<dyn ComputeBackend>>;

const SLOTS: u32 = 64;

fn backends() -> Vec<(&'static str, Build)> {
    let mut list: Vec<(&'static str, Build)> = vec![
        ("cpu", |w, o| Ok(Box::new(CpuBackend::new(w, o)?))),
        ("cpu-scalar", |w, o| {
            Ok(Box::new(CpuBackend::with_simd(w, o, SimdLevel::Scalar)?))
        }),
    ];
    #[cfg(target_os = "macos")]
    list.push(("metal", |w, o| {
        Ok(Box::new(engine_backend::metal::MetalBackend::new(w, o)?))
    }));
    if std::env::var_os("VORTEX_VULKAN_LOADER").is_some() || cfg!(target_os = "linux") {
        list.push(("vulkan", |w, o| {
            Ok(Box::new(engine_backend::vulkan::VulkanBackend::new(w, o)?))
        }));
    }
    list
}

/// The fixed run; returns every decode row's logits, in order.
fn run(backend: &mut dyn ComputeBackend, weights: &ModelWeights, kv: KvDtype) -> Vec<f32> {
    let vocab = weights.config().vocab_size;
    let block_bytes = KvLayout::for_model(weights.config(), 16, kv)
        .unwrap()
        .block_bytes();
    backend.alloc_kv_pool(SLOTS as usize, block_bytes).unwrap();
    let mut driver = Driver::new(16, SLOTS);
    let mut rng = Rng::new(2027);
    let vocab = vocab.min(30_000);
    let (pa, pb, pc) = (
        rng.tokens(39, vocab),
        rng.tokens(6, vocab),
        rng.tokens(21, vocab),
    );
    let (mut a, mut b, mut c) = (Seq::default(), Seq::default(), Seq::default());
    let mut out = Vec::new();
    let keep = |driver: &Driver, backend: &dyn ComputeBackend, out: &mut Vec<f32>| {
        let rows = driver.batch.num_rows();
        let decode = driver.batch.num_decode_seqs as usize;
        for row in rows - decode..rows {
            out.extend_from_slice(backend.logits(row).expect("decode-row logits"));
        }
    };

    // Two prompts' bodies together, no decode row.
    driver.run(
        backend,
        &mut [
            Work {
                seq: &mut a,
                tokens: &pa[..38],
                decode: false,
            },
            Work {
                seq: &mut b,
                tokens: &pb[..5],
                decode: false,
            },
        ],
    );
    keep(&driver, backend, &mut out);
    // A third prompt's body beside the first two's last tokens.
    driver.run(
        backend,
        &mut [
            Work {
                seq: &mut c,
                tokens: &pc[..20],
                decode: false,
            },
            Work {
                seq: &mut a,
                tokens: &pa[38..],
                decode: true,
            },
            Work {
                seq: &mut b,
                tokens: &pb[5..],
                decode: true,
            },
        ],
    );
    keep(&driver, backend, &mut out);
    // The third's last token, with a draft of four for the first.
    let draft = rng.tokens(4, vocab);
    driver.run_with_draft(
        backend,
        &mut [Work {
            seq: &mut c,
            tokens: &pc[20..],
            decode: true,
        }],
        Drafted::Seq(&mut a),
        &draft,
    );
    keep(&driver, backend, &mut out);
    // Decode steps, crossing block boundaries.
    for _ in 0..14 {
        let t = rng.tokens(3, vocab);
        driver.run(
            backend,
            &mut [
                Work {
                    seq: &mut a,
                    tokens: &t[0..1],
                    decode: true,
                },
                Work {
                    seq: &mut b,
                    tokens: &t[1..2],
                    decode: true,
                },
                Work {
                    seq: &mut c,
                    tokens: &t[2..3],
                    decode: true,
                },
            ],
        );
        keep(&driver, backend, &mut out);
    }
    out
}

fn bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Records or checks one case. Returns `false` on a mismatch, after saying where.
fn case(dir: &Path, record: bool, name: &str, logits: &[f32]) -> bool {
    let path = dir.join(format!("{name}.f32"));
    if record {
        std::fs::write(&path, bytes(logits)).unwrap();
        return true;
    }
    let want = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let got = bytes(logits);
    if want == got {
        return true;
    }
    let want: Vec<f32> = want
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let first = want
        .iter()
        .zip(logits)
        .position(|(w, g)| w.to_bits() != g.to_bits());
    let differ = want
        .iter()
        .zip(logits)
        .filter(|(w, g)| w.to_bits() != g.to_bits())
        .count();
    println!(
        "MISMATCH {name}: {} values recorded, {} now; {differ} differ, the first at {first:?}; \
         largest difference {:e}",
        want.len(),
        logits.len(),
        if want.len() == logits.len() {
            max_abs_diff(logits, &want)
        } else {
            f32::NAN
        }
    );
    false
}

#[test]
#[ignore = "needs VORTEX_LOGITS_DIR and VORTEX_LOGITS_MODE=record|check"]
fn record_or_check_logits() {
    let dir = PathBuf::from(std::env::var("VORTEX_LOGITS_DIR").expect("set VORTEX_LOGITS_DIR"));
    let record = match std::env::var("VORTEX_LOGITS_MODE").as_deref() {
        Ok("record") => true,
        Ok("check") => false,
        other => panic!("VORTEX_LOGITS_MODE must be record or check, not {other:?}"),
    };
    std::fs::create_dir_all(&dir).unwrap();

    let mut models: Vec<(String, TinyModel)> = Vec::new();
    for arch in [ModelArch::Llama3, ModelArch::Qwen25] {
        for dtype in SUPPORTED_WEIGHT_DTYPES {
            let spec = TinySpec::for_dtype(arch, dtype);
            models.push((format!("{}-{dtype}", arch.id()), write_gguf(&spec)));
        }
        let st = TinySpec::small(arch, engine_weights::Dtype::F32);
        models.push((format!("{}-safetensors", arch.id()), write_safetensors(&st)));
    }
    let tied = TinySpec {
        tied: true,
        ..TinySpec::small(ModelArch::Llama3, engine_weights::Dtype::Q8_0)
    };
    models.push(("llama-tied".into(), write_gguf(&tied)));

    let mut opened: Vec<(String, Arc<ModelWeights>)> = models
        .iter()
        .map(|(name, m)| (name.clone(), Arc::new(m.open())))
        .collect();
    if let Some(path) = std::env::var_os("VORTEX_TEST_MODEL") {
        let weights = ModelWeights::open(Path::new(&path)).unwrap();
        opened.push(("real".into(), Arc::new(weights)));
    }

    let (mut cases, mut bad, mut values) = (0, 0, 0usize);
    for (backend_name, build) in backends() {
        for (model_name, weights) in &opened {
            for kv in [KvDtype::F32, KvDtype::F16] {
                let opts = BackendOptions {
                    block_tokens: 16,
                    kv_dtype: kv,
                    max_batch_tokens: 128,
                    max_batch_rows: 8,
                    max_context: 128,
                    state_slots: 0,
                };
                let mut be = build(weights.clone(), opts)
                    .unwrap_or_else(|e| panic!("{backend_name} on {model_name}: {e}"));
                let logits = run(be.as_mut(), weights, kv);
                let name = format!("{backend_name}-{model_name}-{kv:?}");
                cases += 1;
                values += logits.len();
                if !case(&dir, record, &name, &logits) {
                    bad += 1;
                }
            }
        }
    }
    println!(
        "{} {cases} cases, {values} logits: {bad} mismatched",
        if record { "recorded" } else { "checked" }
    );
    assert_eq!(bad, 0, "{bad} of {cases} cases differ from the recording");
}
