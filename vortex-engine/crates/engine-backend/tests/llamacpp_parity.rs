//! The CPU backend against llama.cpp on tiny random models of every recipe. Not run by default:
//! it needs `scripts/llamacpp-logits.c` built against a llama.cpp build tree (its header says
//! how).
//!
//! ```text
//! VORTEX_LLAMACPP_LOGITS=<built llamacpp-logits> cargo test --release -p engine-backend \
//!     --test llamacpp_parity -- --ignored --nocapture
//! ```
//!
//! Each model is written as a GGUF with f32 weights (so llama.cpp multiplies by the weights as
//! they are, without rounding its activations), and a vocabulary of `no_vocab` that llama.cpp
//! accepts in place of a tokenizer. Two more have every matrix in Q5_K or IQ4_NL, the formats
//! only the CPU multiplies. For a quantised matrix llama.cpp rounds the activations to 8 bits
//! first (ggml's `vec_dot_type`: Q8_K for the K formats, Q8_0 for IQ4_NL), and the engine does
//! not, so their logits differ by about `3e-2` (as much as for Q4_K, Q6_K and Q8_0, checked on
//! 2026-12-14). They are held to [`QUANTISED_TOLERANCE`], which still catches a wrong decoder;
//! the decoders themselves match ggml bit for bit (`tests/dequant_reference.rs`). One schedule of batches is run on both: two prompts
//! prefilled together, a third prompt's body beside the first two's decode rows, a speculative
//! draft (several decode rows of one sequence) and decode steps of three sequences. The tokens
//! are fixed in advance. Every decode row's logits are compared; the bar is `1e-4`, with keys
//! and values stored in f32 on both sides.
//!
//! Qwen4 (`qwen4exp`) is checked the same way on two tiny models (`common::qwen4`), one with the
//! converters' combined tensors and one with separate ones. Each sequence keeps its recurrent
//! state in a slot of its own, and every ninth token is the n-gram hash's end-of-sequence
//! token, so that the hash's window is cut as well as filled.

mod common;

use common::*;
use engine_backend::cpu::{CpuBackend, SimdLevel};
use engine_backend::{BackendOptions, ComputeBackend, KvDtype, KvLayout, ModelWeights};
use engine_core::ModelArch;
use engine_weights::Dtype;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const TOLERANCE: f32 = 1e-4;
/// The bar for a model with quantised matrices: llama.cpp rounds its activations for them.
const QUANTISED_TOLERANCE: f32 = 1e-1;
const SLOTS: u32 = 64;

/// One row of a step: which sequence, how many new tokens, and whether it is a decode row.
#[derive(Clone, Copy)]
struct Row {
    seq: usize,
    tokens: usize,
    decode: bool,
}

/// One batch, or a batch with a draft: `draft` decode rows of sequence `draft_seq` follow the
/// rows.
struct Step {
    rows: Vec<Row>,
    draft: Option<(usize, usize)>,
}

fn schedule() -> Vec<Step> {
    let row = |seq, tokens, decode| Row {
        seq,
        tokens,
        decode,
    };
    let mut steps = vec![
        // Two prompts' bodies together.
        Step {
            rows: vec![row(0, 20, false), row(1, 5, false)],
            draft: None,
        },
        // A third prompt's body beside the first two's last tokens.
        Step {
            rows: vec![row(2, 11, false), row(0, 1, true), row(1, 1, true)],
            draft: None,
        },
        // The third's last token, then a draft of three for the first.
        Step {
            rows: vec![row(2, 1, true)],
            draft: Some((0, 3)),
        },
    ];
    for _ in 0..6 {
        steps.push(Step {
            rows: vec![row(0, 1, true), row(1, 1, true), row(2, 1, true)],
            draft: None,
        });
    }
    steps
}

/// Runs the schedule on the CPU backend. Returns every decode row's logits and the schedule in
/// the tool's format (`token,position,sequence,out` per entry, a batch per line). With `eos`,
/// every ninth token of the schedule is that token, and each sequence has a state slot.
fn run_engine(
    weights: &Arc<ModelWeights>,
    simd: Option<SimdLevel>,
    eos: Option<u32>,
) -> (Vec<f32>, String) {
    let opts = BackendOptions {
        block_tokens: 16,
        kv_dtype: KvDtype::F32,
        max_batch_tokens: 128,
        max_batch_rows: 8,
        max_context: 128,
        state_slots: if eos.is_some() { 3 } else { 0 },
    };
    let mut be = match simd {
        Some(level) => CpuBackend::with_simd(weights.clone(), opts, level).unwrap(),
        None => CpuBackend::new(weights.clone(), opts).unwrap(),
    };
    let block_bytes = KvLayout::for_model(weights.config(), 16, KvDtype::F32)
        .unwrap()
        .block_bytes();
    be.alloc_kv_pool(SLOTS as usize, block_bytes).unwrap();
    let vocab = weights.config().vocab_size;
    let mut rng = Rng::new(4242);
    let mut driver = Driver::new(16, SLOTS);
    let mut seqs = [Seq::default(), Seq::default(), Seq::default()];
    if eos.is_some() {
        for (i, seq) in seqs.iter_mut().enumerate() {
            seq.state_slot = Some(i as u32);
        }
    }
    let (mut logits, mut text) = (Vec::new(), String::new());
    let mut count = 0usize;
    let mut tokens_of = |n: usize, rng: &mut Rng| -> Vec<u32> {
        let mut t = rng.tokens(n, vocab);
        if let Some(eos) = eos {
            for x in &mut t {
                count += 1;
                if count % 9 == 4 {
                    *x = eos;
                }
            }
        }
        t
    };

    for step in schedule() {
        let tokens: Vec<Vec<u32>> = step
            .rows
            .iter()
            .map(|r| tokens_of(r.tokens, &mut rng))
            .collect();
        let draft_tokens = step.draft.map(|(_, n)| tokens_of(n, &mut rng));
        // The tool's line: every entry of every row, in batch order.
        let mut line = String::new();
        let mut entry = |token: u32, pos: usize, seq: usize, out: bool| {
            let _ = write!(line, "{token},{pos},{seq},{} ", u8::from(out));
        };
        for (r, t) in step.rows.iter().zip(&tokens) {
            let first = seqs[r.seq].tokens.len();
            for (i, &token) in t.iter().enumerate() {
                entry(token, first + i, r.seq, r.decode && i + 1 == t.len());
            }
        }
        if let (Some((s, _)), Some(d)) = (step.draft, &draft_tokens) {
            // The draft's rows come after the step's other rows of the same sequence.
            let extra: usize = step
                .rows
                .iter()
                .zip(&tokens)
                .filter(|(r, _)| r.seq == s)
                .map(|(_, t)| t.len())
                .sum();
            let first = seqs[s].tokens.len() + extra;
            for (i, &token) in d.iter().enumerate() {
                entry(token, first + i, s, true);
            }
        }
        text.push_str(line.trim_end());
        text.push('\n');

        // The same batch on the engine.
        let [a, b, c] = &mut seqs[..] else {
            unreachable!()
        };
        let mut by_seq: [Option<&mut Seq>; 3] = [Some(a), Some(b), Some(c)];
        let mut work: Vec<Work<'_>> = Vec::new();
        for (r, t) in step.rows.iter().zip(&tokens) {
            work.push(Work {
                seq: by_seq[r.seq].take().expect("one row per sequence"),
                tokens: t,
                decode: r.decode,
            });
        }
        match (step.draft, &draft_tokens) {
            (Some((s, _)), Some(d)) => {
                let drafted = match by_seq[s].take() {
                    Some(seq) => Drafted::Seq(seq),
                    None => {
                        let i = step.rows.iter().position(|r| r.seq == s).unwrap();
                        Drafted::RowOf(i)
                    }
                };
                driver.run_with_draft(&mut be, &mut work, drafted, d);
            }
            _ => driver.run(&mut be, &mut work),
        }
        let rows = driver.batch.num_rows();
        let decode = driver.batch.num_decode_seqs as usize;
        for row in rows - decode..rows {
            logits.extend_from_slice(be.logits(row).expect("decode-row logits"));
        }
    }
    (logits, text)
}

fn run_llamacpp(tool: &Path, model: &Path, schedule: &str) -> Vec<f32> {
    let dir = tempfile::tempdir().unwrap();
    let sched = dir.path().join("schedule.txt");
    let out = dir.path().join("logits.f32");
    std::fs::write(&sched, schedule).unwrap();
    let run = std::process::Command::new(tool)
        .args([model.as_os_str(), sched.as_os_str(), out.as_os_str()])
        .output()
        .unwrap_or_else(|e| panic!("run {}: {e}", tool.display()));
    assert!(
        run.status.success(),
        "llamacpp-logits failed: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    std::fs::read(&out)
        .unwrap()
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// Every model the harness checks: a name and the file.
fn models() -> Vec<(String, TinyModel)> {
    let no_vocab = || GgufExtras {
        string_meta: vec![("tokenizer.ggml.model".into(), "no_vocab".into())],
        ..GgufExtras::default()
    };
    let mut list = Vec::new();
    for arch in [
        ModelArch::Llama3,
        ModelArch::Qwen25,
        ModelArch::Qwen3,
        ModelArch::Qwen3Moe,
    ] {
        let spec = TinySpec::small(arch, Dtype::F32);
        list.push((arch.id().to_owned(), write_gguf_with(&spec, &no_vocab())));
    }
    let tied = TinySpec {
        tied: true,
        ..TinySpec::small(ModelArch::Qwen25, Dtype::F32)
    };
    list.push(("qwen2-tied".into(), write_gguf_with(&tied, &no_vocab())));
    // The formats only the CPU multiplies: every matrix, the embedding included, in one.
    for (name, dtype) in [("qwen2-q5_K", Dtype::Q5_K), ("qwen2-iq4_nl", Dtype::IQ4_NL)] {
        let spec = TinySpec::for_dtype(ModelArch::Qwen25, dtype);
        list.push((name.into(), write_gguf_with(&spec, &no_vocab())));
    }
    list
}

fn tool() -> PathBuf {
    PathBuf::from(std::env::var("VORTEX_LLAMACPP_LOGITS").expect("set VORTEX_LLAMACPP_LOGITS"))
}

#[test]
#[ignore = "needs VORTEX_LLAMACPP_LOGITS=<built scripts/llamacpp-logits.c>"]
fn the_cpu_backend_matches_llama_cpp() {
    let models: Vec<_> = models();
    let opened: Vec<_> = models.iter().map(|(_, m)| Arc::new(m.open())).collect();
    compare(
        &tool(),
        models
            .iter()
            .zip(&opened)
            .map(|((name, m), w)| (name.as_str(), m.path.as_path(), w, None)),
    );
}

#[test]
#[ignore = "needs VORTEX_LLAMACPP_LOGITS=<built scripts/llamacpp-logits.c>"]
fn qwen4_on_the_cpu_matches_llama_cpp() {
    use common::qwen4::{PLE_EOS, Qwen4Spec, write_qwen4};
    let models = [
        ("qwen4exp-joined", write_qwen4(&Qwen4Spec::joined())),
        ("qwen4exp-split", write_qwen4(&Qwen4Spec::split())),
    ];
    let opened: Vec<_> = models.iter().map(|(_, m)| Arc::new(m.open())).collect();
    compare(
        &tool(),
        models
            .iter()
            .zip(&opened)
            .map(|((name, m), w)| (*name, m.path.as_path(), w, Some(PLE_EOS))),
    );
}

/// Writes the committed Qwen4 fixture (`tests/fixtures/qwen4-llamacpp.f32`) from llama.cpp when
/// `VORTEX_QWEN4_FIXTURE=write`; otherwise checks that llama.cpp still gives what it holds, to
/// the bit. `qwen4.rs` checks the engine against it on every test run.
#[test]
#[ignore = "needs VORTEX_LLAMACPP_LOGITS=<built scripts/llamacpp-logits.c>"]
fn record_the_qwen4_fixture() {
    use common::qwen4::*;
    let schedule = fixture_schedule();
    let mut logits = Vec::new();
    for spec in [Qwen4Spec::joined(), Qwen4Spec::split()] {
        let model = write_qwen4(&spec);
        logits.extend(run_llamacpp(&tool(), &model.path, &schedule));
    }
    assert_eq!(logits.len(), 2 * FIXTURE_ROWS * VOCAB as usize);
    let bytes: Vec<u8> = logits.iter().flat_map(|x| x.to_le_bytes()).collect();
    let path = fixture_path();
    if std::env::var("VORTEX_QWEN4_FIXTURE").as_deref() == Ok("write") {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, bytes).unwrap();
        println!("wrote {}", path.display());
    } else {
        assert!(
            std::fs::read(&path).unwrap() == bytes,
            "llama.cpp no longer gives the fixture"
        );
    }
}

/// Writes the committed sparse-attention fixture (`tests/fixtures/qwen4-sparse-llamacpp.f32`)
/// from llama.cpp when `VORTEX_QWEN4_FIXTURE=write`; otherwise checks that llama.cpp still gives
/// what it holds, to the bit. `qwen4.rs` checks the engine against it on every test run.
#[test]
#[ignore = "needs VORTEX_LLAMACPP_LOGITS=<built scripts/llamacpp-logits.c>"]
fn record_the_qwen4_sparse_fixture() {
    use common::qwen4::*;
    let model = write_qwen4(&Qwen4Spec::sparse());
    let logits = run_llamacpp(&tool(), &model.path, &sparse_schedule());
    assert_eq!(logits.len(), SPARSE_ROWS * VOCAB as usize);
    let bytes: Vec<u8> = logits.iter().flat_map(|x| x.to_le_bytes()).collect();
    let path = sparse_fixture_path();
    if std::env::var("VORTEX_QWEN4_FIXTURE").as_deref() == Ok("write") {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, bytes).unwrap();
        println!("wrote {}", path.display());
    } else {
        assert!(
            std::fs::read(&path).unwrap() == bytes,
            "llama.cpp no longer gives the sparse fixture"
        );
    }
}

/// Runs the schedule on both sides for every model (name, file, weights, and the end-of-sequence
/// token for a Qwen4 model), with both kernel sets, and fails if any logit differs by more than
/// [`TOLERANCE`].
fn compare<'a>(
    tool: &Path,
    models: impl Iterator<Item = (&'a str, &'a Path, &'a Arc<ModelWeights>, Option<u32>)>,
) {
    let mut failed = Vec::new();
    for (name, path, weights, eos) in models {
        let bar = if weights.matrices().all(|m| m.dtype == Dtype::F32) {
            TOLERANCE
        } else {
            QUANTISED_TOLERANCE
        };
        for simd in [None, Some(SimdLevel::Scalar)] {
            let (ours, schedule) = run_engine(weights, simd, eos);
            let theirs = run_llamacpp(tool, path, &schedule);
            assert_eq!(
                ours.len(),
                theirs.len(),
                "{name}: the two sides kept different numbers of logits"
            );
            let diff = max_abs_diff(&ours, &theirs);
            let span = theirs.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let label = if simd.is_some() { "scalar" } else { "simd" };
            println!(
                "{name} ({label}): {} rows, largest difference {diff:.2e} (largest logit {span:.2})",
                ours.len() / weights.config().vocab_size as usize
            );
            // A NaN difference fails too.
            if diff.is_nan() || diff > bar {
                failed.push(format!("{name} ({label}): {diff:e} (bar {bar:e})"));
            }
        }
    }
    assert!(failed.is_empty(), "beyond the bar: {}", failed.join(", "));
}
