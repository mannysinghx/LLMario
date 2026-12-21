//! Gate 3's comparison, for any backend whose kernels run on a device: the backend against
//! the CPU reference, at every prefill and decode step. Both run the same batches from the
//! same model file into their own KV pools; after each batch the logits of every decode row
//! must agree within `1e-3`, the chosen tokens must be the same, and the keys and values the
//! batch stored must agree.
//!
//! `tests/metal_parity.rs` and `tests/vulkan_parity.rs` run these for their backend.

use super::*;
use engine_backend::cpu::{CpuBackend, SimdLevel};
use engine_backend::dequant::SUPPORTED_WEIGHT_DTYPES;
use engine_backend::f16::f16_bytes_to_f32;
use engine_backend::{BackendOptions, HostKvStore, KvLayout};
use std::collections::BTreeMap;
use std::sync::Arc;

/// The gate's tolerance for logits.
pub const LOGIT_TOLERANCE: f32 = 1e-3;
const POOL_SLOTS: u32 = 64;

/// A backend under test.
pub trait Device: ComputeBackend + Sized {
    /// What messages call it.
    const LABEL: &'static str;
    /// What [`ComputeBackend::name`] must return.
    const NAME: &'static str;
    /// Tier-1 slots the cache is given between this backend's pool and the NVMe tier: 0 where
    /// the pool is host memory, which NVMe transfers reach directly.
    const TIER1_SLOTS: u32;
    type Store: Tier0Store;

    fn build(weights: &Arc<ModelWeights>, opts: BackendOptions) -> engine_core::Result<Self>;
    fn layout(&self) -> KvLayout;
    /// The cache's view of the pool, once it is allocated.
    fn store(&self) -> Option<Self::Store>;
    /// The device, for the test's output.
    fn describe(&self) -> String;
}

pub fn options(block_tokens: u32, kv_dtype: KvDtype) -> BackendOptions {
    BackendOptions {
        block_tokens,
        kv_dtype,
        max_batch_tokens: 128,
        max_batch_rows: 8,
        max_context: 128,
        state_slots: 0,
    }
}

pub fn device<D: Device>(weights: &Arc<ModelWeights>, opts: BackendOptions, slots: u32) -> D {
    let mut be = D::build(weights, opts).unwrap();
    let block_bytes = be.layout().block_bytes();
    be.alloc_kv_pool(slots as usize, block_bytes).unwrap();
    be
}

pub fn cpu(weights: &Arc<ModelWeights>, opts: BackendOptions, slots: u32) -> CpuBackend {
    let mut be = CpuBackend::with_simd(weights.clone(), opts, SimdLevel::Scalar).unwrap();
    let block_bytes = be.kv_layout().block_bytes();
    be.alloc_kv_pool(slots as usize, block_bytes).unwrap();
    be
}

/// Waits for a block copy.
pub fn wait_fence(be: &dyn ComputeBackend, fence: engine_backend::FenceId) {
    let started = std::time::Instant::now();
    while !be.poll_fence(fence) {
        assert!(
            started.elapsed().as_secs() < 60,
            "a block copy never finished"
        );
        std::thread::yield_now();
    }
}

/// One row of a step: `(sequence index, new tokens, decode row?)`.
pub type Row<'a> = (usize, &'a [u32], bool);

fn run_rows(driver: &mut Driver, be: &mut dyn ComputeBackend, seqs: &mut [Seq], rows: &[Row<'_>]) {
    let mut taken: Vec<Seq> = rows
        .iter()
        .map(|r| std::mem::take(&mut seqs[r.0]))
        .collect();
    {
        let mut work: Vec<Work<'_>> = taken
            .iter_mut()
            .zip(rows)
            .map(|(seq, r)| Work {
                seq,
                tokens: r.1,
                decode: r.2,
            })
            .collect();
        driver.run(be, &mut work);
    }
    for (seq, r) in taken.into_iter().zip(rows) {
        seqs[r.0] = seq;
    }
}

/// The CPU reference and the backend under test, fed the same batches.
pub struct Twin<D: Device> {
    pub cpu: CpuBackend,
    pub dev: D,
    cpu_store: HostKvStore,
    dev_store: D::Store,
    cpu_driver: Driver,
    dev_driver: Driver,
    pub cpu_seqs: Vec<Seq>,
    dev_seqs: Vec<Seq>,
    /// Largest differences seen: logits, and stored keys and values.
    pub worst_logit: f32,
    pub worst_kv: f32,
    pub decode_rows: usize,
    pub label: String,
}

impl<D: Device> Twin<D> {
    pub fn new(model: &TinyModel, opts: BackendOptions, sequences: usize) -> Twin<D> {
        Twin::with(model, opts, sequences, |weights, opts| {
            D::build(weights, opts).unwrap()
        })
    }

    /// As [`Twin::new`], with the backend under test built by `build`.
    pub fn with(
        model: &TinyModel,
        opts: BackendOptions,
        sequences: usize,
        build: impl FnOnce(&Arc<ModelWeights>, BackendOptions) -> D,
    ) -> Twin<D> {
        let weights = Arc::new(model.open());
        let cpu = cpu(&weights, opts, POOL_SLOTS);
        let mut dev = build(&weights, opts);
        let block_bytes = dev.layout().block_bytes();
        dev.alloc_kv_pool(POOL_SLOTS as usize, block_bytes).unwrap();
        Twin {
            cpu_store: cpu.kv_store().unwrap(),
            dev_store: dev.store().unwrap(),
            cpu,
            dev,
            cpu_driver: Driver::new(opts.block_tokens, POOL_SLOTS),
            dev_driver: Driver::new(opts.block_tokens, POOL_SLOTS),
            cpu_seqs: vec![Seq::default(); sequences],
            dev_seqs: vec![Seq::default(); sequences],
            worst_logit: 0.0,
            worst_kv: 0.0,
            decode_rows: 0,
            label: format!(
                "{} {} {:?} {:?} B={}",
                D::LABEL,
                model.spec.dtype,
                model.spec.arch,
                opts.kv_dtype,
                opts.block_tokens
            ),
        }
    }

    /// Runs one batch on both backends and compares everything it produced. Returns the token
    /// the CPU reference chose for each decode row.
    pub fn step(&mut self, rows: &[Row<'_>]) -> Vec<u32> {
        let firsts: Vec<usize> = rows
            .iter()
            .map(|r| self.cpu_seqs[r.0].tokens.len())
            .collect();
        run_rows(
            &mut self.cpu_driver,
            &mut self.cpu,
            &mut self.cpu_seqs,
            rows,
        );
        run_rows(
            &mut self.dev_driver,
            &mut self.dev,
            &mut self.dev_seqs,
            rows,
        );
        let label = &self.label;

        // Logits and tokens of the decode rows.
        let mut chosen = Vec::new();
        for (r, row) in rows.iter().enumerate() {
            let (want, got) = (self.cpu.logits(r), self.dev.logits(r));
            if !row.2 {
                assert!(want.is_none() && got.is_none(), "{label}: prefill row {r}");
                continue;
            }
            let (want, got) = (want.expect("cpu logits"), got.expect("device logits"));
            let diff = max_abs_diff(got, want);
            assert!(
                diff <= LOGIT_TOLERANCE,
                "{label}: row {r} at position {}: logits differ by {diff:e}",
                firsts[r]
            );
            self.worst_logit = self.worst_logit.max(diff);
            self.decode_rows += 1;
            let d = chosen.len();
            let (id_c, token_c) = self.cpu_driver.result.sampled_tokens[d];
            let (id_d, token_d) = self.dev_driver.result.sampled_tokens[d];
            assert_eq!(id_c, id_d);
            // The same token, unless the reference's two best logits are closer than the
            // tolerance allows the backends to differ (then either is a correct answer).
            assert!(
                token_c == token_d
                    || want[token_c as usize] - want[token_d as usize] <= 2.0 * LOGIT_TOLERANCE,
                "{label}: row {r}: the reference chose {token_c}, the device {token_d}"
            );
            chosen.push(token_c);
        }

        // The keys and values the batch stored, read back through each pool's store (for a
        // pool in device memory, a copy on the transfer queue): each block touched, once.
        let layout = *self.cpu.kv_layout();
        assert_eq!(layout, self.dev.layout());
        let b = layout.block_tokens as usize;
        let n = layout.token_elems();
        let slot_bytes = self.cpu_store.slot_bytes();
        assert_eq!(slot_bytes, self.dev_store.slot_bytes());
        let mut blocks: BTreeMap<u32, (Vec<u8>, Vec<u8>)> = BTreeMap::new();
        let (mut val_c, mut val_d) = (vec![0f32; n], vec![0f32; n]);
        let decode = |raw: &[u8], out: &mut [f32]| match layout.dtype {
            KvDtype::F16 => f16_bytes_to_f32(raw, out),
            KvDtype::F32 => {
                for (x, c) in out.iter_mut().zip(raw.chunks_exact(4)) {
                    *x = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                }
            }
        };
        for (r, row) in rows.iter().enumerate() {
            let seq = &self.cpu_seqs[row.0];
            assert_eq!(seq.table, self.dev_seqs[row.0].table);
            for pos in firsts[r]..seq.tokens.len() {
                let slot = seq.table[pos / b];
                let (block_c, block_d) = blocks.entry(slot).or_insert_with(|| {
                    let (mut c, mut d) = (vec![0u8; slot_bytes], vec![0u8; slot_bytes]);
                    self.cpu_store.download(slot, &mut c).unwrap();
                    self.dev_store.download(slot, &mut d).unwrap();
                    (c, d)
                });
                for layer in 0..layout.layers as usize {
                    for (what, offset) in [
                        ("keys", layout.key_offset(layer, pos % b)),
                        ("values", layout.value_offset(layer, pos % b)),
                    ] {
                        let range = offset..offset + layout.token_bytes();
                        decode(&block_c[range.clone()], &mut val_c);
                        decode(&block_d[range], &mut val_d);
                        for (i, (&c, &d)) in val_c.iter().zip(&val_d).enumerate() {
                            // With `f32` storage the two backends differ only by the order
                            // of their sums. Stored as half floats, two values that differ in
                            // the last bits of an `f32` can round to neighbouring halves
                            // (2^-10 apart, relative to their size), and a later layer's keys
                            // are computed from those: the same effect, and the same bound,
                            // as for the logits.
                            let allowed = match layout.dtype {
                                KvDtype::F16 => LOGIT_TOLERANCE + c.abs().max(d.abs()) / 1024.0,
                                KvDtype::F32 => 1e-4 + c.abs().max(d.abs()) * 1e-4,
                            };
                            let diff = (c - d).abs();
                            assert!(
                                diff <= allowed,
                                "{label}: {what} of position {pos}, layer {layer}, element {i}: \
                                 {c} on the CPU, {d} on the device"
                            );
                            self.worst_kv = self.worst_kv.max(diff);
                        }
                    }
                }
            }
        }
        chosen
    }

    /// Runs, on both backends, one batch of `before` followed by a decode row per token of
    /// `tokens`, all of them rows of sequence `s` (which may also have a prefill row in
    /// `before`). Compares the two backends' logits of those rows and returns them: the
    /// reference's, then the device's.
    pub fn draft_step(
        &mut self,
        before: &[Row<'_>],
        s: usize,
        tokens: &[u32],
    ) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
        fn run(
            driver: &mut Driver,
            be: &mut dyn ComputeBackend,
            seqs: &mut [Seq],
            before: &[Row<'_>],
            s: usize,
            tokens: &[u32],
        ) {
            let mut taken: Vec<Seq> = before
                .iter()
                .map(|r| std::mem::take(&mut seqs[r.0]))
                .collect();
            let in_before = before.iter().position(|r| r.0 == s);
            let mut own = match in_before {
                Some(_) => Seq::default(),
                None => std::mem::take(&mut seqs[s]),
            };
            {
                let mut work: Vec<Work<'_>> = taken
                    .iter_mut()
                    .zip(before)
                    .map(|(seq, r)| Work {
                        seq,
                        tokens: r.1,
                        decode: r.2,
                    })
                    .collect();
                let drafted = match in_before {
                    Some(i) => Drafted::RowOf(i),
                    None => Drafted::Seq(&mut own),
                };
                driver.run_with_draft(be, &mut work, drafted, tokens);
            }
            for (seq, r) in taken.into_iter().zip(before) {
                seqs[r.0] = seq;
            }
            if in_before.is_none() {
                seqs[s] = own;
            }
        }
        assert!(
            before.iter().all(|r| !r.2),
            "rows before a draft are prefill rows"
        );
        run(
            &mut self.cpu_driver,
            &mut self.cpu,
            &mut self.cpu_seqs,
            before,
            s,
            tokens,
        );
        run(
            &mut self.dev_driver,
            &mut self.dev,
            &mut self.dev_seqs,
            before,
            s,
            tokens,
        );
        let label = &self.label;
        let (mut cpu_logits, mut dev_logits) = (Vec::new(), Vec::new());
        for i in 0..tokens.len() {
            let r = before.len() + i;
            let want = self.cpu.logits(r).expect("cpu logits").to_vec();
            let got = self.dev.logits(r).expect("device logits").to_vec();
            let diff = max_abs_diff(&got, &want);
            assert!(
                diff <= LOGIT_TOLERANCE,
                "{label}: draft row {i}: logits differ by {diff:e}"
            );
            self.worst_logit = self.worst_logit.max(diff);
            self.decode_rows += 1;
            cpu_logits.push(want);
            dev_logits.push(got);
        }
        assert_eq!(
            self.cpu_driver.result.sampled_tokens.len(),
            tokens.len(),
            "{label}: one chosen token per draft row"
        );
        assert_eq!(self.dev_driver.result.sampled_tokens.len(), tokens.len());
        (cpu_logits, dev_logits)
    }

    /// A prompt for sequence `s` (prefill of all but the last token, then the last token), then
    /// `steps` greedy decode steps.
    pub fn prompt_and_decode(&mut self, s: usize, prompt: &[u32], steps: usize) {
        let (body, last) = prompt.split_at(prompt.len() - 1);
        if !body.is_empty() {
            self.step(&[(s, body, false)]);
        }
        let mut token = self.step(&[(s, last, true)])[0];
        for _ in 0..steps {
            token = self.step(&[(s, &[token], true)])[0];
        }
    }

    pub fn report(&self) {
        println!(
            "{}: {} decode rows, largest logit difference {:.2e}, largest stored key/value \
             difference {:.2e}",
            self.label, self.decode_rows, self.worst_logit, self.worst_kv
        );
    }
}

pub fn every_weight_format_matches_the_cpu_reference<D: Device>() {
    for dtype in SUPPORTED_WEIGHT_DTYPES {
        for arch in [ModelArch::Llama3, ModelArch::Qwen25] {
            let model = write_gguf(&TinySpec::for_dtype(arch, dtype));
            // With `f32` keys and values nothing is rounded on the way, so this run holds every
            // kernel to the tight bound; the half-float run is the engine's default.
            for kv in [KvDtype::F32, KvDtype::F16] {
                let mut twin = Twin::<D>::new(&model, options(16, kv), 1);
                let prompt = Rng::new(model.spec.seed + 1).tokens(20, model.spec.vocab);
                // 20 + 14 tokens: three blocks of 16, with the prompt ending inside the second.
                twin.prompt_and_decode(0, &prompt, 14);
                assert_eq!(twin.decode_rows, 15);
                if kv == KvDtype::F32 {
                    assert!(
                        twin.worst_logit <= 1e-4,
                        "{}: {:e}",
                        twin.label,
                        twin.worst_logit
                    );
                }
                twin.report();
            }
        }
    }
}

pub fn kv_element_types_and_block_sizes<D: Device>() {
    let model = write_gguf(&TinySpec::small(ModelArch::Qwen25, Dtype::F32));
    for (b, kv) in [
        (16, KvDtype::F32),
        (32, KvDtype::F32),
        (32, KvDtype::F16),
        (16, KvDtype::F16),
    ] {
        let mut twin = Twin::<D>::new(&model, options(b, kv), 1);
        let prompt = Rng::new(5).tokens(37, model.spec.vocab);
        twin.prompt_and_decode(0, &prompt, 30);
        twin.report();
    }
}

pub fn safetensors_models_and_tied_output<D: Device>() {
    for dtype in [Dtype::F32, Dtype::F16, Dtype::BF16] {
        for arch in [ModelArch::Llama3, ModelArch::Qwen25] {
            let spec = TinySpec {
                tied: dtype == Dtype::F16,
                ..TinySpec::small(arch, dtype)
            };
            let model = write_safetensors(&spec);
            let mut twin = Twin::<D>::new(&model, options(16, KvDtype::F16), 1);
            let prompt = Rng::new(9).tokens(9, model.spec.vocab);
            twin.prompt_and_decode(0, &prompt, 10);
            twin.report();
        }
    }
}

/// Contexts many times longer than a kernel's work group, so the attention and norm kernels
/// loop over more than one stride and the last is ragged; a model whose rows are wider than a
/// group; and positions up to the last one the backend was built for.
pub fn long_contexts_and_wide_rows<D: Device>() {
    for model in [
        write_gguf(&TinySpec::wide(ModelArch::Llama3, Dtype::Q4_K)),
        write_gguf(&TinySpec::small(ModelArch::Qwen25, Dtype::Q5_0)),
    ] {
        let mut twin = Twin::<D>::new(&model, options(16, KvDtype::F16), 1);
        let prompt = Rng::new(21).tokens(99, model.spec.vocab);
        twin.prompt_and_decode(0, &prompt, 29);
        assert_eq!(twin.cpu_seqs[0].tokens.len(), 128);
        twin.report();
    }
}

/// Contexts long enough for the attention kernels to cut them into several segments: a prompt
/// fed in one batch, decode steps over it, and a batch whose rows have a long and a short
/// context, where the short one's later segments are empty. Heads of 16 elements and of 64,
/// half-float and float pools, blocks of 16 and 32 tokens. With room for 1,024 tokens a
/// batch, a GPU backend's buffer of partial results holds every segment of the prompt's 602
/// tokens; with room for 608 it does not, and the kernels are called twice a layer, the
/// second time from a token that is not the batch's first.
pub fn long_contexts_are_attended_in_segments<D: Device>() {
    const MOST: usize = 1024;
    let small = TinySpec {
        max_positions: MOST as u32,
        ..TinySpec::small(ModelArch::Qwen25, Dtype::Q8_0)
    };
    let wide_heads = TinySpec {
        hidden: 256,
        inter: 512,
        heads: 4,
        kv_heads: 2,
        vocab: 48,
        ..small.clone()
    };
    for (spec, block_tokens, kv_dtype, max_batch_tokens) in [
        (small.clone(), 16, KvDtype::F16, MOST),
        (small, 32, KvDtype::F32, 608),
        (wide_heads.clone(), 32, KvDtype::F16, 608),
        (wide_heads, 16, KvDtype::F32, MOST),
    ] {
        let model = write_gguf(&spec);
        let opts = BackendOptions {
            max_batch_tokens,
            max_context: MOST,
            ..options(block_tokens, kv_dtype)
        };
        let mut twin = Twin::<D>::new(&model, opts, 2);
        let mut rng = Rng::new(57);
        // 601 tokens in one batch, then decode steps one token at a time.
        let long = rng.tokens(602, spec.vocab);
        twin.prompt_and_decode(0, &long, 3);
        // A second, short sequence; then both decode in one batch.
        let short = rng.tokens(21, spec.vocab);
        twin.step(&[(1, &short[..20], false)]);
        let mut next = twin.step(&[(0, &long[..1], true), (1, &short[20..], true)]);
        for _ in 0..3 {
            next = twin.step(&[(0, &next[..1], true), (1, &next[1..], true)]);
        }
        // A second long stretch for the short sequence, while the long one decodes.
        let more = rng.tokens(300, spec.vocab);
        twin.step(&[(1, &more, false), (0, &next[..1], true)]);
        assert_eq!(twin.cpu_seqs[0].tokens.len(), 602 + 3 + 4 + 1);
        assert_eq!(twin.cpu_seqs[1].tokens.len(), 21 + 3 + 300);
        twin.report();
    }
}

/// A context of more segments than a batch of one token brings room for: a GPU backend's
/// buffer of partial results holds eight (token, segment) pairs for every token of its
/// largest batch, and one whole context of the longest kind at least. Here the largest batch
/// is one token and a context grows to 580, ten segments of 64 positions.
pub fn a_context_of_more_segments_than_a_small_batch_brings<D: Device>() {
    const LONG: usize = 580;
    let spec = TinySpec {
        max_positions: 1024,
        ..TinySpec::small(ModelArch::Qwen25, Dtype::Q8_0)
    };
    let model = write_gguf(&spec);
    let opts = BackendOptions {
        max_batch_tokens: 1,
        max_batch_rows: 1,
        max_context: 1024,
        ..options(32, KvDtype::F32)
    };
    let mut twin = Twin::<D>::new(&model, opts, 1);
    let prompt = Rng::new(73).tokens(LONG, spec.vocab);
    for token in prompt.chunks(1) {
        twin.step(&[(0, token, true)]);
    }
    assert_eq!(twin.cpu_seqs[0].tokens.len(), LONG);
    twin.report();
}

/// Rows that are not whole chunks of columns, which only the plain formats can have: rows of
/// 80 and 112 (a chunk of 64 and sixteen columns more) and of 48 and 72 (a chunk that ends
/// inside its second half, and eight columns of a second chunk). The prompt of 41 tokens is a
/// large batch for the matrix kernels and the decode steps are small ones, and with `f32`
/// keys and values the two must agree with the reference to the tight bound.
pub fn rows_that_end_inside_a_chunk<D: Device>() {
    for dtype in [Dtype::F32, Dtype::F16, Dtype::BF16] {
        for (hidden, inter) in [(80, 112), (48, 72)] {
            let spec = TinySpec {
                hidden,
                inter,
                vocab: 50,
                ..TinySpec::small(ModelArch::Qwen25, dtype)
            };
            let model = write_gguf(&spec);
            let mut twin = Twin::<D>::new(&model, options(16, KvDtype::F32), 1);
            let prompt = Rng::new(33).tokens(41, spec.vocab);
            twin.prompt_and_decode(0, &prompt, 6);
            assert!(
                twin.worst_logit <= 1e-4,
                "{}: {:e}",
                twin.label,
                twin.worst_logit
            );
            twin.report();
        }
    }
}

/// Batches of several rows: prefill rows of different lengths with decode rows behind them, a
/// prompt fed in chunks while other sequences decode, and four decode rows at once.
pub fn mixed_batches_of_prefill_and_decode_rows<D: Device>() {
    let model = write_gguf(&TinySpec::small(ModelArch::Qwen25, Dtype::Q8_0));
    let vocab = model.spec.vocab;
    let mut twin = Twin::<D>::new(&model, options(16, KvDtype::F16), 4);
    let mut rng = Rng::new(33);
    let (p0, p1, p2, p3) = (
        rng.tokens(40, vocab),
        rng.tokens(7, vocab),
        rng.tokens(33, vocab),
        rng.tokens(45, vocab),
    );
    // Two prompts' bodies in one batch.
    twin.step(&[(0, &p0[..39], false), (1, &p1[..6], false)]);
    // A third prompt's body with the first two's last tokens as decode rows.
    let t = twin.step(&[
        (2, &p2[..32], false),
        (0, &p0[39..], true),
        (1, &p1[6..], true),
    ]);
    let (mut t0, mut t1) = (t[0], t[1]);
    let mut t2 = twin.step(&[(2, &p2[32..], true)])[0];
    // The fourth prompt arrives in chunks of 16, 16, 12 while the others keep decoding.
    for chunk in p3[..44].chunks(16) {
        let t = twin.step(&[
            (3, chunk, false),
            (0, &[t0], true),
            (1, &[t1], true),
            (2, &[t2], true),
        ]);
        (t0, t1, t2) = (t[0], t[1], t[2]);
    }
    let t = twin.step(&[
        (0, &[t0], true),
        (1, &[t1], true),
        (2, &[t2], true),
        (3, &p3[44..], true),
    ]);
    let (mut t0, mut t1, mut t2, mut t3) = (t[0], t[1], t[2], t[3]);
    for _ in 0..12 {
        let t = twin.step(&[
            (0, &[t0], true),
            (1, &[t1], true),
            (2, &[t2], true),
            (3, &[t3], true),
        ]);
        (t0, t1, t2, t3) = (t[0], t[1], t[2], t[3]);
    }
    assert_eq!(twin.decode_rows, 2 + 1 + 9 + 4 + 48);
    twin.report();
}

/// Several decode rows of one sequence in one batch, at consecutive positions: how the
/// scheduler checks a speculative draft (Phase 4). Row `i` must see what rows `0..i` of the same
/// batch stored, so its logits must be those of feeding the same tokens one batch at a time:
/// bit for bit on the reference, and on the device too.
pub fn several_decode_rows_of_one_sequence<D: Device>() {
    // Every weight format, since a backend may decode a format in one way for a small batch
    // and in another for a large one. The batches below are of 1, 19 and 37 tokens with blocks
    // of 16, and of 1, 35 and 37 with blocks of 32: both sides of the 24 tokens from which the
    // Metal backend changes its matrix kernel, and more than one token on the small side.
    let cases = SUPPORTED_WEIGHT_DTYPES
        .into_iter()
        .flat_map(|dtype| [(dtype, 16, KvDtype::F16), (dtype, 32, KvDtype::F32)]);
    for (dtype, block_tokens, kv) in cases {
        let model = write_gguf(&TinySpec::for_dtype(ModelArch::Qwen25, dtype));
        let vocab = model.spec.vocab;
        let mut twin = Twin::<D>::new(&model, options(block_tokens, kv), 4);
        let mut rng = Rng::new(71);
        // The prompt ends three tokens short of a block, so the draft crosses into the next.
        let prompt = rng.tokens(block_tokens as usize - 3, vocab);
        let body = &prompt[..prompt.len() - 1];
        let draft: Vec<u32> = [prompt[prompt.len() - 1]]
            .into_iter()
            .chain(rng.tokens(6, vocab))
            .collect();
        let other = rng.tokens(30, vocab);

        // Sequence 0: one token per batch.
        twin.step(&[(0, body, false)]);
        let (mut want_cpu, mut want_dev) = (Vec::new(), Vec::new());
        for token in &draft {
            twin.step(&[(0, std::slice::from_ref(token), true)]);
            want_cpu.push(twin.cpu.logits(0).unwrap().to_vec());
            want_dev.push(twin.dev.logits(0).unwrap().to_vec());
        }

        // Sequence 1: the same seven tokens as seven decode rows of one batch, behind another
        // sequence's prefill row. Sequence 2: its prefill row and the seven rows in one batch.
        twin.step(&[(1, body, false)]);
        let one_batch = twin.draft_step(&[(3, &other, false)], 1, &draft);
        let with_prefill = twin.draft_step(&[(2, body, false)], 2, &draft);
        let bits = |rows: &[Vec<f32>]| -> Vec<Vec<u32>> {
            rows.iter()
                .map(|row| row.iter().map(|x| x.to_bits()).collect())
                .collect()
        };
        for (what, (got_cpu, got_dev)) in [
            ("seven decode rows", &one_batch),
            ("a prefill row and seven decode rows", &with_prefill),
        ] {
            assert!(
                bits(got_cpu) == bits(&want_cpu),
                "{}: {what} of one sequence: the reference's logits are not those of one \
                 token per batch",
                twin.label
            );
            assert!(
                bits(got_dev) == bits(&want_dev),
                "{}: {what} of one sequence: the device's logits are not those of one token \
                 per batch",
                twin.label
            );
        }

        // All three sequences hold the same tokens now and go on alike.
        let next = rng.tokens(1, vocab);
        twin.step(&[(0, &next, true), (1, &next, true), (2, &next, true)]);
        for r in 1..3 {
            assert!(twin.cpu.logits(r).unwrap() == twin.cpu.logits(0).unwrap());
            assert!(twin.dev.logits(r).unwrap() == twin.dev.logits(0).unwrap());
        }
        twin.report();
    }
}

/// A conversation script run through the real cache of `engine-kv`: shared prompts, and tight
/// watermarks so that blocks go to the NVMe tier and come back while the other conversation
/// computes. Returns the logits of every decode row, in order.
fn cache_script<S: Tier0Store>(
    be: &mut dyn ComputeBackend,
    store: S,
    tier1_slots: u32,
    block_bytes: usize,
    vocab: u32,
) -> (Vec<Vec<f32>>, engine_kv::KvStats) {
    let opts = RigOpts {
        tier1_slots,
        watermarks: Watermarks {
            low_pct: 25,
            high_pct: 50,
            critical_pct: 90,
        },
        ..RigOpts::default()
    };
    let mut rig = CacheRig::new(store, block_bytes, KvDtype::F16, &opts);
    let mut rng = Rng::new(43);
    let mut texts = [rng.tokens(50, vocab), rng.tokens(66, vocab)];
    let mut logits = Vec::new();
    for round in 0..4 {
        for (who, text) in texts.iter_mut().enumerate() {
            // What the scheduler does every iteration: housekeeping, so that the blocks a
            // returning conversation needs have room to come back to.
            rig.cache.maintain().unwrap();
            rig.cache.wait_io().unwrap();
            let (seq, matched) = rig.begin(text);
            if round > 0 {
                assert!(
                    matched >= 48,
                    "round {round}, conversation {who}: {matched}"
                );
            }
            rig.feed_prompt(be, seq, text, matched, 16);
            logits.push(be.logits(0).unwrap().to_vec());
            // The continuation is fixed, not the backend's choice, so both backends see the
            // same text whatever they compute.
            text.extend(rng.tokens(8, vocab));
            rig.cache.release(seq).unwrap();
        }
    }
    rig.cache.wait_io().unwrap();
    rig.cache.audit().unwrap();
    (logits, rig.cache.stats())
}

pub fn through_the_paged_cache_and_the_nvme_tier<D: Device>() {
    let model = write_gguf(&TinySpec::small(ModelArch::Qwen25, Dtype::Q8_0));
    let weights = Arc::new(model.open());
    let opts = BackendOptions {
        max_context: 192,
        ..options(16, KvDtype::F16)
    };
    let mut reference = cpu(&weights, opts, 8);
    let (store, bytes) = (
        reference.kv_store().unwrap(),
        reference.kv_layout().block_bytes(),
    );
    let (want, _) = cache_script(&mut reference, store, 0, bytes, model.spec.vocab);

    let mut be: D = device(&weights, opts, 8);
    let (store, bytes) = (be.store().unwrap(), be.layout().block_bytes());
    let (got, stats) = cache_script(&mut be, store, D::TIER1_SLOTS, bytes, model.spec.vocab);

    assert_eq!(want.len(), 8);
    let mut worst = 0.0f32;
    for (i, (w, g)) in want.iter().zip(&got).enumerate() {
        let diff = max_abs_diff(g, w);
        assert!(
            diff <= LOGIT_TOLERANCE,
            "answer {i}: logits differ by {diff:e}"
        );
        worst = worst.max(diff);
    }
    // The device's run really went through the NVMe tier and reused shared blocks.
    assert!(stats.spilled >= 6 && stats.restored >= 6, "{stats:?}");
    assert!(stats.prefix_hit_blocks >= 18, "{stats:?}");
    assert_eq!(stats.io_errors, 0);
    if D::TIER1_SLOTS > 0 {
        // And, for a pool in device memory, through host memory on the way.
        assert!(
            stats.moved_to_tier1 >= 6 && stats.promoted_from_tier1 >= 6,
            "{stats:?}"
        );
    }
    println!(
        "{} through the cache: largest logit difference {worst:.2e}; {stats:?}",
        D::LABEL
    );
}

/// A block copied into the pool is what the kernels read. The CPU reference computes a
/// prompt; its blocks are copied into the device's pool with the trait's block copy; the
/// device then decodes the next token from keys and values it never computed.
pub fn blocks_copied_in_are_what_the_device_attends_over<D: Device>() {
    let model = write_gguf(&TinySpec::small(ModelArch::Llama3, Dtype::Q4_0));
    let weights = Arc::new(model.open());
    let opts = options(16, KvDtype::F16);
    let mut reference = cpu(&weights, opts, 8);
    let mut be: D = device(&weights, opts, 8);
    let mut driver = Driver::new(16, 8);
    let prompt = Rng::new(51).tokens(40, model.spec.vocab);
    let mut seq = driver.prompt(&mut reference, &prompt);
    assert_eq!(seq.table, [0, 1, 2]);

    let slot_bytes = reference.kv_pool().unwrap().slot_bytes();
    let mut block = vec![0u8; slot_bytes];
    // Into different slots than they came from, and through a slot copy, so the block tables
    // matter: CPU slots 0, 1, 2 become device slots 5, 3 (by way of 7), 6.
    for (from, to) in [(0u32, 5u32), (1, 7), (2, 6)] {
        // SAFETY: `block` outlives both copies, each of which is waited for here.
        unsafe {
            let fence = reference
                .read_kv_block_async(from, block.as_mut_ptr(), slot_bytes)
                .unwrap();
            wait_fence(&reference, fence);
            let fence = be
                .copy_kv_block_async(block.as_ptr(), to, slot_bytes)
                .unwrap();
            wait_fence(&be, fence);
        }
    }
    be.copy_kv_slot(7, 3).unwrap();
    let mut back = vec![0u8; slot_bytes];
    // SAFETY: as above.
    unsafe {
        let fence = be
            .read_kv_block_async(3, back.as_mut_ptr(), slot_bytes)
            .unwrap();
        wait_fence(&be, fence);
        let fence = reference
            .read_kv_block_async(1, block.as_mut_ptr(), slot_bytes)
            .unwrap();
        wait_fence(&reference, fence);
    }
    assert_eq!(back, block);

    // The next token, on both: the reference in its own slots, the device in the copied ones.
    let next = driver.result.sampled_tokens[0].1;
    driver.decode(&mut reference, &mut seq, next);
    let want = reference.logits(0).unwrap().to_vec();

    let table = [5u32, 3, 6];
    let mut batch = ExecutionBatch::with_capacity(8, 2, 8);
    let mut result = ExecutionResult::with_capacity(2);
    batch
        .push_row(40, &[next], &[6 * 16 + 8], &table, true)
        .unwrap();
    be.execute_batch_into(&batch, &mut result).unwrap();
    let diff = max_abs_diff(be.logits(0).unwrap(), &want);
    assert!(diff <= LOGIT_TOLERANCE, "logits differ by {diff:e}");
    assert_eq!(
        result.sampled_tokens[0].1,
        driver.result.sampled_tokens[0].1
    );

    // Refused copies touch nothing.
    // SAFETY: refused before any memory is touched.
    unsafe {
        assert!(
            be.copy_kv_block_async(block.as_ptr(), 8, slot_bytes)
                .is_err()
        );
        assert!(
            be.read_kv_block_async(0, back.as_mut_ptr(), slot_bytes + 1)
                .is_err()
        );
    }
    assert!(be.copy_kv_slot(0, 9).is_err());
}

pub fn one_token(first: u32, token: u32, table: &[u32]) -> ExecutionBatch {
    let mut batch = ExecutionBatch::with_capacity(16, 4, 16);
    let slot = table[(first / 16) as usize] * 16 + first % 16;
    batch
        .push_row(first, &[token], &[slot], table, true)
        .unwrap();
    batch
}

pub fn the_backend_refuses_what_it_was_not_built_for<D: Device>() {
    let model = write_gguf(&TinySpec::small(ModelArch::Llama3, Dtype::F32));
    let weights = Arc::new(model.open());
    let opts = BackendOptions {
        max_batch_tokens: 8,
        max_batch_rows: 2,
        max_context: 40,
        ..options(16, KvDtype::F16)
    };
    for bad in [
        BackendOptions {
            block_tokens: 24,
            ..opts
        },
        BackendOptions {
            max_context: 257,
            ..opts
        },
        BackendOptions {
            max_batch_rows: 0,
            ..opts
        },
    ] {
        let err = D::build(&weights, bad).err().expect("refused");
        assert!(matches!(err, EngineError::Config(_)), "{err}");
    }

    let mut be = D::build(&weights, opts).unwrap();
    assert_eq!(be.name(), D::NAME);
    assert!(!be.describe().is_empty());
    println!("{}: {}", D::LABEL, be.describe());
    let mut out = ExecutionResult::with_capacity(4);
    let good = one_token(0, 1, &[0]);
    let err = be.execute_batch_into(&good, &mut out).unwrap_err();
    assert!(
        err.to_string().contains("KV pool has not been allocated"),
        "{err}"
    );
    assert!(be.store().is_none() && be.copy_kv_slot(0, 1).is_err());
    // A fence of a backend with no pool was never issued, so it has signalled.
    assert!(be.poll_fence(engine_backend::FenceId(7)));

    let block_bytes = be.layout().block_bytes();
    assert!(be.alloc_kv_pool(4, block_bytes + 2).is_err());
    assert!(be.alloc_kv_pool(4, block_bytes).is_ok());
    assert!(
        be.alloc_kv_pool(4, block_bytes).is_err(),
        "one pool per backend"
    );

    let mut refused = |batch: &ExecutionBatch, needle: &str| {
        let err = be.execute_batch_into(batch, &mut out).unwrap_err();
        assert!(matches!(err, EngineError::Protocol(_)), "{err}");
        assert!(
            err.to_string().contains(needle),
            "`{needle}` not in `{err}`"
        );
        assert!(out.sampled_tokens.is_empty() && be.logits(0).is_none());
    };
    refused(&one_token(0, 80, &[0]), "token id 80");
    refused(&one_token(0, 1, &[4]), "slot 4");
    refused(&one_token(40, 1, &[0, 1, 2]), "sequence of 41 tokens");
    let mut long = ExecutionBatch::with_capacity(16, 4, 16);
    let slots: Vec<u32> = (0..9).collect();
    long.push_row(0, &[1; 9], &slots, &[0], false).unwrap();
    refused(&long, "9 tokens");

    be.execute_batch_into(&good, &mut out).unwrap();
    assert_eq!(out.sampled_tokens.len(), 1);
    assert!(be.logits(0).is_some() && be.logits(1).is_none());
}

/// A NaN in the weights reaches the logits through the kernels and is reported, not turned
/// into some token.
pub fn nan_logits_are_an_error<D: Device>() {
    let model = write_gguf(&TinySpec::small(ModelArch::Llama3, Dtype::F32));
    let offset = model.open().output().offset;
    let mut bytes = std::fs::read(&model.path).unwrap();
    bytes[offset + 4 * 5..offset + 4 * 6].copy_from_slice(&f32::NAN.to_le_bytes());
    std::fs::write(&model.path, bytes).unwrap();
    let mut be: D = device(&Arc::new(model.open()), options(16, KvDtype::F16), 2);
    let err = be.execute_batch(&one_token(0, 3, &[0])).unwrap_err();
    assert!(err.to_string().contains("logit 0 is NaN"), "{err}");

    // And one in a layer's weights reaches every logit.
    let model = write_gguf(&TinySpec::small(ModelArch::Llama3, Dtype::F32));
    let offset = match &model.open().layers()[1].ffn {
        engine_backend::FeedForward::SwiGlu(f) => f.down.offset,
        engine_backend::FeedForward::Moe(_) => unreachable!("a dense model"),
    };
    let mut bytes = std::fs::read(&model.path).unwrap();
    bytes[offset + 4 * 7..offset + 4 * 8].copy_from_slice(&f32::NAN.to_le_bytes());
    std::fs::write(&model.path, bytes).unwrap();
    let mut be: D = device(&Arc::new(model.open()), options(16, KvDtype::F16), 2);
    let err = be.execute_batch(&one_token(0, 3, &[0])).unwrap_err();
    assert!(err.to_string().contains("logit 0 is NaN"), "{err}");
}

/// One `#[test]` per comparison above, for backend `$device`. Attributes given after the type
/// go on every test (`#[ignore = "..."]` for a backend that needs hardware).
#[macro_export]
macro_rules! parity_tests {
    ($device:ty $(, #[$attr:meta])*) => {
        $crate::parity_tests!(@each $device, [$(#[$attr])*],
            every_weight_format_matches_the_cpu_reference,
            kv_element_types_and_block_sizes,
            safetensors_models_and_tied_output,
            long_contexts_and_wide_rows,
            long_contexts_are_attended_in_segments,
            a_context_of_more_segments_than_a_small_batch_brings,
            rows_that_end_inside_a_chunk,
            mixed_batches_of_prefill_and_decode_rows,
            several_decode_rows_of_one_sequence,
            through_the_paged_cache_and_the_nvme_tier,
            blocks_copied_in_are_what_the_device_attends_over,
            the_backend_refuses_what_it_was_not_built_for,
            nan_logits_are_an_error,
        );
    };
    (@each $device:ty, $attrs:tt, $($name:ident,)*) => {
        $($crate::parity_tests!(@one $device, $attrs, $name);)*
    };
    (@one $device:ty, [$(#[$attr:meta])*], $name:ident) => {
        #[test]
        $(#[$attr])*
        fn $name() {
            $crate::common::parity::$name::<$device>();
        }
    };
}
