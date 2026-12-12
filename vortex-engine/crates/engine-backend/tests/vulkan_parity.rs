//! Gate 3 for Vulkan: the Vulkan backend against the CPU reference, at every prefill and decode
//! step. The comparisons are in `tests/common/parity.rs`.
//!
//! Every test here needs a Vulkan 1.3 device, so all are `#[ignore]`d and run with
//! `cargo test -p engine-backend --test vulkan_parity -- --ignored` where there is one: Mesa's
//! software driver in the CI image, MoltenVK on a Mac (with `VORTEX_VULKAN_LOADER` naming the
//! loader). `scripts/ci-local.sh` runs both.

mod common;

use common::parity::{Device, Twin, cpu, device, options, wait_fence};
use common::*;
use engine_backend::vulkan::{Recorded, VulkanBackend, VulkanKvStore};
use engine_backend::{BackendOptions, ComputeBackend, KvDtype, KvLayout, ModelWeights};
use engine_core::ModelArch;
use engine_kv::Tier0Store;
use engine_weights::Dtype;
use std::sync::Arc;

impl Device for VulkanBackend {
    const LABEL: &'static str = "Vulkan";
    const NAME: &'static str = "vulkan";
    // The pool is device memory: blocks pass through host memory on their way to NVMe.
    const TIER1_SLOTS: u32 = 4;
    type Store = VulkanKvStore;

    fn build(weights: &Arc<ModelWeights>, opts: BackendOptions) -> engine_core::Result<Self> {
        VulkanBackend::new(weights.clone(), opts)
    }

    fn layout(&self) -> KvLayout {
        *self.kv_layout()
    }

    fn store(&self) -> Option<VulkanKvStore> {
        self.kv_store()
    }

    fn describe(&self) -> String {
        format!(
            "`{}`{}, transfer queue: {:?}, half floats converted {}, sums {}",
            self.device_name(),
            if self.is_software() {
                " (software)"
            } else {
                ""
            },
            self.transfer_queue(),
            if self.converts_halves_on_device() {
                "by the device"
            } else {
                "in integer arithmetic"
            },
            if self.sums_are_fused() {
                "fused"
            } else {
                "in two steps"
            }
        )
    }
}

parity_tests!(VulkanBackend, #[ignore = "needs a Vulkan device"]);

/// A row with more chunks of columns than a work group of the small-batch matrix kernels has
/// invocations: the invocations take the row's chunks in turns. With work groups of 1,024
/// that takes a row of more than 65,536 columns, so the work groups are held to 32 here and
/// the rows are of 2,112 columns, 33 chunks. The prompt of 41 tokens goes through the tile
/// kernels, which must give the same as before.
#[test]
#[ignore = "needs a Vulkan device"]
fn a_row_of_more_chunks_than_a_work_group_has_invocations() {
    use common::parity::Twin;
    for dtype in [Dtype::F32, Dtype::Q8_0] {
        let spec = TinySpec {
            inter: 2112,
            ..TinySpec::small(ModelArch::Qwen25, dtype)
        };
        let model = write_gguf(&spec);
        let opts = options(16, KvDtype::F32);
        let mut logits: Vec<Vec<u32>> = Vec::new();
        for most_threads in [32, u32::MAX] {
            let mut twin = Twin::<VulkanBackend>::with(&model, opts, 1, |weights, opts| {
                VulkanBackend::with_small_workgroups(weights.clone(), opts, most_threads).unwrap()
            });
            let prompt = Rng::new(45).tokens(41, spec.vocab);
            twin.prompt_and_decode(0, &prompt, 5);
            assert!(
                twin.worst_logit <= 1e-4,
                "{}: {:e}",
                twin.label,
                twin.worst_logit
            );
            logits.push(
                twin.dev
                    .logits(0)
                    .unwrap()
                    .iter()
                    .map(|x| x.to_bits())
                    .collect(),
            );
            twin.report();
        }
        // The size of a work group is not part of the result.
        assert!(logits[0] == logits[1], "{dtype}");
    }
}

// Vulkan's numbers for the stages and accesses of a batch's barriers: the compute and
// transfer stages, their writes and their reads; the host stage and its reads.
const STAGES: u32 = 0x800 | 0x1000;
const WRITES: u32 = 0x40 | 0x1000;
const READS: u32 = 0x20 | 0x800;
const ORDER: [u32; 4] = [STAGES, WRITES, STAGES, READS | WRITES];
const TO_HOST: [u32; 4] = [STAGES, WRITES, 0x4000, 0x2000];

/// Checks the commands of one batch, as the backend gave them to the device, the slow way:
/// between every two that use the same buffer, one of them writing it, lies a barrier that
/// orders them. The batch opens with such a barrier and closes with the one to the host,
/// no barrier follows another, and every kernel reads and writes as many buffers as its
/// source declares. Returns how many barriers lie between the batch's first command and
/// its last, and how many times it called the attention kernel.
fn check_order(batch: &[Recorded]) -> (usize, usize) {
    let is_barrier = |c: &Recorded| c.name == "barrier";
    let (first, last) = (&batch[0], &batch[batch.len() - 1]);
    assert_eq!((first.name, first.barrier), ("barrier", Some(ORDER)));
    assert_eq!((last.name, last.barrier), ("barrier", Some(TO_HOST)));
    let commands = &batch[1..batch.len() - 1];
    for (j, later) in commands.iter().enumerate() {
        if is_barrier(later) {
            assert_eq!(later.barrier, Some(ORDER), "command {j}");
            assert!(later.reads.is_empty() && later.writes.is_empty());
            assert!(
                !is_barrier(&batch[j]) && !is_barrier(&batch[j + 2]),
                "command {j}"
            );
            continue;
        }
        assert_eq!(later.barrier, None, "command {j}");
        let buffers = match later.name {
            "fused_rmsnorm_residual" => (2, 2),
            "rope_inplace" => (2, 1),
            "kv_store" => (3, 1),
            "paged_attention_v2" => (5, 1),
            "paged_attention_combine" => (2, 1),
            "swiglu" | "copy" => (1, 1),
            name if name.starts_with("fused_dequant_gem") => (3, 1),
            other => panic!("command {j} is `{other}`"),
        };
        assert_eq!(
            (later.reads.len(), later.writes.len()),
            buffers,
            "{}",
            later.name
        );
        for (i, earlier) in commands[..j].iter().enumerate() {
            let shares = |a: &[u64], b: &[u64]| a.iter().any(|x| b.contains(x));
            let conflict = shares(&earlier.writes, &later.writes)
                || shares(&earlier.writes, &later.reads)
                || shares(&earlier.reads, &later.writes);
            let ordered = commands[i + 1..j].iter().any(is_barrier);
            assert!(
                !conflict || ordered,
                "nothing orders command {i} ({}) and command {j} ({})",
                earlier.name,
                later.name
            );
        }
    }
    (
        commands.iter().filter(|c| is_barrier(c)).count(),
        commands
            .iter()
            .filter(|c| c.name == "paged_attention_v2")
            .count(),
    )
}

/// A batch records a memory barrier only where two of its commands need an order, and
/// everywhere they do. No driver these tests run on shows a missing barrier in its results
/// (MoltenVK and llvmpipe run a batch's commands one after another), so the commands
/// themselves are checked, as the backend noted them when it gave them to the device:
/// every pair of them that shares a buffer, and the number of barriers, which is nine a
/// layer and two for each attention call, and three more for the logits of a batch with
/// decode rows. (What this cannot show is a driver that was given something else than was
/// noted: that takes Vulkan's validation layer, which these tests do not have.)
#[test]
#[ignore = "needs a Vulkan device"]
fn commands_that_share_a_buffer_are_ordered_and_no_others() {
    const MOST: usize = 1024;
    let spec = TinySpec {
        max_positions: MOST as u32,
        ..TinySpec::small(ModelArch::Qwen25, Dtype::Q8_0)
    };
    let layers = spec.layers as usize;
    let model = write_gguf(&spec);
    // Room for 608 tokens a batch: a prompt of 601 has more segments than the buffer of
    // partial results holds, and the attention kernels are called more than once a layer.
    let opts = BackendOptions {
        max_batch_tokens: 608,
        max_context: MOST,
        ..options(32, KvDtype::F16)
    };
    let mut twin = Twin::<VulkanBackend>::new(&model, opts, 2);
    twin.dev.trace_commands(true);
    let mut rng = Rng::new(91);
    let long = rng.tokens(602, spec.vocab);
    let short = rng.tokens(21, spec.vocab);
    // (decode rows, more than one attention call a layer)
    let mut expected = Vec::new();
    twin.step(&[(1, &short[..20], false)]);
    expected.push((false, false));
    let mut next = twin.step(&[(1, &short[20..], true)]);
    expected.push((true, false));
    next = twin.step(&[(1, &next, true)]);
    expected.push((true, false));
    twin.step(&[(0, &long[..601], false)]);
    expected.push((false, true));
    let both = twin.step(&[(0, &long[601..], true), (1, &next, true)]);
    expected.push((true, false));
    // 400 more tokens for the long sequence, of 10 to 16 segments each, beside a decode row.
    let more = rng.tokens(400, spec.vocab);
    let last = twin.step(&[(0, &more, false), (1, &both[1..], true)]);
    expected.push((true, true));
    twin.report();

    let commands = twin.dev.take_commands();
    twin.dev.trace_commands(false);
    let mut batches: Vec<&[Recorded]> = Vec::new();
    let mut from = 0;
    for at in 1..=commands.len() {
        if at == commands.len() || commands[at].pass != commands[from].pass {
            batches.push(&commands[from..at]);
            from = at;
        }
    }
    assert_eq!(batches.len(), expected.len());
    for (n, (batch, (decodes, several))) in batches.iter().zip(expected).enumerate() {
        let (barriers, attention_calls) = check_order(batch);
        let kernel_calls = batch.len() - 2 - barriers - 1 - usize::from(decodes);
        println!(
            "batch {n}: {kernel_calls} kernel calls, {attention_calls} of the attention \
             kernel, {barriers} barriers"
        );
        assert_eq!(attention_calls > layers, several, "batch {n}");
        assert!(attention_calls >= layers, "batch {n}");
        assert_eq!(
            barriers,
            9 * layers + 2 * attention_calls + 3 * usize::from(decodes),
            "batch {n}"
        );
        // A barrier after every command would be one for each: a layer has four fewer, and
        // the batch's last command has none after it.
        assert_eq!(
            barriers + 4 * layers + 1,
            batch.len() - 2 - barriers,
            "batch {n}"
        );
    }
    // Nothing is kept once the record is off.
    twin.step(&[(1, &last, true)]);
    assert!(twin.dev.take_commands().is_empty());
}

/// Blocks with recognisable contents.
fn block(slot_bytes: usize, tag: u32) -> Vec<u8> {
    (0..slot_bytes / 4)
        .flat_map(|i| (tag.wrapping_mul(0x9E37_79B9) ^ i as u32).to_le_bytes())
        .collect()
}

/// The copies the trait calls asynchronous really are: many are started before any is polled
/// (more than the pool has copy tickets, so the oldest are completed to make room), reads
/// deliver when their fence is polled, and a fence stays signalled once it has been.
#[test]
#[ignore = "needs a Vulkan device"]
fn block_copies_run_behind_fences() {
    let model = write_gguf(&TinySpec::small(ModelArch::Llama3, Dtype::F32));
    let weights = Arc::new(model.open());
    let be: VulkanBackend = device(&weights, options(16, KvDtype::F16), 32);
    let mut store = be.kv_store().unwrap();
    let slot_bytes = store.slot_bytes();
    assert_eq!(store.num_slots(), 32);
    assert!(store.host_ptr(0).is_none(), "the pool is device memory");

    // 24 uploads in a row, none polled until all are started.
    let blocks: Vec<Vec<u8>> = (0..24).map(|i| block(slot_bytes, i)).collect();
    let mut fences = Vec::new();
    for (i, b) in blocks.iter().enumerate() {
        // SAFETY: each block outlives its copy (an upload reads it before it returns).
        let fence = unsafe { be.copy_kv_block_async(b.as_ptr(), i as u32, slot_bytes) };
        fences.push(fence.unwrap());
    }
    let mut ids: Vec<u64> = fences.iter().map(|f| f.0).collect();
    ids.sort_unstable();
    ids.dedup();
    assert_eq!(ids.len(), 24, "every copy has its own fence");
    for fence in &fences {
        wait_fence(&be, *fence);
        assert!(be.poll_fence(*fence), "a signalled fence stays signalled");
    }

    // 24 reads in a row into separate buffers, polled in reverse order.
    let mut back: Vec<Vec<u8>> = (0..24).map(|_| vec![0u8; slot_bytes]).collect();
    let mut fences = Vec::new();
    for (i, b) in back.iter_mut().enumerate() {
        // SAFETY: each buffer lives, untouched, until its fence has been waited for below.
        let fence = unsafe { be.read_kv_block_async(i as u32, b.as_mut_ptr(), slot_bytes) };
        fences.push(fence.unwrap());
    }
    for fence in fences.iter().rev() {
        wait_fence(&be, *fence);
    }
    for (i, (got, want)) in back.iter().zip(&blocks).enumerate() {
        assert!(got == want, "block {i} did not come back as it went in");
    }

    // The store's calls, which return when the copy is done, agree with the trait's.
    let mut one = vec![0u8; slot_bytes];
    store.copy(3, 30).unwrap();
    store.download(30, &mut one).unwrap();
    assert!(one == blocks[3]);
    store.upload(31, &blocks[7]).unwrap();
    store.download(31, &mut one).unwrap();
    assert!(one == blocks[7]);
    store.copy(5, 5).unwrap();
    assert!(store.upload(32, &one).is_err(), "slot out of range");
    assert!(store.download(0, &mut one[..slot_bytes - 4]).is_err());
    assert!(store.copy(0, 32).is_err());

    // A partial copy changes only its bytes.
    // SAFETY: `one` outlives the copies, which are waited for.
    unsafe {
        let fence = be.copy_kv_block_async(blocks[9].as_ptr(), 31, 64).unwrap();
        wait_fence(&be, fence);
        let fence = be
            .read_kv_block_async(31, one.as_mut_ptr(), slot_bytes)
            .unwrap();
        wait_fence(&be, fence);
    }
    assert!(one[..64] == blocks[9][..64] && one[64..] == blocks[7][64..]);
    println!("{}", be.describe());
}

/// A store outlives its backend: the pool, and the device under it, are freed when the last
/// of them goes. A read still under way when everything is dropped is not delivered late.
#[test]
#[ignore = "needs a Vulkan device"]
fn the_store_keeps_the_pool_alive() {
    let model = write_gguf(&TinySpec::small(ModelArch::Qwen25, Dtype::Q8_0));
    let weights = Arc::new(model.open());
    let opts = options(16, KvDtype::F16);
    let mut reference = cpu(&weights, opts, 4);
    let be: VulkanBackend = device(&weights, opts, 4);
    let mut store = be.kv_store().unwrap();
    let slot_bytes = store.slot_bytes();
    let data = block(slot_bytes, 77);
    store.upload(2, &data).unwrap();
    let mut pending = vec![0u8; slot_bytes];
    // SAFETY: `pending` outlives the backend and the store, and its fence is never polled:
    // the pool waits for the copy when it is dropped and does not deliver it.
    unsafe { be.read_kv_block_async(2, pending.as_mut_ptr(), slot_bytes) }.unwrap();
    drop(be);
    let mut back = vec![0u8; slot_bytes];
    store.download(2, &mut back).unwrap();
    assert!(back == data);
    drop(store);
    // The reference is untouched by any of it.
    let mut driver = Driver::new(16, 4);
    driver.prompt(&mut reference, &[1, 2, 3]);
}

/// Rows as long as Mesa 22's llvmpipe can loop over, and one chunk of columns longer. The
/// tile kernels make 188 loop rounds for every chunk of 64 columns and 26 besides (see
/// `tile_loop_rounds` in `src/vulkan/mod.rs`), and that driver ends an invocation's loops
/// after 65,535: rows of 22,272 columns (348 chunks, 65,450 rounds) must come out as the CPU
/// reference computes them, and rows of 22,336 (65,638 rounds) are refused when the backend
/// is built. A device that does not end loops computes both. `f32` weights: the format whose
/// decoder loops most. The prompt goes through the tile kernels and the decode steps through
/// the small-batch ones.
#[test]
#[ignore = "needs a Vulkan device"]
fn the_longest_rows_are_right_or_refused() {
    use common::parity::Twin;
    let spec = |inter: u32| TinySpec {
        inter,
        ..TinySpec::small(ModelArch::Qwen25, Dtype::F32)
    };
    let opts = options(16, KvDtype::F32);
    let run = |inter: u32| {
        let model = write_gguf(&spec(inter));
        let mut twin = Twin::<VulkanBackend>::new(&model, opts, 1);
        let prompt = Rng::new(61).tokens(41, model.spec.vocab);
        twin.prompt_and_decode(0, &prompt, 3);
        twin.report();
        (twin.dev.loop_rounds(), twin.dev.describe())
    };
    let (rounds, device) = run(22_272);
    match rounds {
        None => {
            run(22_336);
            println!("{device}: rows of 22,272 and of 22,336 columns are right");
        }
        Some(rounds) => {
            assert_eq!(rounds, 65_535, "{device}: this test is written for 65,535");
            let model = write_gguf(&spec(22_336));
            let err = VulkanBackend::new(Arc::new(model.open()), opts)
                .err()
                .expect("rows of 22,336 columns must be refused")
                .to_string();
            assert!(
                err.contains("ends a kernel's loops after 65535 rounds")
                    && err.contains("need up to 65638"),
                "{err}"
            );
            println!("{device}: rows of 22,272 columns are right; of 22,336, refused: {err}");
        }
    }
}

/// A context longer than Mesa 22's llvmpipe could loop over with the first attention kernel,
/// which went over the whole context in one invocation: 1,235 tokens with this model. The
/// kernels since go over 64 positions an invocation, and the one that adds a context's
/// segments reaches some three million tokens on that driver (see `LoopLimit` in
/// `src/vulkan/mod.rs`), so every device now computes this context. Should a device set a
/// limit below it all the same, it says where, computes a context of exactly that length as
/// the reference does, and refuses one token more. It never computes one wrongly.
#[test]
#[ignore = "needs a Vulkan device"]
fn a_long_context_is_right_or_refused() {
    const LONG: usize = 1400;
    const MOST: usize = 1536;
    let spec = TinySpec {
        max_positions: MOST as u32,
        ..TinySpec::small(ModelArch::Qwen25, Dtype::Q8_0)
    };
    let model = write_gguf(&spec);
    let weights = Arc::new(model.open());
    let opts = BackendOptions {
        max_batch_tokens: MOST,
        max_context: MOST,
        ..options(16, KvDtype::F16)
    };
    let slots = (MOST / 16) as u32;
    let mut reference = cpu(&weights, opts, slots);
    let mut be: VulkanBackend = device(&weights, opts, slots);
    let limit = be.context_limit();
    let length = limit.map_or(LONG, |limit| limit as usize);
    assert!(
        length >= 64,
        "{}: a limit of {length} tokens",
        be.describe()
    );

    let prompt = Rng::new(21).tokens(length, spec.vocab);
    let (mut on_cpu, mut on_device) = (Driver::new(16, slots), Driver::new(16, slots));
    on_cpu.prompt(&mut reference, &prompt);
    let mut seq = on_device.prompt(&mut be, &prompt);
    let diff = max_abs_diff(be.logits(0).unwrap(), reference.logits(0).unwrap());
    assert!(
        diff <= common::parity::LOGIT_TOLERANCE,
        "after {length} tokens the logits differ by {diff:e}"
    );
    let token = on_device.result.sampled_tokens[0].1;
    assert_eq!(token, on_cpu.result.sampled_tokens[0].1);

    match limit {
        None => println!(
            "{}: a context of {length} tokens is within {diff:e} of the CPU reference",
            be.describe()
        ),
        Some(limit) => {
            // One token more is one more than the device can loop over.
            on_device.build(&mut [Work {
                seq: &mut seq,
                tokens: &[token],
                decode: true,
            }]);
            let err = be
                .execute_batch_into(&on_device.batch, &mut on_device.result)
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("ends a kernel's loops")
                    && err.contains(&format!("a context of {} tokens", limit + 1)),
                "{err}"
            );
            println!(
                "{}: a context of {limit} tokens is within {diff:e} of the CPU reference; \
                 {} tokens are refused: {err}",
                be.describe(),
                limit + 1
            );
        }
    }
}
