# Design: run the shared-expert branch beside the routed experts (stage 8)

Status: **implemented** (2026-12-15, owner: "Yes, implement it"), as written here with the
changes listed in section 14. On the real Qwen4 it saves about 1.06 ms of the 18.6 ms of
GPU time a decode step, with the bits unchanged (section 15).

How it was made:
- Three designs were written independently: the smallest change, safety first, and a
  general mechanism. Two judges scored them, and the panel merged the chosen design with
  the best parts of the other two.
- Every claim about the code was then checked against it by hand (section 13).
- The one measurement the design was missing, its encoder switches, was then made
  (section 13).
- Line numbers are from commit 1305516. The measurements are in
  `docs/STAGE8_STEP_MEASUREMENTS.md`.
- Anything marked UNVERIFIED is settled by the tests or measurements below.

## 1. Goal and measured basis

Goal: cut decode GPU time on Qwen4-35B-A3B by letting independent kernels in each MoE block run together on the GPU. Every kernel keeps its own arithmetic, so the bits do not change. Today a batch is one command buffer with one SERIAL compute encoder (gpu.rs:385-400). Everything outside the MoE block stays exactly that.

Measured basis (from the brief: M4 Max, synthetic weights at Qwen4 shapes, 40 layers, one token, identical checksums in every variant):
- V0 serial, today's order: 160.1 us a layer.
- V1 concurrent encoder with a barrier after every call: 161.7 us. A barrier costs about the same as serial ordering.
- V2 (moe_shared_gate in level 1): 132.3 us.
- V3 levels {router, sh gate, sh up} | {route, moe_shared_gate, sh swiglu} | {ex gate, ex up, sh down} | {swiglu} | {ex down} | {combine}: 120.7 us, about 39.4 us less per layer. This is the layout to build.
- V4 (only the gate|up pairs together): 153.7 us. V5 (only route beside moe_shared_gate): 141.9 us.
- memoryBarrierWithResources is not selective on this GPU, so the only useful schedule is levels separated by full barriers.
- Ending an encoder and opening another inside one command buffer cost nothing measurable (80 switches: 0.515 vs 0.563 ms).
- A real step: 18.3 ms GPU, 1,343 calls, 40 MoE layers, all with a shared expert.

## 2. Shape

The base is Design 0 (the judges' choice). It adds one closure-scoped concurrent section in `Pass`, a `barrier()`, and a hand-written per-kernel write table, and it is used at one call site. Grafted from the other designs:
- From Design 2: a #[doc(hidden)] on/off switch, the race-probe test, a test that parses the shader source, and a rewrite of the two mutation patterns the re-indentation breaks.
- From Design 1: the buffer start address cached in `Buf`, a hazard-tracking check in alloc/wrap, and the parity sweep over t on both sides of GEMV_TOKENS.

Fixes over Design 0 as written:
- A nested section runs its body and records a fault. It no longer silently skips the body.
- A failed encoder switch marks the pass broken, so nothing is ever encoded into an ended encoder.
- `Kernel::writes` is u16, not u8. IndexSelect binds 10 buffers, and an uncleared kernel is treated as writing every binding.
- The checker runs at the top of `run`, before any state is set on the encoder.
- New code must not add a second `        if self.profiling {` line to gpu.rs (8-space indent). The existing mutation "metal profile: the profile mode never splits a pass" (mutation-check.py:719-720) matches that line and must stay unique. The new code tests `self.overlap` instead.

Left out on purpose:
- Design 1's pipeline reflection: a new Cargo feature, an unsafe API, and a larger blast radius; the source-parse test already gives a second, independent source.
- Design 1's nested `level` closures.
- Design 2's 42-entry table for kernels no section uses.
- Design 2's `Option` encoder (churn across submit, profile_call, finish and the residency test).
- Design 2's timing-ratio test.

## 3. API (Rust signatures, all pub(super) in gpu.rs unless noted)

```rust
impl Kernel {
    /// The bindings the kernel writes: bit i for `buffers[i]` of `Pass::run`, which is
    /// `[[buffer(i + 1)]]` in the shader, declared `device` without `const`. None for a kernel
    /// not cleared to share a level of a concurrent section (calling one inside a section is a fault).
    pub(super) fn writes(self) -> Option<u16>;
}

impl Gpu {
    /// Whether passes begun afterwards may open concurrent encoders (default true). Off, a
    /// section is encoded serially in call order and still checked. For bit and timing A/B.
    pub(super) fn set_concurrency(&self, on: bool);
}

impl Pass<'_> {
    /// Runs `body` in a concurrent encoder. Calls between two `barrier()`s (a level) may run in
    /// any order or together; the section's end orders everything in it before every later call.
    /// Every call inside is checked: a call that binds memory another call of its level writes, or
    /// writes memory another binds, is a fault `finish` returns, and a barrier is put in front of it
    /// so the GPU result stays the serial one. With concurrency off or the profile mode on, nothing
    /// is switched and the calls run serially, checked all the same. Sections do not nest.
    pub(super) fn concurrent(&self, body: impl FnOnce() -> Result<()>) -> Result<()>;

    /// Ends a level of a concurrent section (memoryBarrierWithScope(Buffers) when the encoder is
    /// concurrent). Outside a section it does nothing: a serial pass is already ordered.
    pub(super) fn barrier(&self);
}

impl Buf { fn span(&self) -> (usize, usize); }   // [start, start + len), private to gpu.rs

// mod.rs
impl MetalBackend {
    #[doc(hidden)]
    pub fn set_concurrency(&mut self, on: bool);  // forwards to Gpu::set_concurrency
}
```

A barrier outside a section is a deliberate no-op, as in Design 2. That allows the prefill fallback (section 7), where the same body is called with no section.

## 4. gpu.rs changes (today's lines)

a) Imports.
- Lines 10-15: add `MTLBarrierScope`, `MTLDispatchType`, `MTLHazardTrackingMode` and `MTLResource`. The trait is needed to call `hazardTrackingMode` on an MTLBuffer.
- Line 16: change to `use std::cell::{Cell, RefCell};`.
- Verified in objc2-metal 0.3.2, with no new Cargo feature (workspace Cargo.toml:57-61 already enables MTLCommandBuffer, MTLCommandEncoder, MTLComputeCommandEncoder and MTLResource):
  - MTLCommandBuffer.rs:566 `computeCommandEncoderWithDispatchType`, a safe fn. On devices without concurrent encoders it is documented as equivalent to `computeCommandEncoder`.
  - MTLComputeCommandEncoder.rs:654 `memoryBarrierWithScope`, a safe fn, documented as "allowed, but ignored" on a serial encoder.
  - MTLComputeCommandEncoder.rs:67 `dispatchType`.
  - MTLResource.rs:332 `hazardTrackingMode`.
  - `MTLDispatchType::{Serial, Concurrent}` (MTLCommandBuffer.rs:336-342), `MTLBarrierScope::Buffers` (MTLCommandEncoder.rs:43-47) and `MTLHazardTrackingMode::Untracked` (MTLResource.rs:131-137).

b) `Gpu` struct (156-167): add `concurrency: AtomicBool`. Initialise it in `with_source` (246-247) as `AtomicBool::new(true)`. Add `set_concurrency` after `set_profiling` (301-305): `self.concurrency.store(on, Ordering::Relaxed)`.

c) `Buf` (404-407): add `start: usize`, the contents address, stored once so the checker makes no Objective-C `contents()` call per binding.
- `alloc` (338-350): `let start = raw.contents().as_ptr() as usize;`.
- `wrap` (357-382): `let start = ptr.as_ptr() as usize;`.
- In both, right after the buffer is made: `if raw.hazardTrackingMode() == MTLHazardTrackingMode::Untracked { return Err(fault(format!("a buffer of {len} bytes is not hazard-tracked; the passes' ordering between encoders needs tracked buffers"))); }`.
- Add a doc comment at both naming the precondition: ordering across an encoder boundary relies on Metal tracking these buffers.
- Add `fn span(&self) -> (usize, usize) { (self.start, self.start + self.len) }`.
- `Buf::ptr` stays unchanged, to keep the diff focused.

d) `Kernel::writes`, after `takes_shared` (460-476):

```rust
pub(super) fn writes(self) -> Option<u16> {
    use Kernel::*;
    match self {
        // [weights, x, y, vectors, picks]: y. fused_dequant_gemv.metal:26-31, fused_dequant_gemm.metal:20-24
        GemvF32 | GemvF16 | GemvBf16 | GemvQ4_0 | GemvQ5_0 | GemvQ8_0 | GemvQ4K | GemvQ5K | GemvQ6K
        | GemmF32 | GemmF16 | GemmBf16 | GemmQ4_0 | GemmQ5_0 | GemmQ8_0 | GemmQ4K | GemmQ5K
        | GemmQ6K => Some(0b100),
        Swiglu => Some(0b1),            // gate in place, misc.metal:42-45
        MoeRoute => Some(0b111),        // probs too: the in-place softmax, moe.metal:40-42, 60-70
        MoeSharedGate => Some(0b100),   // gates, moe.metal:162-166
        _ => None,
    }
}
```

I checked each entry against the shaders:
- gemv/gemm: `device float *y [[buffer(3)]]`; everything else is `device const`.
- swiglu: `device float *gate [[buffer(1)]]`, `device const float *up`.
- moe_route: all three buffers are non-const `device`.
- moe_shared_gate: `device float *gates [[buffer(3)]]`.

e) New private items near `Pass`:

```rust
/// Most bindings one level of a concurrent section holds (the MoE block's widest has 3 calls x 5).
const LEVEL_TOUCHES: usize = 32;
#[derive(Clone, Copy)]
struct Touch { start: usize, end: usize, writes: bool, kernel: Kernel, slot: u8 }
const NO_TOUCH: Touch = Touch { start: 0, end: 0, writes: false, kernel: Kernel::Norm, slot: 0 };
```

f) `Pass` (499-507): add these fields. All are fixed-size and inline (about 800 bytes on the stack), with no heap allocation, which keeps invariant 1.
- `overlap: bool`: whether `concurrent` switches encoders. Set to `concurrency && !profiling` when the pass begins.
- `in_section: Cell<bool>`
- `level: RefCell<[Touch; LEVEL_TOUCHES]>`
- `level_len: Cell<usize>`
- `broken: Cell<bool>`: an encoder switch failed after the old encoder was ended, so nothing more may be encoded.

Docs to update:
- `Pass` doc (498).
- `Gpu::pass` doc (384), "They run in the order they are encoded": add "except inside `concurrent`".

g) `Gpu::pass` (385-400): fill in the new fields. Set `overlap: self.concurrency.load(Ordering::Relaxed) && !profiling`, where `profiling` is loaded once into a local and also used for the existing field.

h) `Pass::run` (530-621):
- First line: `if self.broken.get() { return; }`.
- After the `threadgroup_memory` line (538) and before `let encoder = self.encoder.borrow();` (539): `if self.in_section.get() { self.note(kernel, buffers); }`.
- The checker therefore runs before any encoder state for the call is set, and any barrier it inserts precedes the call.
- Calls outside a section pay one Cell read.

i) New private methods on `Pass` (placed after `profile_call`, before `finish`):

`fn keep_fault(&self, e: EngineError)`
- Keeps only the first fault: `let mut f = self.fault.borrow_mut(); if f.is_none() { *f = Some(e); }`.

`fn order(&self)`
- `if self.overlap { self.encoder.borrow().memoryBarrierWithScope(MTLBarrierScope::Buffers); } self.level_len.set(0);`.
- The level reset is unconditional, so the check is identical with overlap off.

`fn note(&self, kernel: Kernel, buffers: &[(&Buf, usize)])`
1. Take the write mask.
   - `let mask = match kernel.writes() { Some(m) => m, None => { self.keep_fault(fault(format!("{kernel:?} is not cleared to run in a level of a concurrent section"))); self.order(); u16::MAX } };`
   - An uncleared call is ordered after everything before it, and it counts as writing every binding, so whatever follows it in the level gets a barrier.
2. Check the bindings against the earlier calls of the level (`before = level_len`).
   - For binding i, let `(s, e) = buf.span()` (the whole buffer, ignoring the offset) and `w = mask >> i & 1 == 1`.
   - Find the first touch t in `level[..before]` with `t.start < e && s < t.end && (w || t.writes)`.
   - A call is never compared with its own bindings, so in-place calls are fine.
3. On a clash:
   - `self.keep_fault(fault(format!("{kernel:?} binding {i} and {:?} binding {} in one level of a concurrent section touch the same memory and {} writes it: a barrier is missing", t.kernel, t.slot, if w { kernel } else { t.kernel })))`.
   - Release the borrow, then call `self.order()`. The clashing call now waits, so the GPU computes the serial result.
4. If `level_len + buffers.len() > LEVEL_TOUCHES`, keep the fault "more than {LEVEL_TOUCHES} bindings in one level of a concurrent section" and call `self.order()`. A fresh level always fits, because no call has more than 10 bindings.
5. Append `Touch { start, end, writes: w, kernel, slot: i as u8 }` for every binding and update `level_len`.

`format!` runs only on these error paths. The cost per checked call is at most 15 x 5 integer comparisons.

`fn switch(&self, kind: MTLDispatchType) -> Result<()>`
- Call `self.encoder.borrow().endEncoding();`.
- Then `match self.commands.borrow().computeCommandEncoderWithDispatchType(kind) { Some(e) => { self.encoder.replace(e); Ok(()) } None => { self.broken.set(true); Err(fault("the command buffer gave no compute encoder".into())) } }`.

`pub(super) fn concurrent(&self, body)`

```rust
if self.in_section.get() {
    self.keep_fault(fault("a concurrent section inside another".into()));
    return body();            // runs inside the open section; the batch fails at finish
}
if self.overlap { self.switch(MTLDispatchType::Concurrent)?; }
self.in_section.set(true);
self.level_len.set(0);
let result = body();
self.in_section.set(false);
self.level_len.set(0);
if self.overlap { self.switch(MTLDispatchType::Serial)?; }
result
```

The section always returns to a serial encoder, also when `body` failed.

`pub(super) fn barrier(&self)`
- `if self.in_section.get() { self.order(); }`.

j) `finish` (655-661):
- If `self.broken.get()`, return the kept fault, or a "broken pass" fault, without calling `submit`. The encoder is already ended and the command buffer is never committed, so dropping is safe.
- Otherwise unchanged: it already returns `self.fault` after submitting.

k) `profile_call` (626-651) is unchanged. In profile mode `overlap` is false, so a section never switches encoders and `order()` encodes no barrier. Every call stays its own serial command buffer; only the checker runs.
- Note: `profile_call` returns early once any fault is kept (627), so after a checker fault in profile mode the remaining calls are not profiled. The batch fails anyway.

l) Residency test (1015): unchanged. The encoder field keeps its type.

## 5. mod.rs changes

a) Module doc, 16-17 ("A batch is one command buffer..."): add that the batch is serial except inside concurrent sections. Describe what a level is and that every section is checked.

b) Next to `set_profile` (1425):
- Add `#[doc(hidden)] pub fn set_concurrency(&mut self, on: bool) { self.gpu.set_concurrency(on) }`.
- Add to the `set_profile` doc (1419-1424): "The profile mode encodes concurrent sections serially, so per-kernel times are each kernel alone; the overlap saving shows only in gpu_seconds with the profile off."

c) The MoE block (2165-2233). `params` (2166-2175) stays as is. Replace the calls from 2176 to 2233:

```rust
let e0 = &m.experts[0];
let rows = t * k;
pass.concurrent(|| -> Result<()> {
    // Level 1: what reads only n.
    self.gemv(pass, &m.router, &b.n, &b.probs, None, t)?;
    if let Some(shared) = &m.shared {
        self.gemv(pass, &shared.ffn.gate, &b.n, &b.gate, None, t)?;
        self.gemv(pass, &shared.ffn.up, &b.n, &b.up, None, t)?;
    }
    pass.barrier();
    // Level 2: the route, the shared expert's gate and its activation. The route writes picks,
    // which every gemv binds, so no gemv may share its level.
    pass.run(Kernel::MoeRoute, &params, &[(&b.probs, 0), (&b.picks, 0), (&b.pick_weights, 0)], Grid::Groups(t, 1, 1));
    if let Some(shared) = &m.shared {
        pass.run(Kernel::MoeSharedGate, &params, &[(&b.n, 0), (&b.vectors, 0), (&b.shared_gates, 0)], Grid::Groups(t, 1, 1));
        let count = (t * shared.ffn.gate.rows) as u32;
        pass.run(Kernel::Swiglu, &count, &[(&b.gate, 0), (&b.up, 0)], Grid::Threads(count as usize, 1, 1));
    }
    pass.barrier();
    // Level 3: the chosen experts' gate and up, and the shared expert's down.
    self.gemv_experts(pass, &e0.gate, strides[0], &b.n, &b.expert_gate, rows, k)?;
    self.gemv_experts(pass, &e0.up, strides[1], &b.n, &b.expert_up, rows, k)?;
    if let Some(shared) = &m.shared {
        self.gemv(pass, &shared.ffn.down, &b.gate, &b.shared_out, None, t)?;
    }
    Ok(())
})?;
// Serial again: the experts' swiglu, their down, moe_combine: today's code (2186-2202, 2222-2233), unchanged.
```

Exact stage layout:
- With a shared expert (Qwen4):
  - L1 = {router, sh gate, sh up}: writes probs, gate, up.
  - L2 = {moe_route, moe_shared_gate, sh swiglu}: writes probs, picks, pick_weights, shared_gates, gate.
  - L3 = {ex gate, ex up, sh down}: writes expert_gate, expert_up, shared_out.
  - Then the encoder closes and the serial calls follow: {ex swiglu} -> {ex down} -> {moe_combine}.
- Without one (Qwen3Moe): L1 = {router}, L2 = {moe_route}, L3 = {ex gate, ex up}, then the same serial tail. That keeps the gate|up overlap.

Checked against the bindings:
- Every activation is its own `gpu.alloc` (mod.rs:1051-1062).
- Weights and `vectors` are only read.
- `picks` is written only in L2, where no other call binds it.
- `n` and `gate` are only read in the levels where others use them.
- The checker therefore admits V3 as written, and moving route into L1, or ex gate into L2, is a fault.

Serial order with concurrency off: the shared branch now runs before the experts' down instead of after. Both are topological orders of kernels whose results depend only on their inputs, and no kernel here uses atomics (only sparse.metal does). So the bits are the same. That is proved by tests T7 and T8 and by the real-model recording, not assumed.

d) `gemv` (1164) and `gemv_experts` (1239) are unchanged.

## 6. How a missed dependency is prevented or caught

Every GPU memory access these kernels make goes through a binding of `Pass::run`: params are copied by setBytes, threadgroup memory belongs to each dispatch, and there are no atomics. So checking every call's bindings against its level is complete, provided the write table is right.

1. Encode-time check on every batch, in release builds too. Bindings are compared by address range over whole buffers, so two Bufs that alias the same memory are caught.
   - Every binding not in the mask counts as a read. That is conservative: a plain gemv binds `picks` without reading it, and the gemm kernels do not even declare buffer(5).
   - A clash is a loud `EngineError::Backend` naming both kernels and bindings. A barrier is inserted, so the failing batch still computes serial bits.
   - It never panics: a panic inside a pass drops an encoder that was never ended, and the comment at gpu.rs:693-694 says Metal stops the process for that.
2. Uncleared kernels are refused inside a section, so the table cannot be silently incomplete.
3. The table is proved two independent ways:
   - U1 parses SHADER_SOURCE.
   - T6 runs each kernel on canary buffers and checks which bindings change.
4. What the host check cannot see:
   - a barrier that is never actually encoded (T4, the race probe);
   - ordering across the encoder boundary (the hazard-tracking guard in alloc/wrap, plus T7, T8 and the real-model bits).

## 7. Profile mode and the prompt (tile kernel) path

Profile mode:
- `overlap` is false, so each call is still its own serial command buffer and the per-kernel times keep their meaning.
- Levels are still checked.
- The calls run in the new level order. That is bit-identical, as section 5 explains.
- The overlap saving appears only in `gpu_seconds` with profiling off. This is documented in `set_profile`.

Prompt path:
- There is no separate path. For t > GEMV_TOKENS (24), `gemv` picks the Gemm kernels with the same `[weights, x, y, vectors, picks]` bindings (mod.rs:1220-1229), and the table covers them. `gemv_experts` is always the small-batch kernel.
- Fallback, if long-prompts-qwen4.py shows a prefill regression above 1%: bind the body to `let block = || -> Result<()> {...};`, then `if t <= GEMV_TOKENS { pass.concurrent(block)?; } else { block()?; }`.
- That works because `barrier()` outside a section is a no-op. It is a measured decision, not the default.

## 8. Tests

gpu.rs, no GPU:

U1 `kernel_writes_match_the_shader_source`
- For every kernel whose `writes()` is Some, find its signature in SHADER_SOURCE. That is the text from `kernel void <name>(` to the next `{`; for gemv/gemm it is the `#define GEMV_KERNEL(` / `#define GEMM_KERNEL(` body, chosen by `GEMV_KERNEL(<name>,` / `GEMM_KERNEL(<name>,`.
- Split it on `,`. For each parameter carrying `[[buffer(N)]]` with N >= 1, set bit N-1 when it starts with `device` but not `device const`.
- Assert the result equals `writes()`.
- Also assert that `Norm` (and one other kernel outside the table) is None, so a blanket `Some` is caught.

gpu.rs, GPU (each test makes its own `Gpu::new()`, so the switches never leak between tests; no panic inside a pass; every pass is finished):

T1 `a_concurrent_section_opens_a_concurrent_encoder_and_returns_to_a_serial_one`
- Inside `concurrent`: `pass.encoder.borrow().dispatchType() == MTLDispatchType::Concurrent`. After it: Serial.
- With `set_concurrency(false)`: Serial inside.
- With `set_profiling(true)`: Serial inside.

T2 `a_call_that_touches_what_another_of_its_level_writes_is_a_fault`
- Read after write: swiglu(g,u), then swiglu(h,g), no barrier. `finish()` is Err, the text contains "a barrier is missing" and "Swiglu", and the outputs equal the same calls in a plain serial pass. This proves the inserted barrier.
- Write after read, and write after write: both Err.
- Two calls that only read a shared `u`: Ok.
- Aliasing: a page-aligned host allocation of 2 pages. wrap(p, 2 pages) is written by one call and wrap(p + 1 page, 1 page) is read by another, so the starts differ. Err.
- Adjacent, non-overlapping wraps: Ok.

T3 `a_barrier_starts_a_new_level`
- T2's read-after-write chain with `pass.barrier()` between the calls: Ok, with bits equal to the serial pass.
- A `barrier()` in a pass with no section: Ok, same bits.

T5 `refusals_are_faults_not_panics`
- Kernel::Norm inside a section: Err naming Norm.
- A nested `concurrent`: Err, and its body still ran.
- 17 swiglus in one level, each writing its own gate and reading one shared up (34 bindings): Err "more than 32".

T9 `buffers_are_hazard_tracked`
- `alloc` and `wrap` buffers report `hazardTrackingMode() != Untracked`.
- UNVERIFIED which value Metal reports (Default or Tracked); the test only excludes Untracked.

mod.rs tests (they need GemvParams and gemv_shape, so they go next to the route tests around 2585):

T4 `a_barrier_orders_the_gpu` (the race probe, from Design 2)
- Inside a section with concurrency on:
  - Level 1: GemvF32 with rows 1 and cols = GEMV_PARTS * CHUNK = 262,144 (one threadgroup; 16 KiB of threadgroup memory from gemv_shared_bytes), writing y.
  - `barrier()`.
  - Level 2: Swiglu with count 1, gate z = 1.0, up = y.
- Repeat 20 times, re-zeroing y and resetting z each time. z must equal the serial result bit for bit every time. Without the barrier the swiglu reads y = 0.
- When adding mutation M1, confirm it is KILLED on the M4 Max. If it survives, add a second long gemv in level 1.

T6 `kernels_change_only_the_buffers_they_declare`
- Kernels and grids:
  - Swiglu, MoeRoute and MoeSharedGate with valid inputs.
  - GemvF32, plain: Grid::Shared, t=3.
  - GemvF32, indirect (as gemv_experts calls it).
  - GemmF32: t=32, Grid::Sized.
- Pre-fill every buffer the call is expected to write with the canary 0xFFFF_FFFF. Snapshot all bound buffers, run once in a serial pass, then assert:
  - every binding not in `writes()` is bit-unchanged;
  - every binding in `writes()` changed somewhere.

Integration, crates/engine-backend/tests/metal_parity.rs:

T7 Extend `the_profile_mode_gives_the_same_bits_and_a_time_per_kernel` (342)
- Loop it over TinySpec::small(Qwen3Moe, Q8_0) and the tiny Qwen4 (joined; a shared expert in every layer).
- Profile off is now concurrent and profile on is serial, so the existing `logits[0] == logits[1]` becomes a concurrent-vs-serial bit check.
- The 30-token prompt covers the tile path and the 4 decodes cover the gemv path.
- Add "moe_shared_gate" to the expected kernels for Qwen4.

T8 New `the_concurrent_moe_gives_the_serial_bits`
- Models: tiny Qwen4 joined, Qwen4 split, Qwen3Moe Q8_0.
- Prompts of t in {1, 3, 24, 25, 40} (both sides of GEMV_TOKENS), each followed by 4 decodes.
- Run each with `set_concurrency(false)` once and with `set_concurrency(true)` 10 times. All logits must be bit-identical; the repeats probe nondeterminism.
- Harness: Qwen3Moe through `Twin`. Qwen4 through a direct MetalBackend, as at 425-470. max_batch_tokens 64 is enough for t = 40.

Existing tests that must stay green:
- qwen3moe_experts_match_the_cpu_reference (114).
- qwen4_blocks_match_the_llama_cpp_fixture_and_the_cpu (425).
- The tests/qwen4.rs Metal tests.
- tests/zero_alloc.rs, Metal with Qwen4 (threads 0, line 194). It proves the new fields allocate nothing per batch.

Manual gates before the single push:
- logits_record, all 160 cases: record on 1305516, check on the new commit. The tiny models there are Llama3 and Qwen25 only (logits_record.rs:214), so this proves nothing else moved.
- The real Qwen4-35B-A3B, 33 steps (steps-real-qwen4.py / compare-real-qwen4.py): bit-identical to the stage 8 recording.
- Timing (section 11).
- Local CI per the repo rules:
  - scripts/ci-local.sh on a clean checkout of the commit;
  - cargo +1.100.1 clippy --workspace --all-targets -D warnings;
  - scripts/mutation-check.py with the new mutations, each KILLED, and the two rewritten ones still KILLED.

## 9. Mutations for scripts/mutation-check.py

All take sixth field "metal". Take the exact find strings from the file after cargo fmt; each must be unique.
- M1 "metal concurrency: a barrier is not encoded": in `order`, delete `self.encoder.borrow().memoryBarrierWithScope(MTLBarrierScope::Buffers);`. Killed by T4.
- M2 "metal concurrency: a barrier does not start a new level": in `order`, delete `self.level_len.set(0);`. Killed by T3, T7, T8 and qwen3moe_experts_match_the_cpu_reference: route in L2 clashes with the router's probs.
- M3 "metal concurrency: a read beside a write is allowed": `(w || t.writes)` becomes `(w && t.writes)`. Killed by T2 (read after write).
- M4 "metal concurrency: overlapping ranges of different buffers do not clash": `t.start < e && s < t.end` becomes `t.start == s`. Killed by T2 (aliasing).
- M5 "metal concurrency: a clash is let through": the `self.keep_fault(` call in note's clash branch becomes `drop(`, keeping the argument. Killed by T2.
- M6 "metal concurrency: calls in a section are not checked": `if self.in_section.get() {\n            self.note(` becomes `if false {\n            self.note(`. Killed by T2, T5.
- M7 "metal concurrency: the section's encoder is serial": in `concurrent`, `self.switch(MTLDispatchType::Concurrent)?` becomes `self.switch(MTLDispatchType::Serial)?`. Killed by T1.
- M8 "metal concurrency: the switch is ignored": `self.concurrency.load(Ordering::Relaxed) && !profiling` becomes `!profiling`. Killed by T1.
- M9 "metal concurrency: the profile mode overlaps": the same expression becomes `self.concurrency.load(Ordering::Relaxed)`. Killed by T1.
- M10 "metal concurrency: route's in-place softmax is not declared": `MoeRoute => Some(0b111),` becomes `MoeRoute => Some(0b110),`. Killed by U1 and T6.
- M11 "metal concurrency: a matrix kernel's output is not declared": `| GemmQ6K => Some(0b100),` becomes `| GemmQ6K => Some(0b010),`. Killed by U1 and T6.
- M12 "metal concurrency: an uncleared kernel is allowed in a level": `_ => None,` (in `writes`) becomes `_ => Some(0),`. Killed by U1 (the Norm assertion) and T5.
- M13 "metal concurrency: a level holds one binding more than it may": the capacity test `> LEVEL_TOUCHES` becomes `> LEVEL_TOUCHES + 1`. Killed by T5: an index out of bounds, so a panic or abort, so the test fails.
- M14 "metal MoE: route shares a level with the router" (mod.rs): `pass.barrier();\n` plus the indentation and `// Level 2:` becomes just `// Level 2:`. Killed by T7, T8, the qwen3moe and qwen4 Metal tests (a checker Err).
- M15 "metal MoE: the experts' gate shares a level with route": the same with `// Level 3:`. Killed by the same tests (picks).

Rewrite, do not drop, the two existing patterns the re-indentation breaks:
- "metal route: routed one thread per token" (741-742) and "metal shared gate: one thread per token" (753-754).
- Their lines move about 4 spaces deeper, from 24/28 spaces to about 28/32 depending on rustfmt. Rewrite both the find and the replace with the formatted text.

Not mutated, with the reason recorded:
- the `broken` guard: Metal cannot be made to refuse an encoder in a test;
- the Untracked check in alloc/wrap: a device buffer cannot be made untracked through `alloc`/`wrap`.

## 10. Risks

1. Ordering across encoders relies on Metal's hazard tracking of tracked buffers. The serial calls after the section read what L3 wrote (expert_gate, expert_up, shared_out), and the section's L1 reads `n` from the serial encoder before it.
   - All Bufs are StorageModeShared with the default tracking (gpu.rs:343, :372). The new alloc/wrap check refuses Untracked.
   - Moving to heaps would need explicit fences.
   - UNVERIFIED on this machine until T7, T8 and the real-model bits run.
   - Alternative if this ever fails: keep the tail inside the section as single-call levels separated by barriers. That is V3 exactly, and costs about 3 barriers (well under 1 us) per layer.
2. A detected clash fails the batch in production. That is intended, since it is a programming error (invariant 5), and the batch's state slots are left unusable, as for any failed batch.
3. False positives: whole-buffer and binding-as-read comparisons refuse safe layouts, such as a gemv beside route because of `picks`, or two writers to different halves of one buffer. The effect is always a loud Err, never wrong bits.
4. The hand table can drift from the shaders. U1 and T6 guard it, and M10-M12 prove the guards bite. A kernel that writes through a `device const` pointer would fool both; today every cast in the shaders is `(device const ...)`.
5. V3 was measured with one concurrent encoder, while this design adds 2 encoder switches a layer (80 a step). That has now been measured on synthetic weights, three rounds in alternating order:
   - today's serial order: 172.9–174.4 µs a layer;
   - V3 (one concurrent encoder): 129.6–133.1;
   - this design's layout (V6): 128.5–131.8.
   So the switches cost nothing measurable. The gain on real weights is still UNVERIFIED.
6. Prefill: two large Gemm calls at once may contend for bandwidth or cache. The bits are unchanged. It must be measured; the fallback is in section 7.
7. Host cost: about 9 checked calls per layer x 40 layers, each at most 75 integer comparisons. Estimated well under 20 us a step (UNVERIFIED). Encoding is serial with GPU time (encode, then commit, then wait), so this adds to wall time directly. Measure wall tokens/s, not only GPU ms.
8. Pre-existing and not introduced here: `Pass` has no `Drop`. An `encode()` that returns Err through any `?` drops an encoder that was never ended, which gpu.rs:693 says stops the process.
   - The new code only adds Err returns where nothing more can be encoded (a failed switch, after the encoder was ended).
   - It turns its own programming errors into kept faults, not Errs.
   - It does not fix the pre-existing case. Flag it separately.
9. Profile mode no longer explains the step time by itself. Documented.
10. Real-model runs need the machine free: about 36 GB free, Docker stopped, compute scaling and swap checked. Otherwise timing numbers are not trustworthy.

## 11. Expected saving and how it will be measured

The estimate is UNVERIFIED on real weights:
- 39.4 us a layer x 40 MoE layers is about 1.58 ms of an 18.3 ms GPU step, roughly 8.6% of GPU time. That is up to about 9% more decode tokens/s if decode is GPU-bound.
- Real quantized experts are scattered, bandwidth-bound reads and may overlap less. Expect 1.0 to 1.6 ms until measured.

Measurement on the real Qwen4-35B-A3B on a free M4 Max:
- steps-real-qwen4.py with the 33 steps, bits compared with compare-real-qwen4.py.
- GPU ms per step and wall tokens/s with concurrency on vs off, on the same build through `set_concurrency(false)`.
- How the script reaches the switch is UNVERIFIED. Read it at implementation time. If it needs one, add an env knob read in the test or driver code, never inside the backend.
- long-prompts-qwen4.py on vs off, for prefill tokens/s. It must not regress by more than 1%, or the t <= GEMV_TOKENS gate goes in.
- Record the commit, commands and numbers in vortex-engine/docs/STAGE8_STEP_MEASUREMENTS.md and the progress document.

Undo: revert the one commit. The mod.rs block goes back to serial order. The gpu.rs additions are inert if left in, and `set_concurrency(false)` turns the overlap off at run time without a rebuild.

## 12. Deliberately left for later

- Other sibling groups, each needing its own measurement and bit check (the API needs no change):
  - q/k/v (mod.rs about 2023-2042, 2108-2121);
  - the dense SwiGLU gate|up pair (V4: about 6 us a layer);
  - the delta-net projections, which first need a second scratch buffer, because `pair(qkvz)` and `pair(beta_alpha)` both write `b.joined`;
  - hyper-connection injects;
  - PLE.
- Offset-aware byte ranges in the checker: only if a future level writes two halves of one buffer.
- Write sets from pipeline reflection (needs the "MTLArgument" feature).
- An automatic scheduler: the measurements show the best placement is not "as early as possible" (V2 vs V3).
- Selective barriers: not selective on this GPU.
- A `Drop` for `Pass` that ends a still-open encoder (the pre-existing risk 8).

Files the change touches:
- crates/engine-backend/src/metal/gpu.rs
- crates/engine-backend/src/metal/mod.rs
- crates/engine-backend/tests/metal_parity.rs
- scripts/mutation-check.py
- docs/STAGE8_STEP_MEASUREMENTS.md and docs/PROGRESS.md

## 13. Checked by hand after the panel (2026-12-15)

Against the code:
- **The write sets:**
  - `swiglu` writes `gate` (buffer 1) and reads `up`;
  - `moe_route` writes all three of its buffers, `probs` included (the in-place softmax);
  - `moe_shared_gate` writes `gates` (buffer 3) only;
  - the matrix kernels write `y` only.
- **Separate buffers:** every activation the MoE block uses is its own `gpu.alloc`
  (mod.rs:1051-1062), so no two of them share memory.
- **Atomics:** only `sparse.metal` uses atomics, and it is not in the block.
- **The scripts** `steps-real-qwen4.py`, `compare-real-qwen4.py` and
  `long-prompts-qwen4.py` exist.
- **The no-`Drop` risk (risk 8):** `Pass` has no `Drop`, and the comment at gpu.rs:693
  says Metal stops the process when an encoder is dropped without being ended. The risk
  predates this design.

Measured: the design's own layout (risk 5). The test is `zz_overlap` in
`docs/STAGE8_STEP_MEASUREMENTS.md` with the variant V6 added; the output is in the same file.

## 14. As implemented (2026-12-15)

Built as sections 3–9 describe, with these differences:
- **Prefill:** the section runs for every batch size, with no `t <= GEMV_TOKENS` gate. The
  tile kernels are in the write table and the parity test covers 25 and 40 tokens. The gate
  is the fallback only if prefill measures slower.
- **Tests:** the profile-mode test was not extended. Instead `the_concurrent_moe_gives_the_serial_bits`
  compares the switch on against the switch off on one build: Qwen3Moe Q8_0 at 1, 3, 24, 25
  and 40 tokens with 4 decodes, and both Qwen4 layouts (a 49-token batch, then two-token
  decodes). Each concurrent run is repeated 6 times.
- **The barrier count:** the review asked for a way to see that a barrier outside a section
  encodes nothing. `Pass` keeps a count of barriers in test builds only
  (`#[cfg(test)] barriers`), and `a_barrier_outside_a_section_does_nothing` checks it.
- **Mutations:** the design's M1–M15 are M344–M360, and M361 was added for the barrier guard.
  The two moved patterns, M330 and M336, were rewritten. All 20 are caught.
- **The mutation script itself:** it now counts a test binary that crashes (SIGABRT, SIGBUS,
  SIGSEGV) as a catch. A panic inside an open pass aborts the whole binary, and the script
  used to report that as NOT CAUGHT. SIGKILL is still not counted. The review also found a
  test that asserted while its pass was open; it now finishes the pass first.

Checks on the implementation:
- the workspace's tests: 454 passed, 0 failed, 47 ignored;
- both allocation tests, Metal and Vulkan;
- the logits recording: 152 cases recorded on 1055b63, 0 mismatched;
- clippy 1.100.1 and fmt;
- a review from four angles (Metal semantics, the checker, the tests, the repository's rules
  and the script), each finding checked by a second agent. It found no defect in the engine
  code and three small ones, all fixed.

## 15. Measured on the real Qwen4 (2026-12-15)

The details are in `docs/STAGE8_STEP_MEASUREMENTS.md`, "The MoE overlap on the real Qwen4".
- **Runs:** 6 with the overlap on and 6 with it off, alternating, on one build.
- **Bits:** all 33 steps identical to the stage 8 recording in every run.
- **Decode GPU time:** 18.58 → 17.61 ms a step (medians). The saving is 1.06 ms (0.73–1.46
  over the 6 pairs, all positive).
- **Wall time:** 32 steps take 0.645 → 0.635 s, because the host's part of a step is
  unchanged.
- **Prefill:** unchanged within noise (GPU 8.51 s off, 8.55 s on), so no `t <= GEMV_TOKENS`
  gate.
