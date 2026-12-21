# Stage 8: hint each batch's table rows to the OS before reading them (design)

**Status:** implemented 2026-12-15 16:15 (owner: "Yes, implement the row-advice design"), pushed without local CI; see PROGRESS.md "Start here" §1 for what is still unchecked. The original status line follows: design only, 2026-12-15 (owner: "Yes, design it"). No code changed. Implementing it
needs the owner's word.

**How it was made:**
- A design panel ran: three designs (smallest change, most latency hidden, safety and
  verifiability), then two judges. Both judges ranked the smallest change best. One synthesis
  followed, starting from it with the judges' grafts.
- The measured basis is in `docs/STAGE8_STEP_MEASUREMENTS.md`, its last two sections, and in
  `docs/stage8-host/fault_bench.rs`.

**Checked by hand afterwards, against the code at e811531:**
- memmap2 0.9.12 `MmapInner::advise` checks `offset > len || len > len` only (unix.rs:459).
  This is why the design adds its own whole-range check.
- `Pass::run` calls `profile_call` after each kernel when profiling (metal/gpu.rs:728-730), and
  `submit` commits and waits (gpu.rs:613-620). Moving the row reads after `encode` would
  therefore give wrong bits in profile mode, and the design does not move them.
- The n-gram table is kept on the host and is not wrapped for the GPU (metal/mod.rs:784-795).
- Metal `run_batch` hashes the rows at metal/mod.rs:1817-1819, before the gathers. The CPU
  hashes them at cpu/mod.rs:1139-1141, before `forward`.
- `EngineError::io` allocates a `PathBuf` (engine-core error.rs:79-85). This is why the hint
  path returns `std::io::Result`.
- libc is a macOS-only dependency of engine-backend (Cargo.toml:19-20).

Line numbers below are at HEAD e811531. "UNVERIFIED" marks what the panel could not check;
implementing or running the code settles it.

The design starts from Design 0, which both judges ranked best. The uploads stay before `encode`, so profile mode is safe. It takes these grafts:
- one shared row-span function, so the hint and the read cannot disagree on a range;
- the switch and the counters held in each backend, not on ModelWeights;
- embedding rows hinted as well;
- warn once, keep counting, and turn off only after a run of failures;
- a test that skips rows through a fake hinter, which fixes Design 0's test 5;
- a mincore test proving the hint reaches the kernel;
- vm_stat pageins and a warm-text gate in the measurement.

====================================================================
1. GOAL AND MEASURED BASIS
====================================================================
Goal: on new text, stop paying for the n-gram table rows' page faults one after another. Each batch's rows are known before they are read. The design asks the OS to start every read at once (madvise MADV_WILLNEED), then lets the existing gathers touch the rows unchanged.

Measured basis (from the brief, docs/STAGE8_STEP_MEASUREMENTS.md last section, and docs/stage8-host/fault_bench.rs):
- n-gram rows on new text: median 2,529 us a decode step in 267 of 269 steps. A 201-token prefill spent 467 ms on them. Warm text: 18 us.
- fault_bench:
  - 16 rows: serial 1.79-2.10 ms; hint then touch 0.37-0.39 ms.
  - 1,024 rows: serial 115 ms; hinted 11.1 ms.
- Token embeddings: median 2.6 us, mean 0.31 ms, occasional faults up to 14 ms.

Code facts used:
- Metal `run_batch` (crates/engine-backend/src/metal/mod.rs:1805-1893), in this order:
  1. `book.hash_ple(qc, batch, &mut self.ple_rows)` (1817-1819)
  2. the index copies (1826-1840)
  3. the embedding rows (1841-1854)
  4. the n-gram gather (1855-1879), with its range check `row >= p.table.rows -> fault` (1865-1870)
  5. `autoreleasepool { gpu.pass()?; self.encode(..)?; pass.finish() }` (1886-1890)
- CPU:
  - `execute_batch_into` binds `weights = &*self.weights` (cpu/mod.rs:1135), then calls `r.hash_ple(q, batch)` (1139-1141), then `self.forward` (1142).
  - `forward` reads the embeddings first (cpu/mod.rs:1188-1201).
  - The n-gram gather is in the PLE pass (cpu/qwen4.rs:438-455).
  - `ple_rows` is private to `Recurrent` (cpu/qwen4.rs:74). `Recurrent::hash_ple` is at cpu/qwen4.rs:187-190.
- `ModelWeights::row_bytes` (model.rs:634-639) asserts `row < m.rows` and computes `start = m.offset + row * m.row_bytes` in `source.part_bytes(m.part)`.
  - `Source::part_bytes` is at model.rs:411-417. It panics on a missing part.
  - `Matrix` has pub `rows`, `part`, `offset`, `row_bytes` (model.rs:70-85).
- engine-weights:
  - `GgufFile::part_bytes` is `&p.mmap[..]` (gguf.rs:547-549). `Part { path, mmap, .. }` is at gguf.rs:324-330.
  - `SafetensorsFile { path, mmap, .. }` (safetensors.rs:24-27); `as_bytes` at 118-121.
  - `map_file` is at lib.rs:80-95.
  - Dependencies are engine-core, memmap2 and safetensors; tempfile is a dev-dependency (engine-weights/Cargo.toml:10-16). There is no libc and no tracing.
  - lib.rs has no test module. gguf.rs's tests start at 634.
- memmap2 is 0.9.12 (Cargo.lock:775-776).
  - `Mmap::advise_range` exists only on unix (memmap2 lib.rs:1027-1028).
  - `MmapInner::advise` checks only `offset > self.len || len > self.len` (unix.rs:459). It never checks `offset + len`.
  - It page-aligns the start itself (unix.rs:462-464) and returns `io::Error::last_os_error()`.
- engine-backend:
  - tracing is a dependency (Cargo.toml:17).
  - libc is a macOS-only dependency (Cargo.toml:19-20).
  - Workspace libc is "0.2.191" (Cargo.toml:51).
- `EngineError::io` allocates a PathBuf (engine-core error.rs:79-85). So the hint path returns `std::io::Result` and never builds an EngineError.
- Profile mode:
  - `Pass::run` calls `profile_call` after each kernel (metal/gpu.rs:728-730).
  - `profile_call` submits and waits on each command buffer during encoding (gpu.rs:735-760).
  - So moving the uploads after `encode` would give wrong bits in profile mode. This design does not move them.
- The real model's PLE is layer 1 (docs/MODEL_SUPPORT_PLAN.md:91). The tiny fixture's is `PLE_LAYER = 1` (tests/common/qwen4.rs:44).
- The repo already uses mincore and an F_NOCACHE-written file in a macOS residency test (metal/gpu.rs:1475-1480, 1509-1530). That test is ignored (gpu.rs:1663).

====================================================================
2. API
====================================================================
2a. crates/engine-weights/src/lib.rs: a crate-private helper after `map_file` (after line 95), on every target:
```rust
/// Tells the OS that bytes `offset..offset + len` of `map` will be read soon (MADV_WILLNEED),
/// so it starts reading them now. A hint: the bytes read are the same either way. Checks the
/// whole range itself, because memmap2 checks offset and length only separately.
pub(crate) fn will_need(map: &Mmap, offset: usize, len: usize) -> std::io::Result<()> {
    if offset.checked_add(len).is_none_or(|end| end > map.len()) {
        return Err(std::io::ErrorKind::InvalidInput.into());
    }
    #[cfg(unix)]
    return map.advise_range(memmap2::Advice::WillNeed, offset, len);
    #[cfg(not(unix))]
    Err(std::io::ErrorKind::Unsupported.into())
}
```
`ErrorKind::into()` is the Simple variant and allocates nothing. The `Os` error from memmap2 does not allocate either.

2b. crates/engine-weights/src/gguf.rs, after `part_bytes` (after line 549):
```rust
/// Asks the OS to start reading bytes `offset..offset + len` of part `part` (a hint).
/// Errors: no such part, a range not inside it, or the OS refusing.
pub fn will_need(&self, part: usize, offset: usize, len: usize) -> std::io::Result<()> {
    let p = self.parts.get(part).ok_or(std::io::ErrorKind::InvalidInput)?;
    crate::will_need(&p.mmap, offset, len)
}
```

2c. crates/engine-weights/src/safetensors.rs, after `as_bytes` (after line 121):
```rust
pub fn will_need(&self, offset: usize, len: usize) -> std::io::Result<()> {
    crate::will_need(&self.mmap, offset, len)
}
```

2d. crates/engine-backend/src/model.rs:
- `impl Matrix` (next to `len_bytes`, model.rs:83-85) gets the one place a row's range is computed:
```rust
/// Where row `row` is in its file: (first byte, length). Panics if `row` is out of range.
pub fn row_span(&self, row: usize) -> (usize, usize) {
    assert!(row < self.rows, "row {row} of a matrix with {} rows", self.rows);
    (self.offset + row * self.row_bytes, self.row_bytes)
}
```
- `ModelWeights::row_bytes` (634-639) is rebuilt on it, with the same behaviour and the same panic:
```rust
pub fn row_bytes(&self, m: &Matrix, row: usize) -> &[u8] {
    let (start, len) = m.row_span(row);
    &self.source.part_bytes(m.part)[start..start + len]
}
/// Asks the OS to start reading row `row` of `m` (a hint; see `row_bytes`). Panics if `row` is
/// out of range. Allocates nothing.
pub fn will_need_row(&self, m: &Matrix, row: usize) -> std::io::Result<()> {
    let (start, len) = m.row_span(row);
    self.source.will_need(m.part, start, len)
}
```
- A new `Source::will_need(&self, part: u32, offset: usize, len: usize) -> io::Result<()>` goes after `part_bytes` (after line 417).
  - The Gguf arm is `f.will_need(part as usize, ..)`.
  - The Safetensors arm uses part 0, or returns `Err(InvalidInput)`. It does not panic, because a hint must never take the process down.
- ModelWeights gains no fields, so the type stays a description of the model.

2e. A new module, crates/engine-backend/src/advice.rs, holds the policy, shared by CPU and Metal. In lib.rs it is `mod advice;` and `pub use advice::RowAdviceStats;`.
```rust
/// Rows hinted since the backend was built (a [`Backend::row_advice`] reading).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RowAdviceStats {
    pub embed_rows: u64,   // embedding rows hinted, accepted by the OS
    pub ngram_rows: u64,   // n-gram table rows hinted, accepted
    pub skipped: u64,      // rows past their matrix: not hinted (the gather reports them)
    pub failures: u64,     // hints the OS (or the range check) refused
    pub disabled: bool,    // turned off after FAILURES_BEFORE_OFF refusals in a row
}
#[derive(Clone, Copy)] pub(crate) enum Table { Embedding, Ngram }
const FAILURES_BEFORE_OFF: u32 = 64;
pub(crate) struct Advisor { on: bool, stats: RowAdviceStats, run: u32, warned: bool, warnings: u8 }
impl Advisor {
    pub(crate) fn new() -> Advisor;                 // on
    pub(crate) fn set(&mut self, on: bool);         // also clears `run` and `disabled`
    pub(crate) fn stats(&self) -> RowAdviceStats;
    /// Hints `rows` of `m`. Never fails the batch; allocates nothing.
    pub(crate) fn advise(&mut self, w: &ModelWeights, m: &Matrix, rows: &[u32], table: Table) {
        self.advise_with(rows, m.rows, table, |row| w.will_need_row(m, row));
    }
    /// The loop, with the hint passed in (so unit tests can watch exactly which rows are hinted).
    fn advise_with(&mut self, rows: &[u32], limit: usize, table: Table,
                   mut hint: impl FnMut(usize) -> io::Result<()>) {
        if !self.on { return; }
        for &row in rows {
            let row = row as usize;
            if row >= limit { self.stats.skipped += 1; continue; }
            if self.note(hint(row), table) { return; }  // true: just turned off
        }
    }
    /// The error policy (section 6), a pure state machine. Returns true when it turns off.
    fn note(&mut self, r: io::Result<()>, table: Table) -> bool;
}
```
The closure is generic and monomorphised, so it does not allocate.

2f. Hidden switches, next to `set_concurrency` (metal/mod.rs:1437-1443) and its style:
- `#[doc(hidden)] pub fn set_row_advice(&mut self, on: bool)`
- `pub fn row_advice(&self) -> RowAdviceStats`

These go on `MetalBackend`, with a new field `advice: Advisor` (struct near 690-700, initialised near 1117), and on `CpuBackend`, with a field in the struct at cpu/mod.rs:213-226 and its constructor. The default is on. These are inherent methods, not trait methods, because the tests use the concrete types.

2g. `Recurrent::hash_ple` (cpu/qwen4.rs:187-190) now returns the rows it just hashed:
```rust
pub(super) fn hash_ple(&mut self, q: &Qwen4Config, batch: &ExecutionBatch) -> &[u32] {
    self.book.hash_ple(q, batch, &mut self.ple_rows);
    let heads = self.ple.as_ref().map_or(0, |s| s.heads);
    &self.ple_rows[..batch.num_tokens() * heads]
}
```

====================================================================
3. EXACT CHANGES PER FILE
====================================================================
- crates/engine-weights/Cargo.toml: `[target.'cfg(unix)'.dev-dependencies] libc = { workspace = true }`.
  - This is for the mincore test only. libc is MIT/Apache-2.0 and already in the workspace (Cargo.toml:51).
- crates/engine-weights/src/lib.rs:
  - the `will_need` helper after 95;
  - a new `#[cfg(test)] mod tests` (tests 1-3 in section 7).
- crates/engine-weights/src/gguf.rs: `GgufFile::will_need` after 549; test 4 in `mod tests` (634+).
- crates/engine-weights/src/safetensors.rs: `SafetensorsFile::will_need` after 121.
- crates/engine-backend/src/model.rs:
  - `Matrix::row_span`;
  - `row_bytes` rebuilt on it;
  - `will_need_row`;
  - `Source::will_need`;
  - a new `#[cfg(test)] mod tests` (test 5). model.rs has none today (grep).
- crates/engine-backend/src/advice.rs: new, with unit tests 6-8.
- crates/engine-backend/src/lib.rs: `mod advice;` and the `pub use` (module list at lib.rs:33-49).
- crates/engine-backend/src/metal/mod.rs:
  - the `advice` field and its initialisation;
  - the two methods after 1443;
  - the hint block in `run_batch` (section 4).
- crates/engine-backend/src/cpu/mod.rs:
  - the `advice` field and its initialisation;
  - the two methods (next to the other `CpuBackend` setters);
  - the hints in `execute_batch_into` at 1135-1142 (section 5).
- crates/engine-backend/src/cpu/qwen4.rs: the `hash_ple` signature (2g). The gather and its range check at 443-448 are unchanged.
- crates/engine-backend/tests/qwen4.rs: tests 9-10.
- crates/engine-backend/tests/split.rs: extend `a_split_qwen4_gives_what_one_file_gives` (105-150), which already builds a concrete CpuBackend (115) and MetalBackend (123).
- crates/engine-backend/tests/real_logits.rs:
  - the `VORTEX_REAL_ADVICE` switch, documented in the header (lines 9-16);
  - read next to CONCURRENCY (202-203);
  - `set_row_advice` and `row_advice` on its `Backend` wrapper (85-103).
- scripts/mutation-check.py: the entries in section 8.
- Not changed:
  - zero_alloc.rs: its Qwen4 CPU (303-309) and Metal (345-346) runs cover the default-on path.
  - metal/gpu.rs, Vulkan, and state_slots.rs.
- Documents after the real run:
  - docs/STAGE8_STEP_MEASUREMENTS.md: a new section;
  - docs/PROGRESS.md: an entry;
  - docs/OPS_LOG.md: a line for the run.

====================================================================
4. METAL ORDERING
====================================================================
One new block goes in `run_batch`. It sits after the `if let (Some(book), Some(q))` block closes (after metal/mod.rs:1823) and before `let b = &self.bufs;` (1824):
```rust
// Hint every row the gathers below will read, so the OS reads them together.
self.advice.advise(&self.weights, self.weights.embed(), &batch.token_ids, Table::Embedding);
if let (Some(p), Some(q)) = (self.weights.layers().iter().find_map(|l| l.ple.as_ref()), self.qwen4) {
    self.advice.advise(&self.weights, &p.table, &self.ple_rows[..t * q.ple_heads], Table::Ngram);
}
```
- The condition is the gather's own condition (1857-1860), so the hint covers exactly the slice the gather reads (`self.ple_rows[i * heads + h]` for i < t, h < heads).
- Borrows: `self.advice` is a mutable borrow; `self.weights` and `self.ple_rows` are shared borrows of other fields. This compiles in a method body (UNVERIFIED until built).
- The resulting order is:
  1. `book.start` and `hash_ple`
  2. the hints
  3. the index copies
  4. the embedding rows
  5. the n-gram gather (unchanged)
  6. pass, encode, finish (unchanged)
- The index copies and the embedding dequantize run while the reads are in flight.
- Profile mode is unaffected, because nothing that encode or the GPU reads has moved.
- `token_ids` are within the vocabulary. The embedding matrix has vocab rows, and the advisor skips anything past them anyway.
- A tied embedding (output == embed, model.rs:551-557) is also a GPU-wrapped range. A hint on it is harmless.
- The n-gram table is never wrapped for the GPU (host tables, metal/mod.rs:782-794 per two designs; UNVERIFIED by me this session).

====================================================================
5. CPU ORDERING
====================================================================
In `execute_batch_into`, cpu/mod.rs:1135-1142, the code becomes:
```rust
let weights = &*self.weights;
if let Some(r) = self.scratch.rec.as_mut() {
    r.check(batch)?;
    r.start(batch);
    if let Some(q) = &weights.config().qwen4 {
        let rows = r.hash_ple(q, batch);
        if let Some(p) = weights.layers().iter().find_map(|l| l.ple.as_ref()) {
            self.advice.advise(weights, &p.table, rows, Table::Ngram);
        }
    }
}
self.advice.advise(weights, weights.embed(), &batch.token_ids, Table::Embedding);
let result = self.forward(batch, &pool, out);
```
- Borrows: `self.scratch` is a mutable borrow and `self.advice` is a separate field. `weights` already coexists with the scratch borrow today (1135-1137).
- The n-gram reads overlap with the embeddings, the hyper-connection expand, and all of layer 0, because the PLE layer is layer 1 (MODEL_SUPPORT_PLAN.md:91).
- The embedding reads start right away, so their gain is the t rows arriving together, not overlap.
- Vulkan refuses Qwen4 (model.rs gpu_refusal, ~654-680). Embedding hints on Vulkan are left for later.

====================================================================
6. ERROR POLICY
====================================================================
- A hint never fails a batch and never changes a result. madvise cannot change mapped bytes, and every hinted range comes from `row_span`, the same function `row_bytes` reads through.
- A row past its matrix is not hinted. It adds to `skipped`, and the gather still returns its existing fault, "n-gram row {row} is past the table's {rows} rows" (metal/mod.rs:1865-1870, cpu/qwen4.rs:443-448).
- `note()`:
  - On Ok: `run = 0`, and the table's counter goes up by 1.
  - On Err(e): `failures += 1` and `run += 1`.
    - First refusal for this backend:
      `tracing::warn!(error = %e, table, "the OS refused a read-ahead hint for table rows; they are still read, without it")`
    - When `run == FAILURES_BEFORE_OFF` (64): `on = false`, `disabled = true`, and a second warn, "table rows are read one after another from now on", with the counts.
    - That is at most two warnings per backend, and the counters stay visible through `row_advice()`. This meets CLAUDE.md's no-silent-degradation rule without a warning per token.
  - `set_row_advice(true)` clears `run` and `disabled`. Turning it back on is the owner's choice.
- Non-unix: `will_need` returns Unsupported, so the same path warns once and turns off after 64 refusals in the first batch. There is no special case.
- InvalidInput from the range check can only come from an engine bug, because `row_span` asserts and the advisor skips rows out of range. It takes the same path, plus `debug_assert!(e.kind() != InvalidInput)`, so test builds fail loudly.
- Allocation:
  - the success path allocates nothing (memmap2 `advise_range` plus the integer bookkeeping);
  - an io::Error from the OS does not allocate;
  - only the warn's `Display` of an Os error allocates, and only on the failure path, which zero_alloc never reaches.

====================================================================
7. TESTS (no real model)
====================================================================
engine-weights, lib.rs `mod tests` (a temp file mapped with `map_file`):
1. `will_need_accepts_ranges_inside_the_mapping`: offset 0, an unaligned offset, and a range ending on the last byte. All are Ok on unix and Unsupported elsewhere.
2. `will_need_refuses_a_range_past_the_mapping`: on every target, each of these gives kind InvalidInput (asserted by kind, so an ENOMEM from the OS cannot pass for it):
   - `offset + len == map.len() + 1`;
   - a range straddling the end, which memmap2 alone accepts (unix.rs:459);
   - `(usize::MAX, 2)` (overflow).
3. `will_need_reads_cold_pages_in`, cfg(unix), using the libc dev-dependency:
   - Write a 4 MiB file uncached: F_NOCACHE on macOS (as gpu.rs:1524-1525 does); write, `sync_all` and `posix_fadvise(DONTNEED)` on Linux.
   - Map it with `map_file`.
   - Use `mincore` to check that a chosen page is not resident. If it is resident, print "inconclusive" and return without asserting.
   - Call `will_need` on that page without touching it, then poll `mincore` for up to 2 s until the page is resident.
   - This is the only test that proves the hint reaches the kernel.
   - UNVERIFIED: whether macOS mincore reports pages brought in by WILLNEED before they are touched. fault_bench's 5x gain shows the read happens; whether mincore sees it is the open part. If the test is inconclusive on every run, mutation M1 survives, and the mutation report will show that.

engine-weights, gguf.rs `mod tests`:
4. `will_need_refuses_a_missing_part`: `will_need(1, 0, 1)` on a one-file GGUF returns Err(InvalidInput).

engine-backend, model.rs `mod tests` (builds `Matrix` values directly; its fields are pub):
5. `row_spans_tile_the_matrix`:
   - for every row, span.0 equals the previous span's end;
   - the first span starts at `offset`; the last ends at `offset + len_bytes()`;
   - `#[should_panic]` on `row_span(rows)`.

engine-backend, advice.rs `mod tests` (pure, using `advise_with` and a fake hint that records rows into a fixed array):
6. `rows_past_the_matrix_are_skipped_and_the_rest_hinted_in_order`: rows [0, 3, 3, 9, 10, u32::MAX] with limit 10 give hinted == [0, 3, 3, 9], skipped == 2, and ngram_rows == 4. This fixes Design 0's test 5: removing the skip shows up as row 10 being hinted.
7. `a_refusal_warns_once_and_64_in_a_row_turn_it_off`:
   - Feed 63 Err, 1 Ok, then 64 Err.
   - After the first 63 it is still on, with warnings == 1.
   - The Ok resets the run.
   - After the next 64: off, disabled, failures == 127, warnings == 2.
   - Once off, further `advise_with` calls hint nothing.
8. `off_hints_nothing` and `set_true_turns_it_back_on`.

engine-backend integration, tests/qwen4.rs (the tiny Qwen4 `write_qwen4(&Qwen4Spec::joined())`):
9. `row_advice_covers_the_rows_read_and_changes_no_bit`:
   - Runs on CPU with 1 and 4 threads (concrete `backend()`, qwen4.rs:32-38) and on Metal under cfg(target_os = "macos").
   - Run a prompt in chunks plus a few decode steps. Let T be the total tokens processed. The `row_advice()` deltas must be:
     - embed_rows == T;
     - ngram_rows == T * qwen4.ple.num_heads() (engine-core qwen4.rs:140);
     - skipped == 0;
     - failures == 0.
     On a non-unix target, failures > 0 is expected instead.
   - Then a fresh backend with `set_row_advice(false)` on the same tokens: all deltas are 0, and the logits are bit-identical (`to_bits`) to the on run.
   - Also a Llama TinySpec on CPU: ngram_rows == 0 and embed_rows == T.
10. The existing `chunks_and_threads_change_no_bit` (qwen4.rs:302), the Metal parity tests, and the profile test (metal_parity.rs:342) stay green. They run with advice on by default.

tests/split.rs, `a_split_qwen4_gives_what_one_file_gives` (105-150):
- For the 2-part and 3-part sets on CPU and Metal, add `assert_eq!(be.row_advice().failures, 0)` and `assert!(be.row_advice().ngram_rows > 0)`.
- The table sits in a later part, so a hint aimed at the wrong part is refused here. That the table is in a later part with an offset past part 0's length is UNVERIFIED for the fixture.

Zero allocation: no new test. zero_alloc.rs runs Qwen4 joined and sparse on CPU with 1 and 4 threads (303-309) and on Metal in release (345-346), with advice on by default. They must still return 0.

Known gaps:
- A call site that passes a wrong slice of the right length (for example stale rows) would pass test 9. Test 6 covers the loop's exactness, not the call site's choice of slice.
- The warn text itself is not asserted. The `warnings` count is.

====================================================================
8. MUTATIONS (scripts/mutation-check.py)
====================================================================
Entries are (name, crate, file, old, new[, "metal"]), with BK = "crates/engine-backend/src/" (mutation-check.py:31). Each old text must be pinned to the committed code and must occur exactly once.

M1. "advice: the hint never reaches the kernel"
- Crate and file: engine-weights, crates/engine-weights/src/lib.rs.
- Change: `map.advise_range(memmap2::Advice::WillNeed, offset, len)` becomes `{ let _ = (map, offset, len); Ok(()) }`.
- Caught by: test 3 (see its UNVERIFIED note).

M2. "advice: the whole-range check trusts memmap2"
- Crate and file: engine-weights, lib.rs.
- Change: `offset.checked_add(len).is_none_or(|end| end > map.len())` becomes `offset > map.len() || len > map.len()`.
- Caught by: test 2.

M3. "advice: rows past the matrix are hinted"
- File: BK+"advice.rs".
- Change: `if row >= limit {` becomes `if false {`.
- Caught by: test 6.

M4. "advice: every refusal is warned"
- File: advice.rs.
- Change: the warn-once guard `!self.warned` becomes `true`.
- Caught by: test 7.

M5. "advice: one refusal turns it off"
- File: advice.rs.
- Change: `const FAILURES_BEFORE_OFF: u32 = 64;` becomes `= 1;`.
- Caught by: test 7.

M6. "advice: a success does not reset the run"
- File: advice.rs.
- Change: `self.run = 0;` becomes `{}`.
- Caught by: test 7.

M7. "advice: the switch is ignored"
- File: advice.rs.
- Change: `if !self.on { return; }` becomes `if false { return; }`.
- Caught by: test 8 and test 9's off run.

M8. "advice: the CPU hints no n-gram rows"
- File: BK+"cpu/mod.rs".
- Change: the `self.advice.advise(weights, &p.table, rows, Table::Ngram);` line becomes `let _ = rows;`.
- Caught by: test 9 (CPU).

M9. "advice: the CPU hints no embedding rows"
- File: cpu/mod.rs.
- Change: the Embedding advise line becomes `{}`.
- Caught by: test 9.

M10. "advice: Metal hints only the first token's n-gram rows" ("metal")
- File: BK+"metal/mod.rs".
- Change: `&self.ple_rows[..t * q.ple_heads]` becomes `&self.ple_rows[..q.ple_heads]`.
- Caught by: test 9 (Metal).

M11. "advice: Metal hints no embedding rows" ("metal")
- File: metal/mod.rs.
- Change: the Embedding advise line becomes `{}`.
- Caught by: test 9 (Metal).

M12. "advice: rows hinted in file 0 whatever their file"
- File: BK+"model.rs".
- Change: `self.source.will_need(m.part, start, len)` becomes `self.source.will_need(0, start, len)`.
- Caught by: the split.rs failures == 0 assertion. This is UNVERIFIED until run: if the fixture's part 0 is longer than the table's offset, the mutation survives, and the script will say so.

M13. "row span: off by one row"
- File: model.rs.
- Change: `self.offset + row * self.row_bytes` becomes `self.offset + (row + 1) * self.row_bytes`.
- Caught by: test 5 and every parity test. This shows that the hint and the read share one span.

The `hash_ple` return slice could also be mutated (`[..batch.num_tokens() * heads]` to `[..heads]`); test 9 on the CPU catches it. Add it as M14 if the script's budget allows.

====================================================================
9. MEASUREMENT PLAN AND EXPECTED NUMBERS
====================================================================
Preconditions: the owner's word, Docker stopped, about 36 GB free for Metal, and the Mac checked free (compute scaling, swap, memory pressure), per project memory. Log the run in docs/OPS_LOG.md.

- Switch: `VORTEX_REAL_ADVICE=1|0|alt` in tests/real_logits.rs (default 1).
  - With `alt`, the harness calls `be.set_row_advice(step % 2 == 0)` before each decode step and before each prefill chunk.
  - `report` prints `row_advice()`.
- Timers: the same temporary per-step timers in `run_batch` as STAGE8_STEP_MEASUREMENTS.md used (slots/indices, embedding rows, n-gram rows, encode, commit-to-done), plus one around the hint block. Remove them afterwards.
  - The embedding and n-gram rows are timed separately, so each table's effect shows without a separate switch.
- Runs:
  - (a) Metal, new text, `alt`, `VORTEX_REAL_CHUNK=32` so that prefill chunks alternate too, then about 269 decode steps. Compare the median, mean and max of the n-gram-row and embedding-row times on hinted and unhinted steps and chunks.
  - (b) The same text again, warm, `alt`. This measures the cost of hinting resident pages.
  - (c) Whole-run A/B: new text A with `=1` against new text B of the same length with `=0`, then swap the texts. Record decode s/step and prefill time.
  - (d) Page-cache cost:
    - `vm_stat` pageins before and after one 512-token prefill chunk, on against off, each with fresh text;
    - the `/usr/bin/footprint` peak (the project's memory-measurement rule).
  - (e) CPU, one run of (c), to see how much of the n-gram time layer 0 hides.
- Bits: the stdout JSON steps for `=1`, `=0` and `alt` on the same text must be identical (`diff`).
- Acceptance before the default stays on:
  - new-text decode at least 1.5 ms a step faster at the median;
  - warm text no worse than +50 us a step at the median;
  - pageins with hints at most 1.2x those without;
  - failures 0.
- Expected (estimates from fault_bench; UNVERIFIED in-engine):
  - Metal decode, new text: n-gram rows from a 2,529 us median to about 400-500 us. That saves about 2.0-2.1 ms of a ~22.5 ms step (6.04 s / 268), about 9%, so about 5.5 s instead of 6.04 s over 268 steps.
  - Embedding: the mean of 0.31 ms should fall, and the 14 ms worst cases should shrink (UNVERIFIED).
  - Prefill, 201 tokens (3,216 rows): about 467 ms becomes about 35-45 ms at the 1,024-row rate of 10.9 us a row. That rate is UNVERIFIED at 3,216 rows.
  - A 512-token chunk (8,192 rows): about 1.19 s serial becomes about 89 ms (UNVERIFIED past 1,024 rows).
  - CPU: the same read reduction, partly hidden behind layer 0. Real-model layer-0 CPU time is UNVERIFIED.
  - Warm text: about +17 madvise calls a step; their cost is UNVERIFIED, and run (b) measures it.

====================================================================
10. RISKS
====================================================================
- R1 Profile mode: no reorder, so no hazard. The profile parity test (metal_parity.rs:342) runs with the hints on.
- R2 Page-cache pressure on 16 GB machines:
  - Only rows read in the same batch are hinted, and those are faulted in today anyway. There is no lookahead and no cap.
  - At most 8,192 + 512 pages per 512-token chunk: about 136 MiB of clean, droppable file pages at 16 KiB.
  - Whether macOS or Linux reads clusters beyond each hinted page is UNVERIFIED. Run (d) measures it. If it is large, the fix is a window cap (left for later).
- R3 Syscall cost: 8,704 calls per 512-token chunk and 17 per decode step, cost UNVERIFIED. Runs (a) and (b) measure it. If it is significant, skip a hint when the previous row's page is the same one; that is allocation-free.
- R4 Linux: MADV_WILLNEED on a private read-only file mapping starts readahead (4 KiB pages; a 72-byte row can span two pages, and the alignment covers it). It may block briefly while submitting I/O (UNVERIFIED). Linux CI runs the tiny models only.
- R5 A row repeated in a batch is hinted twice and read twice. That is harmless.
- R6 Residency and wired memory: the n-gram table is read on the host and not wrapped for the GPU (per Designs 1 and 2; UNVERIFIED by me). A tied embedding's range is wrapped, and a hint on it is harmless.
- R7 A batch that fails after the hints has only warmed pages. Results are unaffected.
- R8 The mincore test may be inconclusive on some machines (see test 3). It never gives a false pass.
- R9 Each backend has its own Advisor, so one backend turning off does not affect another on the same Arc. Each warns once, by design.
- R10 Pre-existing hazard, not introduced here: `self.encode(&pass, ..)?` (metal/mod.rs:1888) can return between `gpu.pass()` and `finish()`, dropping an encoder that was never ended. The repo says Metal stops the process for that (gpu.rs:940-941). The owner decides whether to fix it separately (severity medium).

====================================================================
11. LEFT FOR LATER
====================================================================
- Deferred uploads after `encode` on Metal, to hide the remaining ~0.4 ms. Do this only if the in-engine numbers show it matters, and only as a separate change that:
  - is gated on `!pass.profiling()`;
  - adds `Pass::abandon` on every error path;
  - checks the row range before `gpu.pass()`;
  - extends the profile parity test (metal_parity.rs:342-398) with Qwen4.
  Never in the ungated form.
- Hinting the next prefill chunk's rows while this chunk's GPU work runs. This needs a non-mutating `SlotBook::peek_ple` and a lookahead API.
- A window cap for huge prefills, if run (d) shows read-ahead beyond the hinted pages.
- Same-page coalescing, if run (b) shows a syscall cost.
- Embedding hints in Vulkan's embedding loop (vulkan/mod.rs ~1203).
- F_RDADVISE (macOS, measured equal in fault_bench) or PrefetchVirtualMemory on Windows: neither is reachable through memmap2.
- Hinting as soon as argmax returns (lever 2 in STAGE8_STEP_MEASUREMENTS.md).

Before any commit: `cargo +1.100.1 clippy`, scripts/ci-local equivalents on a clean checkout, then the mutation entries.

Key files: /Volumes/ARGUS5/PROJECTS/LLMario/.claude/worktrees/kind-easley-68624b/vortex-engine/crates/engine-backend/src/metal/mod.rs, .../crates/engine-backend/src/cpu/mod.rs, .../crates/engine-backend/src/cpu/qwen4.rs, .../crates/engine-backend/src/model.rs, .../crates/engine-weights/src/lib.rs, .../crates/engine-weights/src/gguf.rs, .../crates/engine-weights/src/safetensors.rs, .../crates/engine-backend/tests/{qwen4.rs,split.rs,real_logits.rs,zero_alloc.rs}, .../scripts/mutation-check.py