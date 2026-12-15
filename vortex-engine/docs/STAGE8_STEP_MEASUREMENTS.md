# Stage 8: the measurements behind "where a step's time goes" (2026-12-15)

The tests and raw output behind the section "Stage 8: where a step's time goes" in
MODEL_SUPPORT_PLAN.md, kept so the numbers can be checked and measured again. They are not
part of the build: each was pasted into a `tests` module for one run, then removed.

**To run one again:**
1. Paste it into `mod tests` at the end of `crates/engine-backend/src/metal/mod.rs`. For
   `zz_concurrent` and its helper `zz_concurrent_pass`, use `mod tests` of `metal/gpu.rs`
   instead: the helper builds a `Pass` itself.
2. Run `cargo test --release -p engine-backend --lib metal::tests::zz_step -- --nocapture`,
   or `metal::gpu::tests::zz_concurrent`.
3. Remove it again.

**Limits, which an independent check pointed out:**
- The matrix tests reuse one weight buffer for every call, so a matrix of a few MB may stay
  in the GPU's caches. A real step reads each of about 3.1 GB of weights once, so these
  times are lower bounds.
- `zz_concurrent` measures calls that do not depend on each other. In a real step most do.
- Each was run once on an Apple M4 Max (64 GB) with Docker running and the GPU warmed by
  the test.

## `zz_step`: each matrix a step reads, at today's shape and at every other shape

```rust
    #[test]
    fn zz_step() {
        let gpu = Gpu::new().unwrap();
        // Warm the GPU clock.
        {
            let a = gpu.alloc(64 << 20).unwrap();
            let b = gpu.alloc(64 << 20).unwrap();
            for _ in 0..40 { let pass = gpu.pass().unwrap(); for _ in 0..50 { pass.run(Kernel::Swiglu, &((16u32 << 20) as u32), &[(&a, 0), (&b, 0)], Grid::Threads(16 << 20, 1, 1)); } pass.finish().unwrap(); }
        }
        // The fixed cost of a dispatch: 2,000 tiny dependent calls in one pass.
        {
            let a = gpu.alloc(64).unwrap();
            let b = gpu.alloc(64).unwrap();
            let mut best = f64::MAX;
            for _ in 0..5 { let pass = gpu.pass().unwrap(); for _ in 0..2000 { pass.run(Kernel::Swiglu, &16u32, &[(&a, 0), (&b, 0)], Grid::Threads(16, 1, 1)); } best = best.min(pass.finish().unwrap() / 2000.0); }
            eprintln!("FLOOR swiglu 16 elements: {:.2} us a call", best * 1e6);
        }
        // (name, kernel, rows, cols, row_bytes, experts (0 = plain), picks, x_div, per step)
        let q8 = |c: usize| c / 32 * 34;
        let k4 = |c: usize| c / 256 * 144;
        let k5 = |c: usize| c / 256 * 176;
        let k6 = |c: usize| c / 256 * 210;
        let cases: Vec<(&str, Kernel, usize, usize, usize, usize, usize, usize, usize)> = vec![
            ("floor q8_0 1x64", Kernel::GemvQ8_0, 1, 64, q8(64), 0, 1, 1, 0),
            ("q8 attn_qkv_gate", Kernel::GemvQ8_0, 12288, 2048, q8(2048), 0, 1, 1, 30),
            ("q8 attn_q", Kernel::GemvQ8_0, 8192, 2048, q8(2048), 0, 1, 1, 10),
            ("q8 attn_k/v", Kernel::GemvQ8_0, 512, 2048, q8(2048), 0, 1, 1, 20),
            ("q8 attn_output", Kernel::GemvQ8_0, 2048, 4096, q8(4096), 0, 1, 1, 10),
            ("q8 ssm_out", Kernel::GemvQ8_0, 2048, 4096, q8(4096), 0, 1, 1, 30),
            ("q8 ssm_beta_alpha", Kernel::GemvQ8_0, 64, 2048, q8(2048), 0, 1, 1, 30),
            ("q8 hc_up", Kernel::GemvQ8_0, 8192, 256, q8(256), 0, 1, 1, 80),
            ("q8 hc_down_inject", Kernel::GemvQ8_0, 260, 8192, q8(8192), 0, 1, 1, 80),
            ("q8 shexp_up/gate", Kernel::GemvQ8_0, 512, 2048, q8(2048), 0, 1, 1, 80),
            ("q8 shexp_down", Kernel::GemvQ8_0, 2048, 512, q8(512), 0, 1, 1, 40),
            ("q6k output head", Kernel::GemvQ6K, 248320, 2048, k6(2048), 0, 1, 1, 1),
            ("q6k expert down x8", Kernel::GemvQ6K, 2048, 512, k6(512), 256, 8, 1, 24),
            ("q5k expert down x8", Kernel::GemvQ5K, 2048, 512, k5(512), 256, 8, 1, 16),
            ("q5k expert gate/up x8", Kernel::GemvQ5K, 512, 2048, k5(2048), 256, 8, 8, 32),
            ("q4k expert gate/up x8", Kernel::GemvQ4K, 512, 2048, k4(2048), 256, 8, 8, 48),
        ];
        let mut step_now = 0.0;
        let mut step_best = 0.0;
        for &(name, kernel, rows, cols, row_bytes, experts, picks_n, x_div, per_step) in &cases {
            let one = rows * row_bytes;
            let total = one * experts.max(1);
            let w = gpu.alloc(total.next_multiple_of(16384)).unwrap();
            let mut state = 0x9E37_79B9_7F4A_7C15u64 ^ rows as u64;
            for b in unsafe { w.view_mut::<u8>(total) }.iter_mut() { state ^= state << 13; state ^= state >> 7; state ^= state << 17; *b = (state >> 40) as u8 & 0x3f; }
            let inputs = picks_n.div_ceil(x_div);
            let x = gpu.alloc((inputs * cols * 4).max(64)).unwrap();
            for (i, v) in unsafe { x.view_mut::<f32>(inputs * cols) }.iter_mut().enumerate() { *v = ((i * 7919) % 1000) as f32 / 1000.0 - 0.5; }
            let y = gpu.alloc(picks_n * rows * 4).unwrap();
            let v = gpu.alloc(64).unwrap();
            let pk = gpu.alloc(64).unwrap();
            for (i, p) in unsafe { pk.view_mut::<u32>(8) }.iter_mut().enumerate() { *p = (i as u32 * 37 + 11) % 256; }
            let chunks = cols.div_ceil(CHUNK);
            let width = gpu.width(kernel);
            let most = gpu.max_group(kernel).min(GEMV_THREADS);
            let picked = gemv_shape(cols, width, most);
            let mut combos = vec![picked];
            for threads in [32usize, 64, 128, 256, 512, 1024] {
                if threads > most { continue; }
                for group_rows in [1usize, 2, 4, 8, 16, 32, 64] {
                    if group_rows > threads || group_rows * chunks > GEMV_PARTS || (group_rows, threads) == picked { continue; }
                    combos.push((group_rows, threads));
                }
            }
            let reps = if one * experts.max(1) / experts.max(1) * picks_n > 100 << 20 { 5 } else { 40 };
            let mut reference: Option<Vec<u32>> = None;
            let mut results = Vec::new();
            for &(group_rows, threads) in &combos {
                let params = GemvParams { weight_offset: 0, rows: rows as u32, cols: cols as u32, row_bytes: row_bytes as u32, tokens: picks_n as u32, has_bias: 0, bias_offset: 0, group_rows: group_rows as u32, threads: threads as u32, expert_stride: one as u64, x_div: x_div as u32, indirect: (experts > 0) as u32 };
                let grid = Grid::Shared(threads, gemv_shared_bytes(group_rows, cols), rows.div_ceil(group_rows), picks_n, 1);
                let bufs = [(&w, 0), (&x, 0), (&y, 0), (&v, 0), (&pk, 0)];
                { let pass = gpu.pass().unwrap(); for _ in 0..reps { pass.run(kernel, &params, &bufs, grid); } pass.finish().unwrap(); }
                let mut best = f64::MAX;
                for _ in 0..3 { let pass = gpu.pass().unwrap(); for _ in 0..reps { pass.run(kernel, &params, &bufs, grid); } best = best.min(pass.finish().unwrap() / reps as f64); }
                let out = unsafe { y.view::<u32>(picks_n * rows) }.to_vec();
                let same = match &reference { None => { reference = Some(out); true } Some(r) => *r == out };
                assert!(same, "{name} ({group_rows},{threads}) changed the bits");
                results.push((best, group_rows, threads));
            }
            let read = (one * picks_n.min(experts.max(1))) as f64;
            let now = results[0];
            let fastest = results.iter().copied().fold(now, |a, b| if b.0 < a.0 { b } else { a });
            step_now += now.0 * per_step as f64;
            step_best += fastest.0 * per_step as f64;
            eprintln!("{name:22} now ({:2},{:4}) {:8.1} us {:6.0} GB/s | best ({:2},{:4}) {:8.1} us {:6.0} GB/s | x{per_step}/step: {:.2} -> {:.2} ms",
                now.1, now.2, now.0 * 1e6, read / now.0 / 1e9, fastest.1, fastest.2, fastest.0 * 1e6, read / fastest.0 / 1e9, now.0 * per_step as f64 * 1e3, fastest.0 * per_step as f64 * 1e3);
            let mut sorted = results.clone();
            sorted.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
            eprintln!("    top: {}", sorted.iter().take(4).map(|r| format!("({},{}) {:.1}", r.1, r.2, r.0 * 1e6)).collect::<Vec<_>>().join("  "));
        }
        eprintln!("STEP these matrices: {:.2} ms now, {:.2} ms at each one's best shape", step_now * 1e3, step_best * 1e3);
    }
```

Output (the "now" figures for the expert products were distorted by measuring them first on
a freshly written buffer; see `zz_order`):

```text
FLOOR swiglu 16 elements: 1.01 us a call
floor q8_0 1x64        now (32,  32)      2.6 us      0 GB/s | best ( 4,  32)      2.5 us      0 GB/s | x0/step: 0.00 -> 0.00 ms
    top: (4,32) 2.5  (8,32) 2.5  (16,1024) 2.5  (32,1024) 2.5
q8 attn_qkv_gate       now ( 1,  32)     55.9 us    478 GB/s | best ( 8, 512)     46.8 us    571 GB/s | x30/step: 1.68 -> 1.40 ms
    top: (8,512) 46.8  (8,256) 47.3  (4,128) 47.4  (4,256) 47.6
q8 attn_q              now ( 1,  32)     38.8 us    459 GB/s | best ( 8, 512)     32.1 us    556 GB/s | x10/step: 0.39 -> 0.32 ms
    top: (8,512) 32.1  (16,1024) 32.4  (16,512) 32.5  (4,256) 32.6
q8 attn_k/v            now ( 1,  32)      5.9 us    188 GB/s | best ( 1,  64)      5.7 us    196 GB/s | x20/step: 0.12 -> 0.11 ms
    top: (1,64) 5.7  (1,128) 5.7  (2,64) 5.7  (2,128) 5.7
q8 attn_output         now ( 1,  64)     20.7 us    430 GB/s | best ( 4, 512)     18.4 us    485 GB/s | x10/step: 0.21 -> 0.18 ms
    top: (4,512) 18.4  (4,256) 18.6  (4,128) 18.7  (2,256) 18.9
q8 ssm_out             now ( 1,  64)     20.5 us    436 GB/s | best ( 4, 512)     18.3 us    486 GB/s | x30/step: 0.61 -> 0.55 ms
    top: (4,512) 18.3  (4,256) 18.4  (4,128) 18.5  (2,128) 18.6
q8 ssm_beta_alpha      now ( 1,  32)      4.4 us     31 GB/s | best ( 1, 512)      4.4 us     32 GB/s | x30/step: 0.13 -> 0.13 ms
    top: (1,512) 4.4  (1,32) 4.4  (2,512) 4.4  (1,1024) 4.4
q8 hc_up               now ( 8,  32)      5.3 us    417 GB/s | best ( 8,  64)      5.3 us    418 GB/s | x80/step: 0.43 -> 0.43 ms
    top: (8,64) 5.3  (8,32) 5.3  (8,128) 5.5  (16,64) 5.5
q8 hc_down_inject      now ( 1, 128)     13.7 us    165 GB/s | best ( 1,  64)     12.5 us    182 GB/s | x80/step: 1.10 -> 1.00 ms
    top: (1,64) 12.5  (2,256) 12.5  (1,512) 12.6  (2,128) 12.7
q8 shexp_up/gate       now ( 1,  32)      5.7 us    195 GB/s | best ( 1,  32)      5.7 us    195 GB/s | x80/step: 0.46 -> 0.46 ms
    top: (1,32) 5.7  (2,128) 5.7  (1,128) 5.8  (2,64) 5.8
q8 shexp_down          now ( 4,  32)      4.6 us    242 GB/s | best ( 4,  64)      4.2 us    267 GB/s | x40/step: 0.18 -> 0.17 ms
    top: (4,64) 4.2  (4,128) 4.2  (8,128) 4.2  (8,64) 4.3
q6k output head        now ( 1,  32)   1463.4 us    285 GB/s | best (16, 512)   1296.4 us    322 GB/s | x1/step: 1.46 -> 1.30 ms
    top: (16,512) 1296.4  (32,1024) 1296.9  (8,256) 1309.6  (8,512) 1309.8
q6k expert down x8     now ( 4,  32)     23.7 us    290 GB/s | best (16, 256)     21.3 us    323 GB/s | x24/step: 0.57 -> 0.51 ms
    top: (16,256) 21.3  (32,256) 21.4  (32,512) 21.4  (8,256) 21.6
q5k expert down x8     now ( 4,  32)     27.3 us    211 GB/s | best ( 8,  64)     18.8 us    307 GB/s | x16/step: 0.44 -> 0.30 ms
    top: (8,64) 18.8  (32,256) 18.8  (32,512) 18.8  (16,256) 18.8
q5k expert gate/up x8  now ( 1,  32)     42.6 us    135 GB/s | best ( 4, 256)     21.7 us    266 GB/s | x32/step: 1.36 -> 0.69 ms
    top: (4,256) 21.7  (8,256) 21.7  (8,1024) 22.3  (8,128) 22.4
q4k expert gate/up x8  now ( 1,  32)    103.7 us     45 GB/s | best ( 8, 256)     20.2 us    234 GB/s | x48/step: 4.98 -> 0.97 ms
    top: (8,256) 20.2  (8,128) 20.3  (2,64) 20.5  (2,128) 20.6
STEP these matrices: 14.11 ms now, 8.52 ms at each one's best shape
```

## `zz_order`: the expert products and the output head, today's shape first and last

```rust
    #[test]
    fn zz_order() {
        let gpu = Gpu::new().unwrap();
        {
            let a = gpu.alloc(64 << 20).unwrap();
            let b = gpu.alloc(64 << 20).unwrap();
            for _ in 0..40 { let pass = gpu.pass().unwrap(); for _ in 0..50 { pass.run(Kernel::Swiglu, &((16u32 << 20) as u32), &[(&a, 0), (&b, 0)], Grid::Threads(16 << 20, 1, 1)); } pass.finish().unwrap(); }
        }
        let k4 = |c: usize| c / 256 * 144;
        let k5 = |c: usize| c / 256 * 176;
        let k6 = |c: usize| c / 256 * 210;
        let cases: Vec<(&str, Kernel, usize, usize, usize, usize, usize, usize, Vec<(usize, usize)>)> = vec![
            ("q4k expert gate/up x8", Kernel::GemvQ4K, 512, 2048, k4(2048), 256, 8, 8, vec![(1, 32), (8, 256), (1, 32), (2, 64), (8, 256), (1, 32)]),
            ("q5k expert gate/up x8", Kernel::GemvQ5K, 512, 2048, k5(2048), 256, 8, 8, vec![(1, 32), (4, 256), (1, 32), (4, 256), (1, 32)]),
            ("q5k expert down x8", Kernel::GemvQ5K, 2048, 512, k5(512), 256, 8, 1, vec![(4, 32), (8, 64), (4, 32), (8, 64)]),
            ("q6k expert down x8", Kernel::GemvQ6K, 2048, 512, k6(512), 256, 8, 1, vec![(4, 32), (16, 256), (4, 32), (16, 256)]),
            ("q6k output head", Kernel::GemvQ6K, 248320, 2048, k6(2048), 0, 1, 1, vec![(1, 32), (16, 512), (1, 32), (16, 512)]),
        ];
        for (name, kernel, rows, cols, row_bytes, experts, picks_n, x_div, combos) in cases {
            let one = rows * row_bytes;
            let total = one * experts.max(1);
            let w = gpu.alloc(total.next_multiple_of(16384)).unwrap();
            let mut state = 0x9E37_79B9_7F4A_7C15u64 ^ rows as u64;
            for b in unsafe { w.view_mut::<u8>(total) }.iter_mut() { state ^= state << 13; state ^= state >> 7; state ^= state << 17; *b = (state >> 40) as u8 & 0x3f; }
            let inputs = picks_n.div_ceil(x_div);
            let x = gpu.alloc((inputs * cols * 4).max(64)).unwrap();
            for (i, v) in unsafe { x.view_mut::<f32>(inputs * cols) }.iter_mut().enumerate() { *v = ((i * 7919) % 1000) as f32 / 1000.0 - 0.5; }
            let y = gpu.alloc(picks_n * rows * 4).unwrap();
            let v = gpu.alloc(64).unwrap();
            let pk = gpu.alloc(64).unwrap();
            for (i, p) in unsafe { pk.view_mut::<u32>(8) }.iter_mut().enumerate() { *p = (i as u32 * 37 + 11) % 256; }
            let reps = if rows > 100_000 { 5 } else { 40 };
            let mut line = format!("{name:22}");
            for (group_rows, threads) in combos {
                let params = GemvParams { weight_offset: 0, rows: rows as u32, cols: cols as u32, row_bytes: row_bytes as u32, tokens: picks_n as u32, has_bias: 0, bias_offset: 0, group_rows: group_rows as u32, threads: threads as u32, expert_stride: one as u64, x_div: x_div as u32, indirect: (experts > 0) as u32 };
                let grid = Grid::Shared(threads, gemv_shared_bytes(group_rows, cols), rows.div_ceil(group_rows), picks_n, 1);
                let bufs = [(&w, 0), (&x, 0), (&y, 0), (&v, 0), (&pk, 0)];
                { let pass = gpu.pass().unwrap(); for _ in 0..reps { pass.run(kernel, &params, &bufs, grid); } pass.finish().unwrap(); }
                let mut best = f64::MAX;
                for _ in 0..3 { let pass = gpu.pass().unwrap(); for _ in 0..reps { pass.run(kernel, &params, &bufs, grid); } best = best.min(pass.finish().unwrap() / reps as f64); }
                line += &format!("  ({group_rows},{threads}) {:.1}", best * 1e6);
            }
            eprintln!("ORDER {line}");
        }
    }
```

```text
ORDER q4k expert gate/up x8   (1,32) 24.8  (8,256) 22.9  (1,32) 24.7  (2,64) 23.8  (8,256) 21.5  (1,32) 24.6
ORDER q5k expert gate/up x8   (1,32) 28.4  (4,256) 24.4  (1,32) 27.3  (4,256) 26.2  (1,32) 25.2
ORDER q5k expert down x8      (4,32) 25.5  (8,64) 27.2  (4,32) 26.0  (8,64) 24.7
ORDER q6k expert down x8      (4,32) 36.0  (16,256) 31.1  (4,32) 31.6  (16,256) 21.1
ORDER q6k output head         (1,32) 1467.3  (16,512) 1294.7  (1,32) 1464.5  (16,512) 1295.4
```

## `zz_encode`: how long the CPU takes to encode a step-sized pass

```rust
    #[test]
    fn zz_encode() {
        let gpu = Gpu::new().unwrap();
        let a = gpu.alloc(64 << 20).unwrap();
        let b = gpu.alloc(64 << 20).unwrap();
        for _ in 0..40 { let pass = gpu.pass().unwrap(); for _ in 0..50 { pass.run(Kernel::Swiglu, &((16u32 << 20) as u32), &[(&a, 0), (&b, 0)], Grid::Threads(16 << 20, 1, 1)); } pass.finish().unwrap(); }
        let cols = 2048; let rows = 512; let row_bytes = cols / 32 * 34;
        let w = gpu.alloc(rows * row_bytes).unwrap(); let x = gpu.alloc(cols * 4).unwrap(); let y = gpu.alloc(rows * 4).unwrap();
        let v = gpu.alloc(64).unwrap(); let pk = gpu.alloc(64).unwrap();
        let params = GemvParams { weight_offset: 0, rows: rows as u32, cols: cols as u32, row_bytes: row_bytes as u32, tokens: 1, has_bias: 0, bias_offset: 0, group_rows: 1, threads: 32, expert_stride: 0, x_div: 1, indirect: 0 };
        for round in 0..3 {
            let pass = gpu.pass().unwrap();
            let t0 = std::time::Instant::now();
            for i in 0..1343 {
                if i % 3 == 0 {
                    pass.run(Kernel::GemvQ8_0, &params, &[(&w, 0), (&x, 0), (&y, 0), (&v, 0), (&pk, 0)], Grid::Shared(32, 128, rows, 1, 1));
                } else {
                    pass.run(Kernel::Swiglu, &2048u32, &[(&a, 0), (&b, 0)], Grid::Threads(2048, 1, 1));
                }
            }
            let encode = t0.elapsed().as_secs_f64();
            let t1 = std::time::Instant::now();
            let g = pass.finish().unwrap();
            let wait = t1.elapsed().as_secs_f64();
            eprintln!("ENCODE round {round}: 1,343 calls encoded in {:.2} ms ({:.2} us a call); GPU {:.2} ms; commit to done {:.2} ms", encode * 1e3, encode / 1343.0 * 1e6, g * 1e3, wait * 1e3);
        }
    }
```

```text
ENCODE round 0: 1,343 calls encoded in 0.31 ms (0.23 us a call); GPU 3.66 ms; commit to done 4.23 ms
ENCODE round 1: 1,343 calls encoded in 0.21 ms (0.16 us a call); GPU 3.55 ms; commit to done 3.71 ms
ENCODE round 2: 1,343 calls encoded in 0.18 ms (0.13 us a call); GPU 3.69 ms; commit to done 3.87 ms
```

## `zz_concurrent`: serial against concurrent encoder, independent calls

```rust
    fn zz_concurrent_pass(gpu: &Gpu) -> Pass<'_> {
        use objc2_metal::{MTLCommandBuffer, MTLCommandQueue, MTLDispatchType};
        let commands = gpu.queue.commandBuffer().unwrap();
        let encoder = commands.computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent).unwrap();
        Pass { gpu, commands: RefCell::new(commands), encoder: RefCell::new(encoder), profiling: false, fault: RefCell::new(None) }
    }

    #[test]
    fn zz_concurrent() {
        let gpu = Gpu::new().unwrap();
        let big_a = gpu.alloc(64 << 20).unwrap();
        let big_b = gpu.alloc(64 << 20).unwrap();
        for _ in 0..40 { let pass = gpu.pass().unwrap(); for _ in 0..50 { pass.run(Kernel::Swiglu, &((16u32 << 20) as u32), &[(&big_a, 0), (&big_b, 0)], Grid::Threads(16 << 20, 1, 1)); } pass.finish().unwrap(); }
        let pairs: Vec<(Buf, Buf)> = (0..64).map(|_| (gpu.alloc(16384).unwrap(), gpu.alloc(16384).unwrap())).collect();
        let cols = 2048; let rows = 512; let row_bytes = cols / 32 * 34;
        let w = gpu.alloc(rows * row_bytes).unwrap(); let x = gpu.alloc(cols * 4).unwrap();
        let ys: Vec<Buf> = (0..64).map(|_| gpu.alloc(rows * 4).unwrap()).collect();
        let v = gpu.alloc(64).unwrap(); let pk = gpu.alloc(64).unwrap();
        let params = super::super::GemvParams { weight_offset: 0, rows: rows as u32, cols: cols as u32, row_bytes: row_bytes as u32, tokens: 1, has_bias: 0, bias_offset: 0, group_rows: 1, threads: 32, expert_stride: 0, x_div: 1, indirect: 0 };
        for (label, gemv) in [("tiny swiglu x1343", false), ("q8 512x2048 gemv x400", true)] {
            for mode in ["serial", "concurrent"] {
                let mut best = f64::MAX;
                for _ in 0..5 {
                    let pass = if mode == "serial" { gpu.pass().unwrap() } else { zz_concurrent_pass(&gpu) };
                    let n = if gemv { 400 } else { 1343 };
                    for i in 0..n {
                        if gemv {
                            pass.run(Kernel::GemvQ8_0, &params, &[(&w, 0), (&x, 0), (&ys[i % 64], 0), (&v, 0), (&pk, 0)], Grid::Shared(32, 128, rows, 1, 1));
                        } else {
                            let (a, b) = &pairs[i % 64];
                            pass.run(Kernel::Swiglu, &1024u32, &[(a, 0), (b, 0)], Grid::Threads(1024, 1, 1));
                        }
                    }
                    best = best.min(pass.finish().unwrap());
                }
                eprintln!("CONC {label:24} {mode:10} {:.3} ms", best * 1e3);
            }
        }
    }
```

```text
CONC tiny swiglu x1343        serial     1.506 ms
CONC tiny swiglu x1343        concurrent 0.446 ms
CONC q8 512x2048 gemv x400    serial     2.155 ms
CONC q8 512x2048 gemv x400    concurrent 1.218 ms
```

## The harness's `top_two` alone

`top_two` is copied from `crates/engine-backend/tests/real_logits.rs`. Built with
`rustc -O -C target-cpu=native`, it runs on synthetic logits:

```rust
fn top_two(logits: &[f32]) -> [(u32, f64); 2] {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum: f64 = logits.iter().map(|&l| (l as f64 - max).exp()).sum();
    let norm = max + sum.ln();
    let mut best = [(0u32, f64::NEG_INFINITY); 2];
    for (i, &l) in logits.iter().enumerate() {
        let lp = l as f64 - norm;
        if lp > best[0].1 {
            best[1] = best[0];
            best[0] = (i as u32, lp);
        } else if lp > best[1].1 {
            best[1] = (i as u32, lp);
        }
    }
    best
}
fn main() {
    let logits: Vec<f32> = (0..248320).map(|i| ((i * 7919) % 1000) as f32 / 100.0 - 5.0).collect();
    let mut best = f64::MAX;
    let mut keep = 0u32;
    for _ in 0..50 {
        let t = std::time::Instant::now();
        let r = top_two(std::hint::black_box(&logits));
        best = best.min(t.elapsed().as_secs_f64());
        keep ^= r[0].0;
    }
    println!("top_two over 248,320 logits: {:.2} ms (best of 50) {keep}", best * 1e3);
}
```

```text
top_two over 248,320 logits: 0.65 ms (best of 50) 0
```
