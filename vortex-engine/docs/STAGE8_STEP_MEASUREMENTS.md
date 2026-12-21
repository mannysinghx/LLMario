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

## `zz_overlap`: a simulated MoE block, serial against concurrent stages (design input)

These are the measurements behind the design "Stage 8: run the shared expert beside the routed
experts" in MODEL_SUPPORT_PLAN.md. Paste it into `mod tests` of `metal/gpu.rs`, with its
helpers, and run `cargo test --release -p engine-backend --lib
metal::gpu::tests::zz_overlap -- --nocapture`.

- It uses synthetic weights at Qwen4's shapes and one token. A router per layer makes the
  picks differ; one set of experts and one shared expert are reused.
- The output checksum of the last layer is the same in every variant.
- The "S" lines test whether a barrier on named buffers waits only for calls that touch
  those buffers. The "X" lines test what switching encoders costs.

```rust
    fn zz_conc_pass(gpu: &Gpu) -> Pass<'_> {
        use objc2_metal::MTLDispatchType;
        let commands = gpu.queue.commandBuffer().unwrap();
        let encoder = commands.computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent).unwrap();
        Pass { gpu, commands: RefCell::new(commands), encoder: RefCell::new(encoder), profiling: false, fault: RefCell::new(None) }
    }

    fn zz_barrier(pass: &Pass<'_>) {
        pass.encoder.borrow().memoryBarrierWithScope(objc2_metal::MTLBarrierScope::Buffers);
    }

    fn zz_barrier_on(pass: &Pass<'_>, bufs: &[&Buf]) {
        let list: Vec<NonNull<ProtocolObject<dyn objc2_metal::MTLResource>>> = bufs
            .iter()
            .map(|b| NonNull::from(ProtocolObject::<dyn objc2_metal::MTLResource>::from_ref(&*b.raw)))
            .collect();
        unsafe { pass.encoder.borrow().memoryBarrierWithResources_count(NonNull::new(list.as_ptr() as *mut _).unwrap(), list.len()) };
    }

    fn zz_fill(gpu: &Gpu, bytes: usize, seed: u64) -> Buf {
        let b = gpu.alloc(bytes.next_multiple_of(16384)).unwrap();
        let mut s = seed | 1;
        for x in unsafe { b.view_mut::<u8>(bytes) }.iter_mut() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; *x = (s >> 40) as u8 & 0x3f; }
        b
    }

    #[test]
    fn zz_overlap() {
        use super::super::{gemv_shape, gemv_shared_bytes, GemvParams, MoeParams};
        let gpu = Gpu::new().unwrap();
        {
            let a = gpu.alloc(64 << 20).unwrap(); let b = gpu.alloc(64 << 20).unwrap();
            for _ in 0..40 { let pass = gpu.pass().unwrap(); for _ in 0..50 { pass.run(Kernel::Swiglu, &((16u32 << 20) as u32), &[(&a, 0), (&b, 0)], Grid::Threads(16 << 20, 1, 1)); } pass.finish().unwrap(); }
        }
        const H: usize = 2048; const E: usize = 256; const K: usize = 8; const F: usize = 512; const LAYERS: usize = 40;
        let q8 = |c: usize| c / 32 * 34; let k4 = |c: usize| c / 256 * 144; let k6 = |c: usize| c / 256 * 210;
        // Weights: a router per layer (so the picks differ), one set of experts and shared expert.
        let routers: Vec<Buf> = (0..LAYERS).map(|l| {
            let b = gpu.alloc(E * H * 4).unwrap();
            let mut s = 77u64 + l as u64 * 1000;
            for v in unsafe { b.view_mut::<f32>(E * H) }.iter_mut() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; *v = ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.1; }
            b
        }).collect();
        let eg = zz_fill(&gpu, E * F * k4(H), 1); let eu = zz_fill(&gpu, E * F * k4(H), 2); let ed = zz_fill(&gpu, E * H * k6(F), 3);
        let sg = zz_fill(&gpu, F * q8(H), 4); let su = zz_fill(&gpu, F * q8(H), 5); let sd = zz_fill(&gpu, H * q8(F), 6);
        let vectors = gpu.alloc(H * 4).unwrap();
        for (i, v) in unsafe { vectors.view_mut::<f32>(H) }.iter_mut().enumerate() { *v = ((i * 31) % 100) as f32 / 1000.0 - 0.05; }
        let n = gpu.alloc(H * 4).unwrap();
        for (i, v) in unsafe { n.view_mut::<f32>(H) }.iter_mut().enumerate() { *v = ((i * 7919) % 1000) as f32 / 1000.0 - 0.5; }
        let probs = gpu.alloc(E * 4).unwrap(); let picks = gpu.alloc(64).unwrap(); let pw = gpu.alloc(64).unwrap();
        let x_gate = gpu.alloc(K * F * 4).unwrap(); let x_up = gpu.alloc(K * F * 4).unwrap(); let x_out = gpu.alloc(K * H * 4).unwrap();
        let s_gate = gpu.alloc(F * 4).unwrap(); let s_up = gpu.alloc(F * 4).unwrap(); let s_out = gpu.alloc(H * 4).unwrap();
        let s_gates = gpu.alloc(64).unwrap(); let proj = gpu.alloc(H * 4).unwrap();
        let moe = MoeParams { experts: E as u32, k: K as u32, tokens: 1, hidden: H as u32, normalize: 1, scale: 1.0, has_shared: 1, shared_gate_offset: 0 };
        let gemv = |pass: &Pass<'_>, kernel: Kernel, w: &Buf, rows: usize, cols: usize, row_bytes: usize, x: &Buf, y: &Buf, tokens: usize, x_div: usize, stride: usize, indirect: bool| {
            let (gr, th) = gemv_shape(cols, gpu.width(kernel), gpu.max_group(kernel).min(1024));
            let p = GemvParams { weight_offset: 0, rows: rows as u32, cols: cols as u32, row_bytes: row_bytes as u32, tokens: tokens as u32, has_bias: 0, bias_offset: 0, group_rows: gr as u32, threads: th as u32, expert_stride: stride as u64, x_div: x_div as u32, indirect: indirect as u32 };
            pass.run(kernel, &p, &[(w, 0), (x, 0), (y, 0), (&vectors, 0), (&picks, 0)], Grid::Shared(th, gemv_shared_bytes(gr, cols), rows.div_ceil(gr), tokens, 1));
        };
        let router = |pass: &Pass<'_>, l: usize| gemv(pass, Kernel::GemvF32, &routers[l], E, H, H * 4, &n, &probs, 1, 1, 0, false);
        let route = |pass: &Pass<'_>| pass.run(Kernel::MoeRoute, &moe, &[(&probs, 0), (&picks, 0), (&pw, 0)], Grid::Groups(1, 1, 1));
        let ex_gate = |pass: &Pass<'_>| gemv(pass, Kernel::GemvQ4K, &eg, F, H, k4(H), &n, &x_gate, K, K, F * k4(H), true);
        let ex_up = |pass: &Pass<'_>| gemv(pass, Kernel::GemvQ4K, &eu, F, H, k4(H), &n, &x_up, K, K, F * k4(H), true);
        let ex_swiglu = |pass: &Pass<'_>| pass.run(Kernel::Swiglu, &((K * F) as u32), &[(&x_gate, 0), (&x_up, 0)], Grid::Threads(K * F, 1, 1));
        let ex_down = |pass: &Pass<'_>| gemv(pass, Kernel::GemvQ6K, &ed, H, F, k6(F), &x_gate, &x_out, K, 1, H * k6(F), true);
        let sh_gate = |pass: &Pass<'_>| gemv(pass, Kernel::GemvQ8_0, &sg, F, H, q8(H), &n, &s_gate, 1, 1, 0, false);
        let sh_up = |pass: &Pass<'_>| gemv(pass, Kernel::GemvQ8_0, &su, F, H, q8(H), &n, &s_up, 1, 1, 0, false);
        let sh_swiglu = |pass: &Pass<'_>| pass.run(Kernel::Swiglu, &(F as u32), &[(&s_gate, 0), (&s_up, 0)], Grid::Threads(F, 1, 1));
        let sh_down = |pass: &Pass<'_>| gemv(pass, Kernel::GemvQ8_0, &sd, H, F, q8(F), &s_gate, &s_out, 1, 1, 0, false);
        let sh_gatev = |pass: &Pass<'_>| pass.run(Kernel::MoeSharedGate, &moe, &[(&n, 0), (&vectors, 0), (&s_gates, 0)], Grid::Groups(1, 1, 1));
        let combine = |pass: &Pass<'_>| pass.run(Kernel::MoeCombine, &moe, &[(&x_out, 0), (&pw, 0), (&s_out, 0), (&s_gates, 0), (&proj, 0)], Grid::Threads(H, 1, 1));
        fn timed<'g>(label: &str, proj: &Buf, f: &dyn Fn() -> Pass<'g>) -> f64 {
            const LAYERS: usize = 40;
            const H: usize = 2048;
            let mut best = f64::MAX;
            for _ in 0..3 { f().finish().unwrap(); }
            let mut out = Vec::new();
            for _ in 0..7 { let p = f(); best = best.min(p.finish().unwrap()); out = unsafe { proj.view::<u32>(H) }.to_vec(); }
            let sum: u64 = out.iter().map(|&v| v as u64).sum();
            eprintln!("OVL {label:44} {:8.3} ms for {LAYERS} layers = {:6.1} us a layer  (proj checksum {sum})", best * 1e3, best * 1e6 / LAYERS as f64);
            best
        }
        // V0: today, a serial encoder in today's order.
        timed("V0 serial, today's order", &proj, &|| {
            let pass = gpu.pass().unwrap();
            for l in 0..LAYERS { router(&pass, l); route(&pass); ex_gate(&pass); ex_up(&pass); ex_swiglu(&pass); ex_down(&pass); sh_gate(&pass); sh_up(&pass); sh_swiglu(&pass); sh_down(&pass); sh_gatev(&pass); combine(&pass); }
            pass
        });
        // V1: concurrent encoder, a full barrier after every call: serial semantics, the barrier's cost.
        timed("V1 concurrent, barrier after every call", &proj, &|| {
            let pass = zz_conc_pass(&gpu);
            for l in 0..LAYERS {
                router(&pass, l); zz_barrier(&pass); route(&pass); zz_barrier(&pass); ex_gate(&pass); zz_barrier(&pass); ex_up(&pass); zz_barrier(&pass); ex_swiglu(&pass); zz_barrier(&pass); ex_down(&pass); zz_barrier(&pass);
                sh_gate(&pass); zz_barrier(&pass); sh_up(&pass); zz_barrier(&pass); sh_swiglu(&pass); zz_barrier(&pass); sh_down(&pass); zz_barrier(&pass); sh_gatev(&pass); zz_barrier(&pass); combine(&pass); zz_barrier(&pass);
            }
            pass
        });
        // V2: concurrent, levels: everything whose inputs are ready runs together; full barriers between levels.
        timed("V2 concurrent, levels (gate in level 0)", &proj, &|| {
            let pass = zz_conc_pass(&gpu);
            for l in 0..LAYERS {
                router(&pass, l); sh_gate(&pass); sh_up(&pass); sh_gatev(&pass); zz_barrier(&pass);
                route(&pass); sh_swiglu(&pass); zz_barrier(&pass);
                ex_gate(&pass); ex_up(&pass); sh_down(&pass); zz_barrier(&pass);
                ex_swiglu(&pass); zz_barrier(&pass);
                ex_down(&pass); zz_barrier(&pass);
                combine(&pass); zz_barrier(&pass);
            }
            pass
        });
        timed("V3 concurrent, levels (gate beside route)", &proj, &|| {
            let pass = zz_conc_pass(&gpu);
            for l in 0..LAYERS {
                router(&pass, l); sh_gate(&pass); sh_up(&pass); zz_barrier(&pass);
                route(&pass); sh_gatev(&pass); sh_swiglu(&pass); zz_barrier(&pass);
                ex_gate(&pass); ex_up(&pass); sh_down(&pass); zz_barrier(&pass);
                ex_swiglu(&pass); zz_barrier(&pass);
                ex_down(&pass); zz_barrier(&pass);
                combine(&pass); zz_barrier(&pass);
            }
            pass
        });
        // V4: concurrent, levels only for the routed chain's pairs (gate/up), shared branch serial as today: what pairing alone gives.
        timed("V4 concurrent, only pairs (gate|up) together", &proj, &|| {
            let pass = zz_conc_pass(&gpu);
            for l in 0..LAYERS {
                router(&pass, l); zz_barrier(&pass); route(&pass); zz_barrier(&pass); ex_gate(&pass); ex_up(&pass); zz_barrier(&pass); ex_swiglu(&pass); zz_barrier(&pass); ex_down(&pass); zz_barrier(&pass);
                sh_gate(&pass); sh_up(&pass); zz_barrier(&pass); sh_swiglu(&pass); zz_barrier(&pass); sh_down(&pass); zz_barrier(&pass); sh_gatev(&pass); zz_barrier(&pass); combine(&pass); zz_barrier(&pass);
            }
            pass
        });
        // V5: serial encoder, the shared gate moved next to the route (stand-in for fusing it into the route's dispatch: measured as both in one concurrent level, rest serial).
        timed("V5 concurrent, only route|shared-gate together", &proj, &|| {
            let pass = zz_conc_pass(&gpu);
            for l in 0..LAYERS {
                router(&pass, l); zz_barrier(&pass); route(&pass); sh_gatev(&pass); zz_barrier(&pass); ex_gate(&pass); zz_barrier(&pass); ex_up(&pass); zz_barrier(&pass); ex_swiglu(&pass); zz_barrier(&pass); ex_down(&pass); zz_barrier(&pass);
                sh_gate(&pass); zz_barrier(&pass); sh_up(&pass); zz_barrier(&pass); sh_swiglu(&pass); zz_barrier(&pass); sh_down(&pass); zz_barrier(&pass); combine(&pass); zz_barrier(&pass);
            }
            pass
        });
        // Is a barrier on named buffers selective? A long call on other buffers, then a chain of 30 dependent tiny calls with barriers on the chain's buffers only.
        let head = zz_fill(&gpu, 248320 * k6(H), 9); let head_out = gpu.alloc(248320 * 4).unwrap();
        let chain_a = gpu.alloc(16384).unwrap(); let chain_b = gpu.alloc(16384).unwrap();
        let long = |pass: &Pass<'_>| gemv(pass, Kernel::GemvQ6K, &head, 248320, H, k6(H), &n, &head_out, 1, 1, 0, false);
        let tiny = |pass: &Pass<'_>| pass.run(Kernel::Swiglu, &1024u32, &[(&chain_a, 0), (&chain_b, 0)], Grid::Threads(1024, 1, 1));
        let long_alone = timed("S0 the long call alone (x4)", &proj, &|| { let p = zz_conc_pass(&gpu); for _ in 0..4 { long(&p); zz_barrier(&p); } p });
        let chain_alone = timed("S1 the chain alone (x4)", &proj, &|| { let p = zz_conc_pass(&gpu); for _ in 0..4 { for _ in 0..30 { tiny(&p); zz_barrier_on(&p, &[&chain_a, &chain_b]); } zz_barrier(&p); } p });
        let mixed_res = timed("S2 long, then chain with resource barriers (x4)", &proj, &|| { let p = zz_conc_pass(&gpu); for _ in 0..4 { long(&p); for _ in 0..30 { tiny(&p); zz_barrier_on(&p, &[&chain_a, &chain_b]); } zz_barrier(&p); } p });
        let mixed_full = timed("S3 long, then chain with full barriers (x4)", &proj, &|| { let p = zz_conc_pass(&gpu); for _ in 0..4 { long(&p); for _ in 0..30 { tiny(&p); zz_barrier(&p); } zz_barrier(&p); } p });
        eprintln!("SEL long {:.3} chain {:.3} | resource barriers {:.3} (max {:.3}, sum {:.3}) | full barriers {:.3}", long_alone * 1e3, chain_alone * 1e3, mixed_res * 1e3, long_alone.max(chain_alone) * 1e3, (long_alone + chain_alone) * 1e3, mixed_full * 1e3);
        // Encoder switch cost: 40 x (end serial, new concurrent, end, new serial) around 12 tiny calls.
        let switch = |pass: &Pass<'_>, concurrent: bool| {
            use objc2_metal::MTLDispatchType;
            pass.encoder.borrow().endEncoding();
            let e = if concurrent { pass.commands.borrow().computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent) } else { pass.commands.borrow().computeCommandEncoder() }.unwrap();
            *pass.encoder.borrow_mut() = e;
        };
        timed("X0 480 tiny calls, one serial encoder", &proj, &|| { let p = gpu.pass().unwrap(); for _ in 0..480 { tiny(&p); } p });
        timed("X1 the same, 80 encoder switches", &proj, &|| { let p = gpu.pass().unwrap(); for _ in 0..40 { for _ in 0..6 { tiny(&p); } switch(&p, true); for _ in 0..6 { tiny(&p); } switch(&p, false); } p });
    }
```

```text
OVL V0 serial, today's order                        6.403 ms for 40 layers =  160.1 us a layer  (proj checksum 4180508380762)
OVL V1 concurrent, barrier after every call         6.466 ms for 40 layers =  161.7 us a layer  (proj checksum 4180508380762)
OVL V2 concurrent, levels (gate in level 0)         5.290 ms for 40 layers =  132.3 us a layer  (proj checksum 4180508380762)
OVL V3 concurrent, levels (gate beside route)       4.829 ms for 40 layers =  120.7 us a layer  (proj checksum 4180508380762)
OVL V4 concurrent, only pairs (gate|up) together    6.148 ms for 40 layers =  153.7 us a layer  (proj checksum 4180508380762)
OVL V5 concurrent, only route|shared-gate together    5.676 ms for 40 layers =  141.9 us a layer  (proj checksum 4180508380762)
OVL S0 the long call alone (x4)                     5.782 ms for 40 layers =  144.5 us a layer  (proj checksum 4180508380762)
OVL S1 the chain alone (x4)                         0.172 ms for 40 layers =    4.3 us a layer  (proj checksum 4180508380762)
OVL S2 long, then chain with resource barriers (x4)    5.923 ms for 40 layers =  148.1 us a layer  (proj checksum 4180508380762)
OVL S3 long, then chain with full barriers (x4)     5.921 ms for 40 layers =  148.0 us a layer  (proj checksum 4180508380762)
SEL long 5.782 chain 0.172 | resource barriers 5.923 (max 5.782, sum 5.954) | full barriers 5.921
OVL X0 480 tiny calls, one serial encoder           0.563 ms for 40 layers =   14.1 us a layer  (proj checksum 4180508380762)
OVL X1 the same, 80 encoder switches                0.515 ms for 40 layers =   12.9 us a layer  (proj checksum 4180508380762)
```

### `zz_overlap` again, with the design's layout (V6)

V6 is the layout in `docs/STAGE8_MOE_OVERLAP_DESIGN.md`: a concurrent encoder for the first
three levels, then a serial one for the last three calls. Each round measures V0, V3 and V6
in turn. Add this block to `zz_overlap` before `// V4`:

```rust
        let switch2 = |pass: &Pass<'_>, concurrent: bool| {
            use objc2_metal::MTLDispatchType;
            pass.encoder.borrow().endEncoding();
            let e = if concurrent { pass.commands.borrow().computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent) } else { pass.commands.borrow().computeCommandEncoder() }.unwrap();
            *pass.encoder.borrow_mut() = e;
        };
        for round in 0..3 {
            timed(&format!("R{round} V0 serial, today's order"), &proj, &|| {
                let pass = gpu.pass().unwrap();
                for l in 0..LAYERS { router(&pass, l); route(&pass); ex_gate(&pass); ex_up(&pass); ex_swiglu(&pass); ex_down(&pass); sh_gate(&pass); sh_up(&pass); sh_swiglu(&pass); sh_down(&pass); sh_gatev(&pass); combine(&pass); }
                pass
            });
            timed(&format!("R{round} V3 one concurrent encoder"), &proj, &|| {
                let pass = zz_conc_pass(&gpu);
                for l in 0..LAYERS {
                    router(&pass, l); sh_gate(&pass); sh_up(&pass); zz_barrier(&pass);
                    route(&pass); sh_gatev(&pass); sh_swiglu(&pass); zz_barrier(&pass);
                    ex_gate(&pass); ex_up(&pass); sh_down(&pass); zz_barrier(&pass);
                    ex_swiglu(&pass); zz_barrier(&pass); ex_down(&pass); zz_barrier(&pass); combine(&pass); zz_barrier(&pass);
                }
                pass
            });
            timed(&format!("R{round} V6 design: section of 3 levels, serial tail"), &proj, &|| {
                let pass = gpu.pass().unwrap();
                for l in 0..LAYERS {
                    switch2(&pass, true);
                    router(&pass, l); sh_gate(&pass); sh_up(&pass); zz_barrier(&pass);
                    route(&pass); sh_gatev(&pass); sh_swiglu(&pass); zz_barrier(&pass);
                    ex_gate(&pass); ex_up(&pass); sh_down(&pass);
                    switch2(&pass, false);
                    ex_swiglu(&pass); ex_down(&pass); combine(&pass);
                }
                pass
            });
        }
```

```text
OVL R0 V0 serial, today's order                     6.975 ms for 40 layers =  174.4 us a layer  (proj checksum 4180508380762)
OVL R0 V3 one concurrent encoder                    5.184 ms for 40 layers =  129.6 us a layer  (proj checksum 4180508380762)
OVL R0 V6 design: section of 3 levels, serial tail    5.273 ms for 40 layers =  131.8 us a layer  (proj checksum 4180508380762)
OVL R1 V0 serial, today's order                     6.936 ms for 40 layers =  173.4 us a layer  (proj checksum 4180508380762)
OVL R1 V3 one concurrent encoder                    5.248 ms for 40 layers =  131.2 us a layer  (proj checksum 4180508380762)
OVL R1 V6 design: section of 3 levels, serial tail    5.138 ms for 40 layers =  128.5 us a layer  (proj checksum 4180508380762)
OVL R2 V0 serial, today's order                     6.916 ms for 40 layers =  172.9 us a layer  (proj checksum 4180508380762)
OVL R2 V3 one concurrent encoder                    5.325 ms for 40 layers =  133.1 us a layer  (proj checksum 4180508380762)
OVL R2 V6 design: section of 3 levels, serial tail    5.272 ms for 40 layers =  131.8 us a layer  (proj checksum 4180508380762)
```

## The MoE overlap on the real Qwen4 (2026-12-15, commit 0a005ee, owner: "Yes, run it")

Twelve runs of `tests/real_logits.rs` on Metal, under `scripts/swap-guard.sh`:
- **Input:** the 2,000-token prompt in chunks of 512, then 32 steps.
- **Order:** the overlap on, off, on, off, then four pairs off, on.
- **Switch:** `VORTEX_REAL_CONCURRENCY=0` turns the overlap off.
- **Machine:** Docker was stopped. Swap stayed at 3,791 MB throughout. macOS's own services
  kept the CPU busy (load average 8–28; contactsd at 142%).

**Bits:** every run gave the 33 steps of the stage 8 recording, identical.

Decode GPU time, ms a step (`decode_gpu_seconds` / 32), runs 1–6 in order:

| | 1 | 2 | 3 | 4 | 5 | 6 | median |
|---|---:|---:|---:|---:|---:|---:|---:|
| overlap on | 17.54 | 16.84 | 17.83 | 17.12 | 17.76 | 17.68 | 17.61 |
| overlap off | 18.58 | 17.81 | 18.56 | 18.58 | 19.06 | 18.75 | 18.58 |
| off − on | 1.05 | 0.97 | 0.73 | 1.46 | 1.30 | 1.07 | 1.06 |

- **Decode:** the overlap saves about **1.06 ms a step**, 5.7% of the GPU's time. Every pair
  saved, from 0.73 to 1.46 ms. That is at the low end of the design's 1.0–1.7 ms estimate.
- **Wall time:** 32 steps take 0.635 s against 0.645 s (medians), so the saving barely
  shows. A step's wall time is about 20 ms, against 17.6 ms on the GPU, and the host part
  (encoding and the harness's top-two) is unchanged.
- **Prefill:**
  - prompt GPU time 8.55 s on against 8.51 s off (medians of 6);
  - prompt wall time 8.80 s against 8.75 s;
  - so prefill is no slower, and no `t <= GEMV_TOKENS` gate is needed.
- **Run 1:** its prompt took 20.5 s of wall time, because the model's pages were cold. The
  medians above are of all six runs; leaving run 1 out changes none of them by more than
  0.1 s or 0.1 ms.

## Where the host's time in a decode step goes (2026-12-15, commit c44f2bf, owner: "Profile the host's 2 ms"; real run: "Yes, run it")

**Method:** temporary timers, removed afterwards. Nanosecond counters were added at these
points, then summed over the 32 decode steps and divided per step:
- in `MetalBackend::execute_batch_into`: from entry to `run_batch`, and from after
  `run_batch` (the argmax) to the end;
- in `run_batch`: the host uploads before the pass; then `gpu.pass()` together with `encode`;
- in `gpu.rs` `submit`: `endEncoding` with `commit`; then `waitUntilCompleted`;
- the pass's GPU time;
- in `tests/real_logits.rs`: `driver.decode`, `top_two` and the `println`.

**Runs:**
- the real Qwen4 twice, on Metal with the MoE overlap on: the 2,000-token prompt in chunks of
  512, then 32 steps;
- Docker stopped; swap flat at 3,783 MB;
- both runs gave the 33 recorded steps, identical.

µs a step:

| | run 1 (cold) | run 2 (warm) |
|---|---:|---:|
| wall time of a step | 20,899 | 19,264 |
| `execute_batch_into` | 20,127 | 18,480 |
| · checks before `run_batch` | 0.2 | 0.1 |
| · host uploads (embedding and n-gram rows, slots) | **1,705** | 12 |
| · `gpu.pass()` + `encode` (1,343 calls) | 515 | 527 |
| · `endEncoding` + `commit` | 4 | 3 |
| · `waitUntilCompleted` | 17,621 | 17,660 |
| · of which GPU time | 17,234 | 17,371 |
| · argmax over the 248,320 logits | 273 | 270 |
| harness: `top_two` (log-softmax over the logits, f64) | 739 | 753 |
| harness: `println` | 9 | 7 |

The warm step, 19.26 ms:
- GPU 17.37 ms (90%).
- The engine's host work, 1.08 ms (5.6%):
  - encoding 0.53 ms, about 0.39 µs a call;
  - the wait's latency past the GPU's end, 0.29 ms;
  - the argmax, 0.27 ms;
  - uploads and commit, 0.02 ms.
- The test harness, 0.76 ms (3.9%): `top_two` alone is 0.75 ms. A server pays none of that;
  it samples from the argmax the backend already returns.

**Run 1's uploads took 1.7 ms a step.** That is page faults on the mapped model: the
embedding and n-gram tables are read on the host, one row at a time, through the file's
mapping. In run 2 the same tokens found the pages resident.
- What this means for a server is UNVERIFIED. Its new text touches new embedding rows and new
  hashed n-gram rows at every step, so it may pay these faults often rather than once.
- The two tables have not been told apart. One run with a timer around each would settle it.

**Encoding** at 0.39 µs a call is below the 1.0–1.1 µs a tiny serial call costs on the GPU,
so it stays smaller than the GPU work it encodes.

**Levers, in order of size (none approved):**
1. **The cold table rows, 1.7 ms a step, if a server pays them.** First measure a server with
   new text, then consider prefetching the next step's rows, or keeping the two tables
   resident.
2. **Encoding, 0.53 ms.** For example, record the step's command buffer once and replay it
   (indirect command buffers), or set fewer arguments per call.
3. **The wait, 0.29 ms.** Signalling through a shared event or spinning on completion
   instead of `waitUntilCompleted`.
4. **The argmax, 0.27 ms.** On the GPU at the end of the pass, which would also save reading
   248k logits on the host; or the host loop in SIMD.

## Whether new text keeps paying for cold table rows (2026-12-15, commit 18c52b9, real run: owner "Yes, run it")

**Inputs:** `docs/stage8-host/`:
- **`prompt.txt` and `follow.txt`:** new text, written for this measurement. The prompt is
  202 tokens; the follow text is 268 tokens, 188 distinct, of which only 47 were in any
  earlier run's input.
- **The ids:** `prompt-ids.txt` and `follow-ids.txt`, made with llama.cpp b13132's
  `llama-tokenize`. Homebrew's build does not know the `qwen4` pre-tokenizer.

**Method:**
- Temporary timers in `run_batch`, removed afterwards. Each batch printed, in µs:
  - the slots and index arrays;
  - the token embedding rows;
  - the n-gram rows;
  - `gpu.pass()` + `encode`;
  - the wait from commit to done;
  - the GPU time.
- Two runs of `tests/real_logits.rs` on Metal: first on the new text, then the same text
  again, warm. Docker was stopped; swap stayed flat at 3,783 MB. The two runs' 269 steps were
  identical.

Decode steps, µs (269 steps each):

| | new text: median | mean | max | same text again: median | mean |
|---|---:|---:|---:|---:|---:|
| token embedding rows | 2.6 | 314 | 13,899 | 2.6 | 30 |
| **n-gram rows** | **2,529** | 2,471 | 9,880 | **18** | 59 |
| `pass` + `encode` | 694 | 679 | 1,996 | 596 | 739 |
| commit to done | 17,783 | 18,305 | 177,529 | 17,591 | 17,578 |
| GPU | 17,276 | 17,794 | 176,766 | 17,294 | 17,184 |

**Reading the rows took more than 100 µs in 267 of the 269 new-text steps**, and in only 3
of the warm rerun's steps.
- **Decode:** 268 steps took 6.04 s on new text against 5.32 s on the same text again, about
  2.7 ms (12%) a step.
- **Prefill of the 201-token body:** the n-gram rows took 467 ms on new text against 2.3 ms
  warm; the embedding rows 15 ms against 0.3 ms.

**Why** (sizes read with `docs/stage8-host/gguftensors.py`):
- `per_layer_token_embd.weight` is 160,003,584 rows of 128 values in IQ4_NL: 72 bytes a row,
  10.7 GiB.
- Each token takes 16 rows from it (16 heads of 128 make the hidden size 2,048). They are
  hashed from the token and the tokens before it, so new text lands on rows that are not
  resident.
- `run_batch` reads them one at a time through the file's mapping. Each is a page fault on
  the external SSD (PCI-Express), one after another: 16 × about 155 µs is about 2.5 ms.
- The token embedding, `token_embd.weight`, is 248,320 rows of 2,048 values in IQ4_NL:
  1,152 bytes a row, 273 MB. Common tokens are resident, so its median is 2.6 µs; a new token
  costs a fault now and then (the mean is 0.31 ms).

**Levers (none approved):**
1. **Read the 16 rows at once rather than one after another**, for example with reads queued
   together or with `madvise(MADV_WILLNEED)` on the 16 pages before the first is touched. The
   wait would become about one fault's latency rather than 16. That is an estimate of about
   0.2 ms a step instead of 2.5. Prefill would gain most, since one batch touches 16 × t rows.
2. **Start the reads earlier.** The rows depend only on tokens already chosen, so the hash
   and the reads can begin as soon as the argmax returns, before the batch is built.
3. **Keep the token embedding resident** (273 MB), which would remove its occasional faults.
   Keeping the n-gram table resident (10.7 GiB) is against the 16 GB memory goal.

## Reading cold table rows one after another or at once (2026-12-15, owner: "Yes, design it")

**Benchmark:** `docs/stage8-host/fault_bench.rs`, built with `rustc -O --edition 2021`.
- **What it reads:** the real n-gram table, read-only: part 2 of the model, from offset 192,
  160,003,584 rows of 72 bytes.
- **The rows:** each variant reads its own fresh random rows in every batch, so every read
  is as cold as the page cache allows. The first batch is dropped.
- **Machine:** Docker was running. The benchmark touches a few MB of the table and does not
  run the model.

µs a batch (median; per row in brackets):

| | 16 rows (run 1) | 16 rows (run 2) | 1,024 rows |
|---|---:|---:|---:|
| one after another | 2,096 (131) | 1,787 (112) | 114,638 (112) |
| `madvise(MADV_WILLNEED)` on every row first, then read | 390 (24) | 371 (23) | 11,182 (10.9) |
| `fcntl(F_RDADVISE)` on every row first, then read | 384 (24) | 357 (22) | 11,131 (10.9) |
| a new thread a row | 489 (31) | 434 (27) | 36,298 (35) |
| a pool of threads, one row each | 517 (32) | 465 (29) | 36,300 (35) |
| `pread` in a new thread a row | 412 (26) | 397 (25) | 36,058 (35) |

**What this shows:**
- One after another, a token's 16 rows take about 2 ms, as inside the engine (2.5 ms).
- Advice on all of them first, then reading, takes 0.37–0.39 ms: about 5 times faster. At
  1,024 rows it is about 10 times faster.
- Threads do no better than advice, and at prefill sizes they are worse.
- The two kinds of advice are equal. `madvise` is in `memmap2` (`Mmap::advise_range`) and
  works on Linux too.
