//! Run via scripts/bench-matmul.sh. The GGML side exports tensor offsets and
//! reference results. Timings cover one synchronized projection, including
//! the expert index build, with inputs already resident.
use super::*;
use std::io::{Read, Seek, SeekFrom};

#[test]
#[ignore = "requires the Qwen4 GGUF and matching llama.cpp reference outputs"]
fn isolated_metal_matmul() {
    let dir = std::path::PathBuf::from(std::env::var_os("VORTEX_MATMUL_DIR").unwrap());
    let mut model = std::fs::File::open(std::env::var_os("VORTEX_QWEN4_MODEL").unwrap()).unwrap();
    let gpu = Gpu::new().unwrap();
    let tokens = 511usize;
    let manifest = std::fs::read_to_string(dir.join("ggml.txt")).unwrap();
    assert_eq!(manifest.lines().count(), 9);
    for line in manifest.lines() {
        let f: Vec<_> = line.split_whitespace().collect();
        let name = f[0];
        assert!(name.starts_with("blk.") && !name.contains('/'));
        let cols: usize = f[2].parse().unwrap();
        let rows: usize = f[3].parse().unwrap();
        let experts: usize = f[4].parse().unwrap();
        let (kernel, block) = match f[1] {
            "q8_0" => (Kernel::WideQ8, 34),
            "q4_K" => (Kernel::AdaptiveQ4K, 144),
            "q5_K" => (Kernel::AdaptiveQ5K, 176),
            "q6_K" => (Kernel::AdaptiveQ6K, 210),
            _ => panic!("unexpected format"),
        };
        let dense = kernel == Kernel::WideQ8;
        assert_eq!(experts, if dense { 1 } else { 256 });
        assert!((256..=8192).contains(&cols) && cols % 256 == 0 && (1..=12288).contains(&rows));
        let k = if dense { 1 } else { 8 };
        let n = tokens * k;
        let div = if cols == 512 { 1 } else { k };
        let row_bytes = cols / if dense { 32 } else { 256 } * block;
        let stride = rows * row_bytes;
        let bytes = stride * experts;
        let weights = gpu.alloc(bytes).unwrap();
        model.seek(SeekFrom::Start(f[5].parse().unwrap())).unwrap();
        // SAFETY: the new buffer has the requested size and no GPU users yet.
        model
            .read_exact(unsafe { weights.view_mut::<u8>(bytes) })
            .unwrap();
        let input = prefill_data(&gpu, n / div * cols, 17);
        let picks = gpu.alloc(n * 4).unwrap();
        // SAFETY: fresh allocation of n words.
        for (j, v) in unsafe { picks.view_mut::<u32>(n) }.iter_mut().enumerate() {
            *v = ((j / 8 * 73 + j % 8 * 37 + j / 64 * 11) % 256) as u32;
        }
        let tiles = n.div_ceil(16) + experts;
        let map = gpu.alloc((1 + n + 3 * tiles) * 4).unwrap();
        let output = gpu.alloc(rows * n * 4).unwrap();
        let route = GroupParams {
            experts: experts as u32,
            k: k as u32,
            tokens: tokens as u32,
            tile_width: 32,
        };
        let p = GemvParams {
            weight_offset: 0,
            rows: rows as u32,
            cols: cols as u32,
            row_bytes: row_bytes as u32,
            tokens: n as u32,
            has_bias: 0,
            bias_offset: 0,
            group_rows: 64,
            threads: 128,
            expert_stride: stride as u64,
            x_div: div as u32,
            indirect: u32::from(!dense),
        };
        let mut variants = vec![kernel];
        if dense && narrow_projection(rows, cols, tokens) {
            variants.push(Kernel::NarrowQ8);
        }
        if dense && large_projection(rows, cols, tokens) {
            variants.push(Kernel::LargeQ8);
        }
        let compare = variants.len() > 1;
        let mut baseline = None;
        for kernel in variants {
            let grid = if dense {
                projection_grid(kernel, rows, tokens)
            } else {
                Grid::Sized(128, rows.div_ceil(64), tiles, 1)
            };
            let mut times = Vec::new();
            for rep in 0..18 {
                let start = std::time::Instant::now();
                let pass = gpu.pass().unwrap();
                if !dense {
                    pass.run(
                        Kernel::MoeGroup,
                        &route,
                        &[(&picks, 0), (&map, 0)],
                        Grid::Sized(256, 1, 1, 1),
                    );
                }
                pass.run(
                    kernel,
                    &p,
                    &[(&weights, 0), (&input, 0), (&output, 0), (&map, 0)],
                    grid,
                );
                pass.finish().unwrap();
                if rep >= 3 {
                    times.push(start.elapsed().as_secs_f64() * 1e6);
                }
            }
            let reference = std::fs::read(dir.join(name)).unwrap();
            assert_eq!(reference.len(), rows * n * 4);
            let (mut err, mut norm) = (0.0, 0.0);
            // SAFETY: the pass finished and the allocation holds rows*n floats.
            for (a, b) in unsafe { output.view::<f32>(rows * n) }
                .iter()
                .zip(reference.chunks_exact(4))
            {
                let want = f32::from_le_bytes(b.try_into().unwrap()) as f64;
                err += (*a as f64 - want).powi(2);
                norm += want * want;
            }
            let relative = (err / norm).sqrt();
            if compare {
                // SAFETY: completed pass with rows*n initialized words.
                let bits = unsafe { output.view::<u32>(rows * n) };
                if let Some(ref original) = baseline {
                    assert!(bits == original, "Q8 tile mismatch");
                } else {
                    baseline = Some(bits.to_vec());
                }
            }
            println!("projection {kernel:?} {name} {relative:.7} {times:?}");
            assert!(relative < 0.01, "{name} relative L2 error {relative}");
        }
    }
}

#[test]
#[ignore = "requires Qwen4 expert tensor offsets from the Metal benchmark"]
fn isolated_fused_gates() {
    let mut file = std::fs::File::open(std::env::var_os("VORTEX_QWEN4_MODEL").unwrap()).unwrap();
    let gpu = Gpu::new().unwrap();
    let tokens = 511usize;
    let n = tokens * 8;
    let x = prefill_data(&gpu, tokens * 2048, 17);
    let picks = gpu.alloc(n * 4).unwrap();
    let tiles = n.div_ceil(32) + 256;
    let map = gpu.alloc((1 + n + 3 * tiles) * 4).unwrap();
    let y = gpu.alloc(n * 512 * 4).unwrap();
    let offsets =
        std::fs::read_to_string(std::env::var_os("VORTEX_GATE_OFFSETS").unwrap()).unwrap();
    let offsets: Vec<u64> = offsets
        .split_whitespace()
        .map(|v| v.parse().unwrap())
        .collect();
    assert_eq!(offsets.len(), 4);
    for (dtype, block, go, uo) in [
        (Dtype::Q4_K, 144usize, offsets[0], offsets[1]),
        (Dtype::Q5_K, 176, offsets[2], offsets[3]),
    ] {
        let stride = 512 * 8 * block;
        let mut read = |offset| {
            let len = stride * 256;
            let buf = gpu.alloc(len).unwrap();
            file.seek(SeekFrom::Start(offset)).unwrap();
            // SAFETY: newly allocated buffer with no GPU users.
            file.read_exact(unsafe { buf.view_mut::<u8>(len) }).unwrap();
            buf
        };
        let gate = read(go);
        let up = read(uo);
        let args = FusedParams {
            gate_offset: 0,
            up_offset: 0,
            gate_stride: stride as u64,
            up_stride: stride as u64,
            rows: 512,
            cols: 2048,
            row_bytes: (block * 8) as u32,
            tokens: n as u32,
            x_div: 8,
            _pad: 0,
        };
        for skew in [false, true] {
            // SAFETY: each preceding GPU pass completed before the next write.
            for (j, v) in unsafe { picks.view_mut::<u32>(n) }.iter_mut().enumerate() {
                let range = if skew && j / 8 % 2 == 0 { 32 } else { 256 };
                *v = ((j / 8 * 73 + j % 8 * 37 + j / 64 * 11) % range) as u32;
            }
            let pass = gpu.pass().unwrap();
            pass.run(
                Kernel::MoeGroup,
                &GroupParams {
                    experts: 256,
                    k: 8,
                    tokens: tokens as u32,
                    tile_width: 32,
                },
                &[(&picks, 0), (&map, 0)],
                Grid::Sized(256, 1, 1, 1),
            );
            pass.finish().unwrap();
            // Alternate which kernel runs first. The route map is shared.
            let mut times = [Vec::new(), Vec::new()];
            let mut expected = None;
            for rep in 0..24 {
                for idx in [rep % 2, 1 - rep % 2] {
                    let which = if idx == 0 {
                        fused_kernel(dtype).unwrap()
                    } else {
                        paired_gate_kernel(dtype).unwrap()
                    };
                    if rep == 0 {
                        // SAFETY: prior pass completed. Sentinel detects missing stores.
                        unsafe { y.view_mut::<u32>(n * 512) }.fill(idx as u32);
                    }
                    let pass = gpu.pass().unwrap();
                    pass.run(
                        which,
                        &args,
                        &[(&gate, 0), (&x, 0), (&y, 0), (&map, 0), (&up, 0)],
                        Grid::Sized(128, 16, tiles, 1),
                    );
                    let us = pass.finish().unwrap() * 1e6;
                    if rep >= 4 {
                        times[idx].push(us);
                    }
                    if rep == 0 {
                        // SAFETY: the GPU finished all writes to the output.
                        let words = unsafe { y.view::<u32>(n * 512) };
                        if let Some(ref bits) = expected {
                            assert!(words == bits);
                        } else {
                            expected = Some(words.to_vec());
                        }
                    }
                }
            }
            println!("gate {dtype:?} {skew} {times:?}");
        }
    }
}
