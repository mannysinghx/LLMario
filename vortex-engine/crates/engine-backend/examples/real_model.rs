//! Runs a real model file on a backend, for comparison with another engine by hand.
//!
//! ```text
//! cargo run --release -p engine-backend --example real_model -- \
//!     --model <file.gguf> --tokens 1,2,3 [--predict 16] [--top 5] [--simd scalar|neon]
//!     [--kv f16|f32] [--backend cpu|metal|vulkan] [--info]
//! ```
//!
//! The prompt is given as token ids (from `llama-tokenize --ids`, for example), so no tokenizer
//! is involved. For the prompt's last token and for each generated token it prints one line:
//! the step, the chosen token id, and the `--top` most likely tokens as `id:log-probability`.
//! `--info` prints the model's configuration and the format of every matrix, and stops.

use engine_backend::cpu::{CpuBackend, SimdLevel};
use engine_backend::{BackendOptions, ComputeBackend, KvDtype, KvLayout, ModelWeights};
use engine_proto::{ExecutionBatch, ExecutionResult};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

fn fail(message: &str) -> ! {
    eprintln!("real_model: {message}");
    std::process::exit(2);
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (mut model, mut tokens, mut predict, mut top) = (None, Vec::new(), 16usize, 5usize);
    let (mut simd, mut info, mut kv) = (SimdLevel::best(), false, KvDtype::F16);
    let mut which = String::from("cpu");
    let mut i = 0;
    while i < args.len() {
        let value = |i: usize| {
            args.get(i + 1)
                .unwrap_or_else(|| fail(&format!("{} needs a value", args[i])))
        };
        match args[i].as_str() {
            "--model" => model = Some(PathBuf::from(value(i))),
            "--tokens" => {
                tokens = value(i)
                    .split(',')
                    .map(|t| {
                        t.trim()
                            .parse::<u32>()
                            .unwrap_or_else(|_| fail("bad token id"))
                    })
                    .collect();
            }
            "--predict" => predict = value(i).parse().unwrap_or_else(|_| fail("bad --predict")),
            "--top" => top = value(i).parse().unwrap_or_else(|_| fail("bad --top")),
            "--simd" => {
                simd = match value(i).as_str() {
                    "scalar" => SimdLevel::Scalar,
                    "neon" => SimdLevel::Neon,
                    _ => fail("--simd takes scalar or neon"),
                }
            }
            "--kv" => {
                kv = match value(i).as_str() {
                    "f16" => KvDtype::F16,
                    "f32" => KvDtype::F32,
                    _ => fail("--kv takes f16 or f32"),
                }
            }
            "--backend" => which = value(i).clone(),
            "--info" => {
                info = true;
                i += 1;
                continue;
            }
            other => fail(&format!("unknown argument {other}")),
        }
        i += 2;
    }
    let model = model.unwrap_or_else(|| fail("--model is required"));
    let weights = Arc::new(ModelWeights::open(&model).unwrap_or_else(|e| fail(&e.to_string())));
    if info {
        println!("{:#?}", weights.config());
        println!("rotary pairing: {:?}", weights.rope_pairing());
        let mut formats: BTreeMap<String, usize> = BTreeMap::new();
        for m in weights.matrices() {
            *formats.entry(m.dtype.to_string()).or_default() += 1;
        }
        println!("matrix formats: {formats:?}");
        return;
    }
    if tokens.is_empty() {
        fail("--tokens is required");
    }

    let block = 16u32;
    let context = tokens.len() + predict;
    let opts = BackendOptions {
        block_tokens: block,
        kv_dtype: kv,
        max_batch_tokens: tokens.len().max(1),
        max_batch_rows: 1,
        max_context: context,
        state_slots: 0,
    };
    let block_bytes = KvLayout::for_model(weights.config(), block, kv)
        .unwrap_or_else(|e| fail(&e.to_string()))
        .block_bytes();
    let mut backend: Box<dyn ComputeBackend> = match which.as_str() {
        "cpu" => {
            let backend =
                CpuBackend::with_simd(weights, opts, simd).unwrap_or_else(|e| fail(&e.to_string()));
            eprintln!("backend: cpu ({})", backend.simd_level().name());
            Box::new(backend)
        }
        #[cfg(target_os = "macos")]
        "metal" => {
            let backend = engine_backend::metal::MetalBackend::new(weights, opts)
                .unwrap_or_else(|e| fail(&e.to_string()));
            eprintln!("backend: metal ({})", backend.device_name());
            Box::new(backend)
        }
        "vulkan" => {
            let backend = engine_backend::vulkan::VulkanBackend::new(weights, opts)
                .unwrap_or_else(|e| fail(&e.to_string()));
            eprintln!(
                "backend: vulkan ({}, transfer queue {:?})",
                backend.device_name(),
                backend.transfer_queue()
            );
            Box::new(backend)
        }
        other => fail(&format!("no backend `{other}` in this build")),
    };
    let blocks = context.div_ceil(block as usize);
    backend
        .alloc_kv_pool(blocks, block_bytes)
        .unwrap_or_else(|e| fail(&e.to_string()));

    // One sequence in slots 0, 1, 2, ...: block i is slot i.
    let table: Vec<u32> = (0..blocks as u32).collect();
    let mut batch = ExecutionBatch::with_capacity(tokens.len().max(1), 1, blocks);
    let mut result = ExecutionResult::with_capacity(1);
    let mut run = |first: usize, toks: &[u32], decode: bool, result: &mut ExecutionResult| {
        let slots: Vec<u32> = (first as u32..(first + toks.len()) as u32).collect();
        let used = (first + toks.len()).div_ceil(block as usize);
        batch.clear();
        batch
            .push_row(first as u32, toks, &slots, &table[..used], decode)
            .unwrap_or_else(|e| fail(&e.to_string()));
        backend
            .execute_batch_into(&batch, result)
            .unwrap_or_else(|e| fail(&e.to_string()));
        if !decode {
            return None;
        }
        let logits = backend.logits(0).expect("a decode row has logits");
        // Log-softmax, in f64.
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum: f64 = logits.iter().map(|&l| f64::from(l - max).exp()).sum();
        let mut order: Vec<usize> = (0..logits.len()).collect();
        order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
        let line: Vec<String> = order
            .iter()
            .take(top)
            .map(|&id| format!("{id}:{:.4}", f64::from(logits[id] - max) - sum.ln()))
            .collect();
        Some((result.sampled_tokens[0].1, line.join(" ")))
    };

    let n = tokens.len();
    if n > 1 {
        run(0, &tokens[..n - 1], false, &mut result);
    }
    let mut next = tokens[n - 1];
    for step in 0..=predict {
        let (chosen, line) =
            run(n - 1 + step, &[next], true, &mut result).expect("a decode row answers");
        println!("{step} {chosen} {line}");
        next = chosen;
    }
}
