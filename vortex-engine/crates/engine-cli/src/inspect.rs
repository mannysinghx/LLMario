//! `vortex inspect`: what a model file holds, read from its header only. It shows the files of
//! a split set, the architecture and its configuration, the tensor formats, and whether the
//! engine can run the model, with the reason if it cannot. No tensor data is read, so it is
//! cheap on any model, however large.

use crate::args::{Opt, Parsed, flag, opt};
use engine_backend::ModelWeights;
use engine_backend::dequant::{
    weight_dtype_decoded, weight_dtype_on_metal, weight_dtype_supported,
};
use engine_core::{ModelConfig, Qwen4Config, Qwen4Mixer};
use engine_weights::{GgufFile, MetaValue};
use std::collections::BTreeMap;
use std::fmt::Write;
use std::path::Path;
use std::process::ExitCode;

pub const INSPECT_OPTS: &[Opt] = &[
    opt(
        "model",
        "FILE",
        "a .gguf file (for a split set, its first part)",
    ),
    flag(
        "tensors",
        "list every tensor: name, shape, format, file and offset",
    ),
];

fn gb(bytes: u64) -> String {
    format!("{:.1} GB", bytes as f64 / 1e9)
}

fn mib(bytes: u64) -> String {
    format!("{:.1} MiB", bytes as f64 / f64::from(1 << 20))
}

/// The configuration of a family the engine runs.
fn describe_dense(out: &mut String, c: &ModelConfig) {
    let _ = writeln!(
        out,
        "  {} layers of width {}, feed-forward {}, vocabulary {}",
        c.num_layers, c.hidden_size, c.intermediate_size, c.vocab_size
    );
    let _ = writeln!(
        out,
        "  attention: {} heads, {} key/value heads of {}, rope base {}",
        c.num_attention_heads,
        c.num_kv_heads,
        c.head_dim(),
        c.rope_theta
    );
    let _ = writeln!(
        out,
        "  trained context: {} tokens",
        c.max_position_embeddings
    );
}

fn describe_qwen4(out: &mut String, c: &Qwen4Config) {
    let (delta, attention) = c.trunk_mixers();
    let attention_layers: Vec<String> = c.layers[..c.num_layers as usize]
        .iter()
        .enumerate()
        .filter(|(_, l)| matches!(l, Qwen4Mixer::Attention { .. }))
        .map(|(i, _)| i.to_string())
        .collect();
    let _ = writeln!(
        out,
        "  {} trunk layers of width {} (+{} next-token-prediction), vocabulary {}",
        c.num_layers, c.hidden_size, c.num_mtp_layers, c.vocab_size
    );
    let _ = writeln!(
        out,
        "  token mixers: {delta} gated delta net, {attention} full attention (layers {})",
        attention_layers.join(", ")
    );
    let a = &c.attention;
    let _ = writeln!(
        out,
        "  attention: {} heads, {} key/value heads of {}, IMRoPE on {} dimensions {:?}, base {}",
        a.num_heads, a.num_kv_heads, a.head_dim, a.rope_dims, a.rope_sections, a.rope_theta
    );
    let i = &c.indexer;
    let _ = writeln!(
        out,
        "  sparse attention: indexer of {} heads of {}, keys pooled by {}, top {} cells",
        i.num_heads, i.head_dim, i.pool, i.top_k
    );
    let d = &c.delta_net;
    let _ = writeln!(
        out,
        "  delta net: {} key and {} value heads of {}, convolution {} over {} channels",
        d.num_k_heads,
        d.num_v_heads,
        d.head_dim,
        d.conv_kernel,
        d.conv_channels()
    );
    let m = &c.moe;
    let widths: std::collections::BTreeSet<u32> = m.expert_ffn.iter().copied().collect();
    let widths: Vec<String> = widths.iter().map(u32::to_string).collect();
    let _ = writeln!(
        out,
        "  experts: {} of width {}, {} per token, one shared expert of width {}",
        m.num_experts,
        widths.join("/"),
        m.experts_per_token,
        m.shared_ffn
    );
    let _ = writeln!(
        out,
        "  hyper-connections: {} streams, gates of rank {}",
        c.hc_streams, c.hc_low_rank
    );
    if let Some(p) = &c.ple {
        let _ = writeln!(
            out,
            "  n-gram embeddings (PLE) in layer {}: {} heads of {}, n-grams up to {}, \
             convolution {}",
            p.layer,
            p.num_heads(),
            p.head_dim,
            p.ngram_size,
            p.conv_kernel
        );
    }
    let _ = writeln!(
        out,
        "  trained context: {} tokens",
        c.max_position_embeddings
    );
    let index = c.index_bytes_per_token(2);
    let _ = writeln!(
        out,
        "  per sequence: {} of recurrent state; {} of half-float KV cache per token{}",
        mib(c.recurrent_state_bytes()),
        format_args!("{} KiB", c.kv_bytes_per_token(2) / 1024),
        if index > 0 {
            format!(", and {:.1} KiB of indexer keys", index as f64 / 1024.0)
        } else {
            String::new()
        }
    );
}

/// The report for an opened file, everything but the verdict.
fn report(file: &GgufFile, tensors: bool) -> String {
    let mut out = String::new();
    let parts = file.part_count();
    if parts == 1 {
        let _ = writeln!(
            out,
            "file: {} ({})",
            file.path().display(),
            gb(file.total_len())
        );
    } else {
        let _ = writeln!(
            out,
            "file: a split set of {parts} parts, {} in all",
            gb(file.total_len())
        );
        for part in 0..parts {
            let held = file
                .entries()
                .iter()
                .filter(|e| e.part as usize == part)
                .count();
            let path = file.part_path(part).unwrap_or(Path::new("?"));
            let len = file.part_bytes(part).map_or(0, |b| b.len() as u64);
            let noun = if held == 1 { "tensor" } else { "tensors" };
            let _ = writeln!(
                out,
                "  part {}: {} ({}, {held} {noun})",
                part + 1,
                path.display(),
                gb(len)
            );
        }
    }
    let arch = file
        .get("general.architecture")
        .and_then(MetaValue::as_str)
        .unwrap_or("(none)");
    let name = file
        .get("general.name")
        .and_then(MetaValue::as_str)
        .map(|n| format!(" ({n})"))
        .unwrap_or_default();
    let _ = writeln!(
        out,
        "GGUF version {}, {} metadata entries, {} tensors",
        file.version(),
        file.metadata().len(),
        file.entries().len()
    );
    let _ = writeln!(out, "architecture: {arch}{name}");

    let mut formats: BTreeMap<String, (usize, u64, engine_weights::Dtype)> = BTreeMap::new();
    for e in file.entries() {
        let slot = formats
            .entry(e.dtype.to_string())
            .or_insert((0, 0, e.dtype));
        slot.0 += 1;
        slot.1 += e.len;
    }
    let _ = writeln!(out, "tensor formats:");
    for (dtype, (count, bytes, format)) in &formats {
        // A matrix in a format outside the backends' kernels stops the model from running
        // there.
        let note = if weight_dtype_supported(*format) {
            ""
        } else if weight_dtype_on_metal(*format) {
            "  (matrices on the CPU and Metal backends only)"
        } else if weight_dtype_decoded(*format) {
            "  (matrices on the CPU backend only)"
        } else {
            "  (no backend runs it as a matrix)"
        };
        let _ = writeln!(out, "  {dtype:<8} {count:>5} tensors, {}{note}", gb(*bytes));
    }

    let _ = writeln!(out, "configuration:");
    if arch == engine_core::qwen4::QWEN4_ARCH {
        match Qwen4Config::from_gguf(file) {
            Ok(c) => describe_qwen4(&mut out, &c),
            Err(e) => {
                let _ = writeln!(out, "  cannot be read: {e}");
            }
        }
    } else {
        match ModelConfig::from_gguf(file) {
            Ok(c) => describe_dense(&mut out, &c),
            Err(e) => {
                let _ = writeln!(out, "  cannot be read: {e}");
            }
        }
    }

    if tensors {
        let _ = writeln!(out, "tensors:");
        for e in file.entries() {
            let _ = writeln!(
                out,
                "  {:<48} {:<24} {:<7} part {} at byte {}",
                e.name,
                format!("{:?}", e.shape),
                e.dtype.to_string(),
                e.part + 1,
                e.offset
            );
        }
    }
    out
}

pub fn run(parsed: &Parsed) -> Result<ExitCode, String> {
    let path = Path::new(parsed.required("model")?);
    if path.extension().and_then(|e| e.to_str()) != Some("gguf") {
        return Err(format!(
            "{}: `vortex inspect` reads .gguf files",
            path.display()
        ));
    }
    let file = GgufFile::open(path).map_err(|e| e.to_string())?;
    print!("{}", report(&file, parsed.has("tensors")));
    // The verdict comes from the loader the backends use, so it is the real answer, not a guess.
    match ModelWeights::from_gguf(file) {
        Ok(_) => println!("runs: yes"),
        Err(e) => println!("runs: no: {e}"),
    }
    Ok(ExitCode::SUCCESS)
}
