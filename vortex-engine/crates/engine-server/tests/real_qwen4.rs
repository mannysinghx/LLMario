//! Stage 5 part E (docs/MODEL_SUPPORT_PLAN.md): the real Qwen4 through the engine on the CPU,
//! the way `vortex serve` runs it (`launch`, the scheduler with its state slots, the tokenizer
//! from the model file's vocabulary, the built-in Qwen4 template), greedy, on fixed prompts.
//! It writes each prompt's token ids and the tokens chosen, one JSON object per line, for a
//! comparison with llama.cpp fed the same ids.
//!
//! Not run by default: it maps the whole model (36 GB), which needs the owner's word.
//!
//! ```text
//! VORTEX_QWEN4_MODEL=<first file of the set> VORTEX_REAL_OUT=<out.jsonl> \
//!     cargo test --release -p engine-server --test real_qwen4 -- --ignored --nocapture
//! ```

use engine_core::{EngineConfig, Tokenizer};
use engine_scheduler::{
    BackendChoice, GenerationRequest, LaunchOptions, Sampling, StreamEvent, launch,
};
use engine_server::template::{ChatMessage, ChatTemplate};
use std::io::Write;
use std::path::Path;
use std::time::{Duration, Instant};

/// Tokens chosen per prompt.
const STEPS: u32 = 32;

fn message(role: &str, content: &str) -> ChatMessage {
    ChatMessage {
        role: role.to_owned(),
        content: content.to_owned(),
    }
}

/// The prompts: two chats in the model's own format, and plain text to continue.
fn prompts() -> Vec<(&'static str, String)> {
    let qwen4 = ChatTemplate::Qwen4;
    vec![
        (
            "chat-capital",
            qwen4.render(&[message(
                "user",
                "What is the capital of France? Answer in one sentence.",
            )]),
        ),
        (
            "chat-haiku",
            qwen4.render(&[
                message("system", "You are a helpful assistant."),
                message("user", "Write a haiku about the sea."),
            ]),
        ),
        (
            "text-colours",
            "The three primary colours of light are".to_owned(),
        ),
    ]
}

#[test]
#[ignore = "maps the real Qwen4 (36 GB): needs VORTEX_QWEN4_MODEL and VORTEX_REAL_OUT"]
fn greedy_output_of_the_real_qwen4() {
    let model = std::env::var("VORTEX_QWEN4_MODEL").expect("set VORTEX_QWEN4_MODEL");
    let out_path = std::env::var("VORTEX_REAL_OUT").expect("set VORTEX_REAL_OUT");
    let model = Path::new(&model);
    let tokenizer = {
        let file = engine_weights::GgufFile::open(model).expect("open the model's header");
        Tokenizer::from_gguf(&file).expect("the model's vocabulary")
    };
    let cfg = EngineConfig {
        // The longest context Qwen4 runs before stage 6.
        max_context: 2048,
        max_running: 1,
        admission_lookahead: 0,
        max_queued: 4,
        ..EngineConfig::default()
    };
    let opts = LaunchOptions {
        backend: BackendChoice::Cpu,
        ..LaunchOptions::default()
    };
    let started = Instant::now();
    let launched = launch(model, &cfg, &opts).expect("launch on the CPU");
    println!(
        "launched in {:.1} s: {} state slots of {} MiB",
        started.elapsed().as_secs_f64(),
        launched.info.state_slots,
        launched.info.state_bytes >> 20
    );
    let mut out = std::fs::File::create(&out_path).expect("create the output file");
    for (name, text) in prompts() {
        let ids = tokenizer.encode(&text, true).expect("tokenize");
        let (request, mut stream) =
            GenerationRequest::new(ids.clone(), STEPS, Sampling::GREEDY).unwrap();
        let t0 = Instant::now();
        launched.engine.submit(request).expect("submit");
        let mut tokens = Vec::new();
        let mut first = None;
        let reason = loop {
            match stream.try_next() {
                Some(StreamEvent::Token(t)) => {
                    first.get_or_insert_with(|| t0.elapsed());
                    tokens.push(t);
                }
                Some(StreamEvent::Done { reason, .. }) => break reason,
                None => {
                    assert!(!stream.is_abandoned(), "the engine dropped the stream");
                    assert!(t0.elapsed() < Duration::from_secs(1800), "no end in 30 min");
                    std::thread::sleep(Duration::from_millis(2));
                }
            }
        };
        let total = t0.elapsed().as_secs_f64();
        let first = first.map_or(total, |d| d.as_secs_f64());
        let decoded = tokenizer.decode(&tokens, false).expect("decode");
        println!(
            "{name}: {} prompt tokens, {} chosen ({reason:?}), first after {first:.2} s, \
             {total:.2} s in all\n  {decoded:?}",
            ids.len(),
            tokens.len()
        );
        let line = serde_json::json!({
            "name": name,
            "prompt_ids": ids,
            "output_ids": tokens,
            "text": decoded,
            "reason": format!("{reason:?}"),
            "first_token_s": first,
            "total_s": total,
        });
        writeln!(out, "{line}").expect("write a line");
    }
    let report = launched.engine.shutdown().expect("shut down");
    assert!(report.is_clean(), "{report:?}");
}
