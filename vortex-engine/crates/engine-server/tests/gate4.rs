//! Gate 4 (`CLAUDE.md` §7): "End-to-end integration test serves 8 concurrent streaming requests
//! sharing a 4k-token system prompt, verifying prefix-cache hits and clean shutdown."
//!
//! A real loopback socket, eight client threads, a tiny model whose tokenizer makes one token
//! of every byte. What is checked:
//!
//! - every stream ends with `[DONE]`, and its text is what the model gives for that request
//!   alone: a fresh backend, the whole prompt, then one token per batch, no cache;
//! - the eight were in flight at the same time;
//! - seven of the eight took the system prompt's blocks from the cache, and the prompt was
//!   computed once, not eight times;
//! - after shutdown: both engine threads ended, no block was leaked or still held, the cache
//!   file is gone and the port is closed.

mod support;

use engine_core::EngineConfig;
use engine_scheduler::{BackendChoice, Sampling};
use serde_json::{Value, json};
use std::sync::Barrier;
use std::time::Instant;
use support::{HttpResponse, ServerOpts, TestServer};

const REQUESTS: usize = 8;
const MAX_TOKENS: u32 = 24;
const BLOCK: u64 = 16;

/// A system prompt of more than 4,000 tokens (one per byte): numbered lines, each different.
fn system_prompt() -> String {
    let mut text = String::from("You are the operator's assistant. Follow every rule below.\n");
    let mut n = 0u32;
    while text.len() < 4100 {
        n += 1;
        let (a, b) = (n * 7919 % 100, n * 104_729 % 1000);
        text.push_str(&format!("Rule {n}: queue {a} is served before item {b}.\n"));
    }
    text
}

fn sampling(i: usize) -> Sampling {
    // Half take the likeliest token, half are sampled with a seed of their own.
    if i % 2 == 0 {
        Sampling::GREEDY
    } else {
        Sampling {
            temperature: 0.8,
            top_p: 0.95,
            seed: 100 + i as u64,
        }
    }
}

fn question(i: usize) -> String {
    format!("Request {i}: which rule applies to queue {}?", i * 13 + 5)
}

fn usage_of(response: &HttpResponse) -> Value {
    let events = response.events();
    let tail: Value = serde_json::from_str(&events[events.len() - 2]).unwrap();
    tail["usage"].clone()
}

fn gate4(backend: BackendChoice) {
    let mut server = TestServer::start(ServerOpts {
        cfg: EngineConfig {
            max_context: 4608,
            // The specification's chunk size: the system prompt takes nine batches.
            max_prefill_chunk: 512,
            max_batch_tokens: 512 + 64,
            max_batch_rows: 64,
            max_running: 16,
            admission_lookahead: 4,
            max_queued: 64,
            ..EngineConfig::default()
        },
        backend,
        // One copy of the system prompt is 257 blocks. Eight copies would be 2,056: more than
        // memory and file together.
        tier0_blocks: 512,
        file_blocks: 512,
        max_positions: 5000,
    });
    assert_eq!(server.cache_files().len(), 1);
    let system = system_prompt();
    let system_tokens = server.tokenizer.encode(&system, false).unwrap().len() as u64;
    assert!(system_tokens >= 4000, "{system_tokens} tokens");

    let addr = server.addr;
    let start_together = Barrier::new(REQUESTS);
    let system = &system;
    let responses: Vec<(HttpResponse, Instant, Instant)> = std::thread::scope(|scope| {
        let clients: Vec<_> = (0..REQUESTS)
            .map(|i| {
                let start_together = &start_together;
                scope.spawn(move || {
                    let s = sampling(i);
                    let body = json!({
                        "messages": [{"role": "system", "content": system},
                                     {"role": "user", "content": question(i)}],
                        "max_tokens": MAX_TOKENS, "temperature": s.temperature,
                        "top_p": s.top_p, "seed": s.seed, "stream": true,
                        "stream_options": {"include_usage": true},
                    })
                    .to_string();
                    start_together.wait();
                    let sent = Instant::now();
                    let response =
                        support::request(addr, "POST", "/v1/chat/completions", Some(&body));
                    (response, sent, Instant::now())
                })
            })
            .collect();
        clients.into_iter().map(|c| c.join().unwrap()).collect()
    });

    // All eight were in flight at once: the last to start started before the first ended.
    let last_start = responses.iter().map(|r| r.1).max().unwrap();
    let first_end = responses.iter().map(|r| r.2).min().unwrap();
    assert!(last_start < first_end, "the requests did not overlap");

    // Every stream is complete, and is the request's own reply.
    let prompts: Vec<Vec<u32>> = (0..REQUESTS)
        .map(|i| server.prompt_tokens(&[("system", system), ("user", &question(i))]))
        .collect();
    let references: Vec<(Vec<u32>, bool)> = std::thread::scope(|scope| {
        let server = &server;
        let alone: Vec<_> = prompts
            .iter()
            .enumerate()
            .map(|(i, prompt)| {
                scope.spawn(move || server.reference(prompt, MAX_TOKENS, sampling(i)))
            })
            .collect();
        alone.into_iter().map(|t| t.join().unwrap()).collect()
    });
    let mut cached_by_request = Vec::new();
    let mut texts = Vec::new();
    for (i, (response, _, _)) in responses.iter().enumerate() {
        assert_eq!(response.status, 200, "request {i}: {}", response.body);
        let (text, finish, done) = response.stream_text();
        assert!(
            done,
            "request {i} did not end with [DONE]: {}",
            response.body
        );
        let (tokens, ended) = &references[i];
        assert_eq!(
            text,
            server.decode(tokens),
            "request {i} is not what it is alone"
        );
        let want_finish = if *ended { "stop" } else { "length" };
        assert_eq!(finish.as_deref(), Some(want_finish), "request {i}");
        let usage = usage_of(response);
        assert_eq!(usage["prompt_tokens"], prompts[i].len(), "request {i}");
        assert_eq!(usage["completion_tokens"], tokens.len(), "request {i}");
        cached_by_request.push(
            usage["prompt_tokens_details"]["cached_tokens"]
                .as_u64()
                .unwrap(),
        );
        texts.push(text);
    }
    // The replies are not all one text: each request was answered for itself.
    texts.sort();
    texts.dedup();
    assert!(texts.len() > 1, "all eight replies are the same text");

    // Prefix-cache hits. The requests share the template's opening and the system prompt, and
    // differ from there. One computed it; seven found its whole blocks.
    let shared = server
        .prompt_tokens(&[("system", system), ("user", "")])
        .iter()
        .zip(&prompts[0])
        .take_while(|(a, b)| a == b)
        .count() as u64;
    assert!(shared > system_tokens);
    let shared_blocks = shared / BLOCK;
    cached_by_request.sort_unstable();
    assert_eq!(
        cached_by_request[0], 0,
        "one request computed the prompt: {cached_by_request:?}"
    );
    for &cached in &cached_by_request[1..] {
        assert!(
            cached >= shared_blocks * BLOCK && cached <= shared + BLOCK,
            "seven requests reuse the system prompt's {shared_blocks} blocks: \
             {cached_by_request:?}"
        );
    }
    let metrics = server.state.engine().metrics();
    let total_prompt: u64 = prompts.iter().map(|p| p.len() as u64).sum();
    let cached_total: u64 = cached_by_request.iter().sum();
    assert_eq!(metrics.scheduler.cached_prompt_tokens, cached_total);
    assert!(
        metrics.kv.prefix_hit_blocks >= 7 * shared_blocks,
        "{:?}",
        metrics.kv
    );
    // Computed: the shared part once, and each request's own tail. Far from eight times.
    let computed = metrics.scheduler.prefill_tokens + metrics.scheduler.decode_tokens
        - metrics.scheduler.generated_tokens;
    assert!(
        metrics.scheduler.prefill_tokens <= total_prompt - cached_total,
        "{:?}",
        metrics.scheduler
    );
    assert!(
        metrics.scheduler.prefill_tokens < shared + 8 * 6 * BLOCK,
        "the system prompt was computed more than once: {:?}",
        metrics.scheduler
    );
    let _ = computed;
    assert_eq!(metrics.scheduler.completed, 8);
    assert_eq!(metrics.scheduler.failed + metrics.scheduler.cancelled, 0);
    assert_eq!(
        metrics.scheduler.preemptions, 0,
        "sharing made everything fit"
    );
    // The same through the metrics page.
    let page = server.get("/metrics").body;
    assert!(
        page.contains(&format!(
            "vortex_cached_prompt_tokens_total {cached_total}\n"
        )),
        "{page}"
    );
    assert!(
        page.contains("vortex_chat_requests_total{outcome=\"ok\"} 8\n"),
        "{page}"
    );

    // Clean shutdown.
    let report = server.shutdown();
    assert!(report.is_clean(), "{report:?}");
    assert!(report.execution_thread_joined);
    assert_eq!(
        (&report.fault, &report.leak, &report.io_error),
        (&None, &None, &None)
    );
    let usage = report.metrics.usage;
    assert_eq!(usage.sequences, 0);
    assert_eq!(
        (usage.tier0_used, usage.tier1_used, usage.nvme_used),
        (0, 0, 0),
        "{usage:?}"
    );
    assert_eq!((usage.blocks, usage.io_pending), (0, 0), "{usage:?}");
    assert_eq!(report.metrics.live, 0);
    assert!(!server.state.engine().is_running());
    assert!(
        server.cache_files().is_empty(),
        "{:?}",
        server.cache_files()
    );
    assert!(
        std::net::TcpStream::connect(addr).is_err(),
        "the port is closed"
    );
    println!(
        "gate 4 on {}: system prompt {system_tokens} tokens; cached per request \
         {cached_by_request:?}; {} prompt tokens computed of {total_prompt}; {} batches; {} \
         blocks found cached",
        server.info.backend,
        report.metrics.scheduler.prefill_tokens,
        report.metrics.scheduler.batches,
        report.metrics.kv.prefix_hit_blocks
    );
}

#[test]
fn eight_concurrent_streams_share_a_4k_system_prompt() {
    gate4(BackendChoice::Cpu);
}

#[cfg(target_os = "macos")]
#[test]
fn eight_concurrent_streams_share_a_4k_system_prompt_on_metal() {
    gate4(BackendChoice::Metal);
}

/// Needs a Vulkan 1.3 device (`VORTEX_VULKAN_LOADER` on macOS).
#[test]
#[ignore = "needs a Vulkan device"]
fn eight_concurrent_streams_share_a_4k_system_prompt_on_vulkan() {
    gate4(BackendChoice::Vulkan);
}
