//! `vortex bench`: concurrent chat requests against an engine in this process, no HTTP.
//!
//! Every request has the same system prompt and its own question, which is the workload the
//! prefix cache is for. Reported: tokens per second, time to first token, and how much of the
//! prompts came from the cache.

use crate::args::{Opt, Parsed, flag, opt};
use crate::setup::{EngineSetup, describe};
use engine_core::Tokenizer;
use engine_scheduler::{
    EngineHandle, EngineMetrics, FinishReason, GenerationRequest, Sampling, StreamEvent, Usage,
};
use engine_server::template::{ChatMessage, ChatTemplate};
use serde_json::json;
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

pub const BENCH_OPTS: &[Opt] = &[
    opt("requests", "N", "requests to send (default: 8)"),
    opt(
        "concurrency",
        "N",
        "requests in flight at once (default: 8)",
    ),
    opt(
        "max-tokens",
        "N",
        "most tokens to generate per request (default: 64)",
    ),
    opt(
        "system-tokens",
        "N",
        "length of a generated system prompt all requests share (default: 0, none)",
    ),
    opt(
        "system-file",
        "FILE",
        "a text file to use as the shared system prompt instead",
    ),
    opt(
        "temperature",
        "T",
        "0 takes the likeliest token (default: 0)",
    ),
    opt(
        "seed",
        "N",
        "request i is sampled with seed N + i (default: 0)",
    ),
    flag("json", "print the result as JSON"),
    flag(
        "show-output",
        "print every reply (with --json: as `outputs`)",
    ),
];

/// What one request did.
#[derive(Debug, Clone)]
struct Outcome {
    tokens: Vec<u32>,
    reason: FinishReason,
    usage: Usage,
    first_token: Option<Duration>,
    total: Duration,
}

/// Text of about `tokens` tokens: numbered rules, each different, so that it is neither
/// trivially compressible nor a repetition speculation could copy from.
fn system_text(tokenizer: &Tokenizer, tokens: usize) -> Result<String, String> {
    const SUBJECTS: [&str; 8] = [
        "invoice", "schedule", "report", "ticket", "contract", "shipment", "account", "record",
    ];
    const STATES: [&str; 8] = [
        "overdue",
        "incomplete",
        "disputed",
        "duplicated",
        "archived",
        "urgent",
        "missing",
        "unverified",
    ];
    const ACTIONS: [&str; 8] = [
        "summarise",
        "escalate",
        "double-check",
        "translate",
        "reject",
        "approve",
        "annotate",
        "forward",
    ];
    let count = |text: &str| -> Result<usize, String> {
        Ok(tokenizer
            .encode(text, false)
            .map_err(|e| e.to_string())?
            .len())
    };
    let mut text = String::from("You are an assistant that follows these rules exactly.\n");
    let mut total = count(&text)?;
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    let mut rule = 0;
    while total < tokens {
        rule += 1;
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let pick = |shift: u32| (state >> shift) as usize % 8;
        let line = format!(
            "Rule {rule}: when the {} is {}, {} the {} before answering, unless rule {} applies.\n",
            SUBJECTS[pick(33)],
            STATES[pick(40)],
            ACTIONS[pick(47)],
            SUBJECTS[pick(54)],
            (state >> 20) % 97 + 1,
        );
        total += count(&line)?;
        text.push_str(&line);
    }
    Ok(text)
}

/// Runs one request to its end on the calling thread.
fn run_one(
    engine: &EngineHandle,
    prompt: Vec<u32>,
    max: u32,
    sampling: Sampling,
) -> Result<Outcome, String> {
    let (request, mut stream) =
        GenerationRequest::new(prompt, max, sampling).map_err(|e| e.to_string())?;
    let me = std::thread::current();
    let request = request.with_waker(Arc::new(move || me.unpark()));
    let start = Instant::now();
    engine.submit(request).map_err(|e| e.to_string())?;
    let mut tokens = Vec::with_capacity(max as usize);
    let mut first_token = None;
    loop {
        match stream.try_next() {
            Some(StreamEvent::Token(token)) => {
                first_token.get_or_insert_with(|| start.elapsed());
                tokens.push(token);
            }
            Some(StreamEvent::Done { reason, usage }) => {
                return Ok(Outcome {
                    tokens,
                    reason,
                    usage,
                    first_token,
                    total: start.elapsed(),
                });
            }
            None if stream.is_abandoned() => return Err("the engine stopped".to_owned()),
            // The waker unparks this thread; the timeout only bounds a lost wake-up.
            None => std::thread::park_timeout(Duration::from_millis(100)),
        }
    }
}

/// Smallest, median, 90th percentile, largest and mean, in milliseconds.
fn spread(mut values: Vec<Duration>) -> serde_json::Value {
    if values.is_empty() {
        return serde_json::Value::Null;
    }
    values.sort_unstable();
    let ms = |d: Duration| (d.as_secs_f64() * 1e4).round() / 10.0;
    let at = |pct: usize| values[((values.len() - 1) * pct).div_ceil(100)];
    let mean = values.iter().sum::<Duration>() / values.len() as u32;
    json!({
        "min": ms(values[0]), "p50": ms(at(50)), "p90": ms(at(90)),
        "max": ms(values[values.len() - 1]), "mean": ms(mean),
    })
}

fn digest(outcomes: &[Outcome]) -> String {
    // FNV-1a over every request's tokens in request order.
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let mut eat = |value: u32| {
        for byte in value.to_le_bytes() {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    for outcome in outcomes {
        eat(outcome.tokens.len() as u32);
        outcome.tokens.iter().copied().for_each(&mut eat);
    }
    format!("{hash:016x}")
}

pub fn run(parsed: &Parsed) -> Result<ExitCode, String> {
    let setup = EngineSetup::from_args(parsed)?;
    let requests: usize = parsed.number_or("requests", 8)?;
    let concurrency: usize = parsed.number_or("concurrency", 8)?;
    let max_tokens: u32 = parsed.number_or("max-tokens", 64)?;
    let system_tokens: usize = parsed.number_or("system-tokens", 0)?;
    let temperature: f32 = parsed.number_or("temperature", 0.0)?;
    let seed: u64 = parsed.number_or("seed", 0)?;
    if requests == 0 || concurrency == 0 || max_tokens == 0 {
        return Err("`--requests`, `--concurrency` and `--max-tokens` must be at least 1".into());
    }
    if parsed.has("system-file") && parsed.has("system-tokens") {
        return Err("give `--system-file` or `--system-tokens`, not both".into());
    }

    let (state, info) =
        engine_server::open(&setup.model, &setup.cfg, setup.launch).map_err(|e| e.to_string())?;
    let template: ChatTemplate = state.template();
    let tokenizer = state.tokenizer();
    let engine = state.engine();
    if !parsed.has("json") {
        println!("{}", describe(&info, &setup.cfg, template.name()));
    }

    let system = match parsed.text("system-file") {
        Some(path) => {
            Some(std::fs::read_to_string(path).map_err(|e| format!("cannot read {path}: {e}"))?)
        }
        None if system_tokens > 0 => Some(system_text(tokenizer, system_tokens)?),
        None => None,
    };
    let message = |role: &str, content: &str| ChatMessage {
        role: role.to_owned(),
        content: content.to_owned(),
    };
    let encode = |messages: &[ChatMessage]| {
        tokenizer
            .encode(&template.render(messages), false)
            .map_err(|e| e.to_string())
    };
    let system_prompt_tokens = match &system {
        Some(text) => tokenizer
            .encode(text, false)
            .map_err(|e| e.to_string())?
            .len(),
        None => 0,
    };
    let mut prompts = Vec::with_capacity(requests);
    for i in 0..requests {
        let question = format!(
            "Question {}: explain in a few sentences what step {} of the procedure is for.",
            i + 1,
            i * 7 + 3
        );
        let mut messages = Vec::new();
        if let Some(text) = &system {
            messages.push(message("system", text));
        }
        messages.push(message("user", &question));
        prompts.push(encode(&messages)?);
    }
    let longest = prompts.iter().map(Vec::len).max().unwrap_or(0);
    let context = engine.max_context();
    if longest + max_tokens as usize > context {
        return Err(format!(
            "the longest prompt is {longest} tokens and {max_tokens} are to be generated: more \
             than the context of {context} (see `--context`)"
        ));
    }
    let sampling = |i: usize| Sampling {
        temperature,
        top_p: 1.0,
        seed: seed.wrapping_add(i as u64),
    };

    // One short request first, so that what is timed is not the first use of the backend.
    let warm_up = encode(&[message("user", "Say hello.")])?;
    run_one(engine, warm_up, 4, Sampling::GREEDY)?;
    // The counters are published once per batch; the warm-up's last batch is in them once
    // nothing is live.
    let settle = Instant::now();
    while engine.metrics().live > 0 && settle.elapsed() < Duration::from_secs(5) {
        std::thread::sleep(Duration::from_millis(1));
    }
    let before: EngineMetrics = engine.metrics();

    let next = AtomicUsize::new(0);
    let start = Instant::now();
    let mut results: Vec<(usize, Result<Outcome, String>)> = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..concurrency.min(requests))
            .map(|_| {
                scope.spawn(|| {
                    let mut mine = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= requests {
                            return mine;
                        }
                        mine.push((
                            i,
                            run_one(engine, prompts[i].clone(), max_tokens, sampling(i)),
                        ));
                    }
                })
            })
            .collect();
        workers
            .into_iter()
            .flat_map(|worker| worker.join().expect("a bench thread panicked"))
            .collect()
    });
    let wall = start.elapsed();
    results.sort_by_key(|(i, _)| *i);
    let mut outcomes = Vec::with_capacity(requests);
    for (i, result) in results {
        outcomes.push(result.map_err(|e| format!("request {}: {e}", i + 1))?);
    }
    let settle = Instant::now();
    while engine.metrics().live > 0 && settle.elapsed() < Duration::from_secs(5) {
        std::thread::sleep(Duration::from_millis(1));
    }
    let after = engine.metrics();
    let report = engine.shutdown();
    let clean = report.as_ref().is_some_and(|r| r.is_clean());

    let sum =
        |f: fn(&Usage) -> u32| -> u64 { outcomes.iter().map(|o| u64::from(f(&o.usage))).sum() };
    let prompt_tokens = sum(|u| u.prompt_tokens);
    let cached = sum(|u| u.cached_tokens);
    let generated = sum(|u| u.completion_tokens);
    let count =
        |want: fn(&FinishReason) -> bool| outcomes.iter().filter(|o| want(&o.reason)).count();
    let failed = count(|r| matches!(r, FinishReason::Failed(_) | FinishReason::Cancelled));
    let (s0, s1) = (&before.scheduler, &after.scheduler);
    let seconds = wall.as_secs_f64();
    let mut result = json!({
        "backend": info.backend,
        "device": info.device,
        "speculation": setup.cfg.speculation.enabled,
        "requests": requests,
        "concurrency": concurrency.min(requests),
        "max_tokens": max_tokens,
        "system_prompt_tokens": system_prompt_tokens,
        "wall_seconds": (seconds * 1e3).round() / 1e3,
        "prompt_tokens": prompt_tokens,
        "cached_prompt_tokens": cached,
        "prefix_hit_rate": if prompt_tokens == 0 { 0.0 } else { cached as f64 / prompt_tokens as f64 },
        "computed_prompt_tokens": s1.prefill_tokens - s0.prefill_tokens,
        "generated_tokens": generated,
        "generated_tokens_per_second": ((generated as f64 / seconds) * 10.0).round() / 10.0,
        "time_to_first_token_ms": spread(outcomes.iter().filter_map(|o| o.first_token).collect()),
        "request_ms": spread(outcomes.iter().map(|o| o.total).collect()),
        "finish": {
            "stop": count(|r| *r == FinishReason::Stop),
            "length": count(|r| *r == FinishReason::Length),
            "failed": failed,
        },
        "batches": s1.batches - s0.batches,
        "execute_seconds": (after.execute_us - before.execute_us) as f64 / 1e6,
        "drafted_tokens": s1.drafted_tokens - s0.drafted_tokens,
        "accepted_draft_tokens": s1.accepted_draft_tokens - s0.accepted_draft_tokens,
        "waited_for_prefix": s1.waited_for_prefix - s0.waited_for_prefix,
        "preemptions": s1.preemptions - s0.preemptions,
        "kv": {
            "prefix_hit_blocks": after.kv.prefix_hit_blocks - before.kv.prefix_hit_blocks,
            "spilled": after.kv.spilled - before.kv.spilled,
            "restored": after.kv.restored - before.kv.restored,
            "dropped": after.kv.dropped - before.kv.dropped,
        },
        "output_digest": digest(&outcomes),
        "clean_shutdown": clean,
    });

    let mut replies = Vec::new();
    if parsed.has("show-output") {
        for outcome in &outcomes {
            replies.push(
                tokenizer
                    .decode(&outcome.tokens, true)
                    .map_err(|e| e.to_string())?,
            );
        }
        result["outputs"] = json!(replies);
        result["output_tokens"] = json!(outcomes.iter().map(|o| &o.tokens).collect::<Vec<_>>());
    }
    if parsed.has("json") {
        println!("{result:#}");
    } else {
        let r = &result;
        let line = |v: &serde_json::Value| match v {
            serde_json::Value::Null => "none produced".to_owned(),
            v => format!(
                "median {} ms, 90% within {} ms, longest {} ms",
                v["p50"], v["p90"], v["max"]
            ),
        };
        println!(
            "\n{requests} requests, {} at once, up to {max_tokens} tokens each, after one \
             warm-up request",
            r["concurrency"]
        );
        println!(
            "prompts:     {prompt_tokens} tokens ({system_prompt_tokens} of each are the shared \
             system prompt); {cached} from the cache ({:.1}%), {} computed",
            r["prefix_hit_rate"].as_f64().unwrap_or(0.0) * 100.0,
            r["computed_prompt_tokens"]
        );
        println!(
            "generated:   {generated} tokens in {:.2} s: {} tokens/s",
            seconds, r["generated_tokens_per_second"]
        );
        println!("first token: {}", line(&r["time_to_first_token_ms"]));
        println!("request:     {}", line(&r["request_ms"]));
        println!(
            "engine:      {} batches, {:.2} s computing; {} requests waited for a shared prefix, \
             {} preemptions",
            r["batches"],
            r["execute_seconds"].as_f64().unwrap_or(0.0),
            r["waited_for_prefix"],
            r["preemptions"]
        );
        if setup.cfg.speculation.enabled {
            println!(
                "speculation: {} tokens drafted, {} accepted",
                r["drafted_tokens"], r["accepted_draft_tokens"]
            );
        }
        println!(
            "cache:       {} blocks found cached, {} written to the file, {} read back, {} \
             dropped",
            r["kv"]["prefix_hit_blocks"],
            r["kv"]["spilled"],
            r["kv"]["restored"],
            r["kv"]["dropped"]
        );
        println!(
            "output:      {} ended by the model, {} at the token limit, {failed} failed; digest {}",
            r["finish"]["stop"],
            r["finish"]["length"],
            r["output_digest"].as_str().unwrap_or("")
        );
        println!("shutdown:    {}", if clean { "clean" } else { "NOT clean" });
        for (i, reply) in replies.iter().enumerate() {
            println!("\nreply {}:\n{reply}", i + 1);
        }
    }
    if failed > 0 || !clean {
        if let Some(report) = report.filter(|r| !r.is_clean()) {
            eprintln!(
                "shutdown: fault {:?}, leak {:?}, I/O error {:?}",
                report.fault, report.leak, report.io_error
            );
        }
        return Ok(ExitCode::FAILURE);
    }
    Ok(ExitCode::SUCCESS)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spread_of_durations() {
        assert_eq!(spread(Vec::new()), serde_json::Value::Null);
        let values = (1..=10).map(Duration::from_millis).collect();
        let s = spread(values);
        assert_eq!(s["min"], 1.0);
        assert_eq!(s["p50"], 6.0);
        assert_eq!(s["p90"], 10.0);
        assert_eq!(s["max"], 10.0);
        assert_eq!(s["mean"], 5.5);
        let one = spread(vec![Duration::from_micros(1250)]);
        assert_eq!((&one["min"], &one["p90"]), (&json!(1.3), &json!(1.3)));
    }

    #[test]
    fn the_digest_tells_outputs_apart() {
        let outcome = |tokens: &[u32]| Outcome {
            tokens: tokens.to_vec(),
            reason: FinishReason::Length,
            usage: Usage::default(),
            first_token: None,
            total: Duration::ZERO,
        };
        let a = digest(&[outcome(&[1, 2]), outcome(&[3])]);
        assert_eq!(a, digest(&[outcome(&[1, 2]), outcome(&[3])]));
        assert_ne!(a, digest(&[outcome(&[1]), outcome(&[2, 3])]));
        assert_ne!(a, digest(&[outcome(&[1, 2]), outcome(&[4])]));
        assert_eq!(a.len(), 16);
    }
}
