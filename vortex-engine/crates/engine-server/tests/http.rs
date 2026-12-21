//! The HTTP API over a real loopback socket, on a tiny model.

mod support;

use engine_core::EngineConfig;
use engine_scheduler::Sampling;
use serde_json::{Value, json};
use std::io::Read;
use std::time::{Duration, Instant};
use support::{LONG_REPLY, ServerOpts, TestServer, parse_response, send};

fn user(text: &str) -> Value {
    json!([{"role": "user", "content": text}])
}

#[test]
fn a_reply_in_one_piece() {
    let mut server = TestServer::start(ServerOpts::default());
    let body = json!({
        "model": "anything", "messages": user("Hello there"), "max_tokens": 24, "temperature": 0,
    });
    let response = server.chat(&body);
    assert_eq!(response.status, 200, "{}", response.body);
    assert!(
        response
            .header("content-type")
            .unwrap()
            .starts_with("application/json")
    );
    let reply = response.json();
    assert_eq!(reply["object"], "chat.completion");
    assert_eq!(reply["model"], "tiny");
    assert!(reply["id"].as_str().unwrap().starts_with("chatcmpl-"));
    assert!(reply["created"].as_u64().unwrap() > 1_700_000_000);
    assert_eq!(reply["choices"].as_array().unwrap().len(), 1);
    assert_eq!(reply["choices"][0]["index"], 0);
    assert_eq!(reply["choices"][0]["message"]["role"], "assistant");

    // The same request with nothing in between: a backend fed one token per batch.
    let prompt = server.prompt_tokens(&[("user", "Hello there")]);
    let (tokens, ended) = server.reference(&prompt, 24, Sampling::GREEDY);
    assert_eq!(
        reply["choices"][0]["message"]["content"],
        server.decode(&tokens)
    );
    let finish = if ended { "stop" } else { "length" };
    assert_eq!(reply["choices"][0]["finish_reason"], finish);
    assert_eq!(reply["usage"]["prompt_tokens"], prompt.len());
    assert_eq!(reply["usage"]["completion_tokens"], tokens.len());
    assert_eq!(reply["usage"]["total_tokens"], prompt.len() + tokens.len());
    assert_eq!(reply["usage"]["prompt_tokens_details"]["cached_tokens"], 0);

    // The second time, the prompt's whole blocks are in the cache.
    let again = server.chat(&body).json();
    assert_eq!(
        again["choices"][0]["message"],
        reply["choices"][0]["message"]
    );
    let cached = again["usage"]["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap();
    assert_eq!(cached, (prompt.len() as u64 - 1) / 16 * 16);
    assert_ne!(again["id"], reply["id"]);
    assert!(server.shutdown().is_clean());
}

#[test]
fn a_streamed_reply() {
    let mut server = TestServer::start(ServerOpts::default());
    let request = |stream: bool, usage: bool| {
        json!({
            "messages": [{"role": "system", "content": "Be brief."},
                         {"role": "user", "content": "Tell me something"}],
            "max_tokens": 40, "temperature": 0.7, "top_p": 0.9, "seed": 11, "stream": stream,
            "stream_options": {"include_usage": usage},
        })
    };
    let whole = server.chat(&request(false, false)).json();
    let content = whole["choices"][0]["message"]["content"].as_str().unwrap();
    assert!(!content.is_empty());

    let response = server.chat(&request(true, false));
    assert_eq!(response.status, 200);
    assert_eq!(response.header("content-type"), Some("text/event-stream"));
    let events = response.events();
    assert_eq!(events.last().unwrap(), "[DONE]");
    let chunks: Vec<Value> = events[..events.len() - 1]
        .iter()
        .map(|e| serde_json::from_str(e).unwrap())
        .collect();
    assert!(
        chunks.len() >= 3,
        "a role chunk, text and a final chunk: {events:?}"
    );
    for chunk in &chunks {
        assert_eq!(chunk["object"], "chat.completion.chunk");
        assert_eq!(chunk["model"], "tiny");
        assert_eq!(chunk["id"], chunks[0]["id"]);
        assert!(chunk.get("usage").is_none());
    }
    assert_eq!(
        chunks[0]["choices"][0]["delta"],
        json!({"role": "assistant", "content": ""})
    );
    let last = chunks.last().unwrap();
    assert_eq!(last["choices"][0]["delta"], json!({}));
    assert_eq!(
        last["choices"][0]["finish_reason"],
        whole["choices"][0]["finish_reason"]
    );
    for chunk in &chunks[..chunks.len() - 1] {
        assert!(chunk["choices"][0]["finish_reason"].is_null());
    }
    // The pieces put together are the reply in one piece: same seed, same text.
    let (text, _, done) = response.stream_text();
    assert!(done);
    assert_eq!(text, content);

    // With `include_usage`, one more chunk carries the usage and no choice.
    let with_usage = server.chat(&request(true, true));
    let events = with_usage.events();
    let tail: Value = serde_json::from_str(&events[events.len() - 2]).unwrap();
    assert_eq!(tail["choices"], json!([]));
    assert_eq!(
        tail["usage"]["completion_tokens"],
        whole["usage"]["completion_tokens"]
    );
    assert_eq!(
        tail["usage"]["prompt_tokens"],
        whole["usage"]["prompt_tokens"]
    );
    assert_eq!(with_usage.stream_text().0, content);

    // The sampled reply is what the model gives with this seed and nothing in between.
    let prompt = server.prompt_tokens(&[("system", "Be brief."), ("user", "Tell me something")]);
    let sampling = Sampling {
        temperature: 0.7,
        top_p: 0.9,
        seed: 11,
    };
    let (tokens, _) = server.reference(&prompt, 40, sampling);
    assert_eq!(content, server.decode(&tokens));
    assert!(server.shutdown().is_clean());
}

#[test]
fn seeds_stop_strings_and_the_end_of_a_turn() {
    let mut server = TestServer::start(ServerOpts::default());
    let ask = |extra: Value| {
        let mut body = json!({"messages": user("Count for me"), "max_tokens": 48});
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        server.chat(&body).json()
    };
    let content = |reply: &Value| {
        reply["choices"][0]["message"]["content"]
            .as_str()
            .unwrap()
            .to_owned()
    };

    // The same seed gives the same reply, another seed another.
    let a = ask(json!({"seed": 5}));
    assert_eq!(content(&a), content(&ask(json!({"seed": 5}))));
    assert_ne!(content(&a), content(&ask(json!({"seed": 6}))));
    // Without a seed every reply is its own.
    assert_ne!(content(&ask(json!({}))), content(&ask(json!({}))));

    // A stop string: the reply ends before its first occurrence, and says so.
    let full = content(&ask(json!({"temperature": 0})));
    let characters: Vec<(usize, char)> = full.char_indices().collect();
    assert!(characters.len() > 12, "{full:?}");
    let (start, _) = characters[characters.len() / 2];
    let (end, _) = characters[characters.len() / 2 + 2];
    let stop = &full[start..end];
    let cut = &full[..full.find(stop).unwrap()];
    let stopped = ask(json!({"temperature": 0, "stop": [stop, "\u{1F600} never"]}));
    // Whether the engine had computed all 48 tokens by the time the server saw the stop string
    // is a race this short reply can lose; `a_stop_string_stops_the_engine` checks that.
    assert_eq!(content(&stopped), cut);
    assert_eq!(stopped["choices"][0]["finish_reason"], "stop");
    // The same through a stream.
    let streamed = server.chat(&json!({
        "messages": user("Count for me"), "max_tokens": 48, "temperature": 0, "stop": stop,
        "stream": true,
    }));
    assert_eq!(
        streamed.stream_text(),
        (cut.to_owned(), Some("stop".to_owned()), true)
    );

    // The model ending its turn. A greedy tiny model rarely emits `<|im_end|>`, so look for a
    // seed with which a sampled reply does, well before the token limit. The token ends the
    // reply and is not part of it.
    let prompt = server.prompt_tokens(&[("user", "Count for me")]);
    let mut found = None;
    for seed in 0..400 {
        let sampling = Sampling {
            temperature: 1.5,
            top_p: 1.0,
            seed,
        };
        let (tokens, ended) = server.reference(&prompt, 40, sampling);
        if ended && tokens.len() >= 2 {
            found = Some((seed, tokens));
            break;
        }
    }
    let (seed, tokens) = found.expect("some seed ends the turn within 40 tokens");
    assert!(tokens.len() < 40);
    let reply = ask(json!({"max_tokens": 40, "temperature": 1.5, "seed": seed}));
    assert_eq!(reply["choices"][0]["finish_reason"], "stop");
    assert_eq!(content(&reply), server.decode(&tokens));
    assert_eq!(reply["usage"]["completion_tokens"], tokens.len());
    assert!(server.shutdown().is_clean());
}

/// A stop string cancels the request: the engine stops computing the reply. The reply asked
/// for is long, so that the engine cannot finish it before the server has seen the stop string,
/// however the threads are scheduled.
#[test]
fn a_stop_string_stops_the_engine() {
    let mut server = TestServer::start(ServerOpts::long_context());
    // The start of the greedy reply; the long reply below begins with the same tokens.
    let start = server
        .chat(&json!({"messages": user("Count for me"), "max_tokens": 48, "temperature": 0}))
        .json();
    assert_eq!(start["choices"][0]["finish_reason"], "length", "{start}");
    let text = start["choices"][0]["message"]["content"].as_str().unwrap();
    let characters: Vec<(usize, char)> = text.char_indices().collect();
    assert!(characters.len() > 12, "{text:?}");
    let (from, _) = characters[4];
    let (to, _) = characters[6];
    let stop = &text[from..to];
    let cut = &text[..text.find(stop).unwrap()];

    let limit = u64::from(LONG_REPLY);
    let stopped = server
        .chat(&json!({
            "messages": user("Count for me"), "max_tokens": LONG_REPLY, "temperature": 0,
            "stop": stop,
        }))
        .json();
    assert_eq!(stopped["choices"][0]["message"]["content"], cut);
    assert_eq!(stopped["choices"][0]["finish_reason"], "stop");
    let computed = stopped["usage"]["completion_tokens"].as_u64().unwrap();
    assert!(computed < limit, "the engine stopped computing: {stopped}");
    let metrics = server.state.engine().metrics();
    assert!(
        metrics.scheduler.generated_tokens < 48 + limit,
        "{metrics:?}"
    );
    assert!(server.shutdown().is_clean());
}

#[test]
fn what_cannot_be_served_is_refused_with_a_reason() {
    let mut server = TestServer::start(ServerOpts::default());
    let cases = [
        (
            json!({"messages": user("x"), "tools": [{"type": "function"}]}),
            "tools",
        ),
        (json!({"messages": user("x"), "n": 3}), "n"),
        (json!({"messages": user("x"), "logprobs": true}), "logprobs"),
        (
            json!({"messages": user("x"), "temperature": 9}),
            "temperature",
        ),
        (json!({"messages": []}), "messages"),
        (json!({"prompt": "not a chat request"}), "body"),
    ];
    for (body, param) in &cases {
        let response = server.chat(body);
        assert_eq!(response.status, 400, "{body}");
        let error = &response.json()["error"];
        assert_eq!(error["param"], *param, "{body}");
        assert_eq!(error["type"], "invalid_request_error");
        assert!(!error["message"].as_str().unwrap().is_empty());
    }
    let response = support::request(server.addr, "POST", "/v1/chat/completions", Some("{ nope"));
    assert_eq!(response.status, 400);

    // A prompt longer than the context of 512 tokens (one token per byte here).
    let long = "x".repeat(600);
    let response = server.chat(&json!({"messages": user(&long)}));
    assert_eq!(response.status, 400);
    assert_eq!(response.json()["error"]["code"], "context_length_exceeded");
    // One that fits gets what room is left, whatever it asked for.
    let nearly = "x".repeat(470);
    let prompt = server.prompt_tokens(&[("user", &nearly)]);
    let reply = server
        .chat(&json!({"messages": user(&nearly), "max_tokens": 100_000, "temperature": 0}))
        .json();
    let produced = reply["usage"]["completion_tokens"].as_u64().unwrap() as usize;
    assert!(produced <= 512 - prompt.len(), "{reply}");
    if reply["choices"][0]["finish_reason"] == "length" {
        assert_eq!(produced, 512 - prompt.len());
    }

    assert_eq!(server.get("/v1/nothing").status, 404);
    assert_eq!(server.get("/v1/chat/completions").status, 405);
    // Nothing above reached the engine except the last request.
    assert_eq!(server.state.engine().metrics().scheduler.submitted, 1);
    assert!(server.shutdown().is_clean());
}

#[test]
fn models_health_and_metrics() {
    let mut server = TestServer::start(ServerOpts::default());
    let models = server.get("/v1/models").json();
    assert_eq!(models["object"], "list");
    assert_eq!(models["data"][0]["id"], "tiny");
    assert_eq!(models["data"][0]["object"], "model");
    let health = server.get("/health");
    assert_eq!(
        (health.status, health.json()["status"].as_str()),
        (200, Some("ok"))
    );

    // Greedy, so that every reply has tokens: a sampled one can end on its first token, which
    // then is no token of the reply and leaves no time to the first token.
    for _ in 0..2 {
        let reply = server.chat(&json!({
            "messages": user("Hello"), "max_tokens": 10, "temperature": 0,
        }));
        assert_eq!(reply.status, 200);
        assert_ne!(reply.json()["usage"]["completion_tokens"], 0);
    }
    assert_eq!(
        server.chat(&json!({"messages": user("x"), "n": 2})).status,
        400
    );
    let streamed = server.chat(&json!({
        "messages": user("Hello"), "max_tokens": 5, "temperature": 0, "stream": true,
    }));
    let (text, _, done) = streamed.stream_text();
    assert!(done && !text.is_empty(), "{}", streamed.body);

    // The engine ends a reply before it publishes the counters that count it, so the page can
    // be a moment behind the last reply: wait until the engine has published all three.
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let metrics = server.state.engine().metrics();
        if metrics.scheduler.completed == 3 && metrics.live == 0 {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "the engine never published the three replies: {metrics:?}"
        );
        std::thread::sleep(Duration::from_millis(2));
    }
    let page = server.get("/metrics");
    assert_eq!(page.status, 200);
    assert!(
        page.header("content-type")
            .unwrap()
            .starts_with("text/plain; version=0.0.4")
    );
    let value = |series: &str| -> f64 {
        page.body
            .lines()
            .find_map(|line| line.strip_prefix(series)?.strip_prefix(' '))
            .unwrap_or_else(|| panic!("no series `{series}` in\n{}", page.body))
            .parse()
            .unwrap()
    };
    assert_eq!(value("vortex_up"), 1.0);
    assert_eq!(value("vortex_chat_requests_total{outcome=\"ok\"}"), 3.0);
    assert_eq!(
        value("vortex_chat_requests_total{outcome=\"rejected\"}"),
        1.0
    );
    assert_eq!(value("vortex_requests_total{end=\"completed\"}"), 3.0);
    assert_eq!(value("vortex_requests_submitted_total"), 3.0);
    assert_eq!(value("vortex_time_to_first_token_seconds_count"), 3.0);
    assert!(value("vortex_generated_tokens_total") >= 3.0);
    assert!(value("vortex_prefill_tokens_total") > 10.0);
    assert!(
        value("vortex_cached_prompt_tokens_total") > 0.0,
        "the second Hello was cached"
    );
    assert!(value("vortex_kv_prefix_hit_blocks_total") >= 2.0);
    assert_eq!(value("vortex_kv_slots{tier=\"0\"}"), 256.0);
    assert!(value("vortex_execute_seconds_total") > 0.0);
    assert_eq!(value("vortex_requests_live"), 0.0);
    assert!(server.shutdown().is_clean());
}

/// A client that goes away in the middle of a stream: the engine stops computing for it.
#[test]
fn a_client_that_disconnects_cancels_its_request() {
    let mut server = TestServer::start(ServerOpts::long_context());
    let limit = u64::from(LONG_REPLY);
    let body = json!({
        "messages": user("Go on"), "max_tokens": LONG_REPLY, "temperature": 0, "stream": true,
    });
    let mut stream = send(
        server.addr,
        "POST",
        "/v1/chat/completions",
        Some(&body.to_string()),
    );
    // Read until some text has arrived, then hang up.
    let mut seen = Vec::new();
    let mut buffer = [0u8; 512];
    while seen.windows(8).filter(|w| w == b"\"content").count() < 4 {
        let n = stream.read(&mut buffer).unwrap();
        assert!(
            n > 0,
            "the stream ended early: {}",
            String::from_utf8_lossy(&seen)
        );
        seen.extend_from_slice(&buffer[..n]);
    }
    drop(stream);
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let metrics = server.state.engine().metrics();
        if metrics.scheduler.cancelled == 1 && metrics.live == 0 {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "the request was never cancelled: {metrics:?}"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
    let metrics = server.state.engine().metrics();
    assert_eq!(metrics.scheduler.completed, 0, "{metrics:?}");
    assert!(metrics.scheduler.generated_tokens < limit, "{metrics:?}");
    assert_eq!(metrics.usage.sequences, 0);
    // The same for a reply in one piece: hanging up while it is computed cancels it.
    let body = json!({
        "messages": user("Go on and on"), "max_tokens": LONG_REPLY, "temperature": 0,
    });
    let stream = send(
        server.addr,
        "POST",
        "/v1/chat/completions",
        Some(&body.to_string()),
    );
    let deadline = Instant::now() + Duration::from_secs(30);
    while server.state.engine().metrics().scheduler.submitted < 2 {
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(2));
    }
    drop(stream);
    loop {
        let metrics = server.state.engine().metrics();
        if metrics.scheduler.cancelled == 2 && metrics.live == 0 {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "the second was never cancelled: {metrics:?}"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
    let metrics = server.state.engine().metrics();
    assert_eq!(metrics.scheduler.completed, 0, "{metrics:?}");
    assert!(
        metrics.scheduler.generated_tokens < 2 * limit,
        "{metrics:?}"
    );
    // The server goes on serving.
    assert_eq!(
        server
            .chat(&json!({"messages": user("Hi"), "max_tokens": 4}))
            .status,
        200
    );
    let page = server.get("/metrics").body;
    assert!(
        page.contains("vortex_chat_requests_total{outcome=\"client_gone\"} 1\n"),
        "{page}"
    );
    assert!(server.shutdown().is_clean());
}

/// A stream with nothing to send yet, because its request waits its turn, still notices that
/// its client has gone: the request is cancelled before it is ever computed.
#[test]
fn a_client_that_leaves_while_its_request_waits_is_noticed() {
    let mut server = TestServer::start(ServerOpts {
        cfg: EngineConfig {
            max_running: 1,
            admission_lookahead: 0,
            ..ServerOpts::long_context().cfg
        },
        ..ServerOpts::long_context()
    });
    let engine = || server.state.engine().metrics();
    let wait_for = |what: &str, done: &dyn Fn() -> bool| {
        let deadline = Instant::now() + Duration::from_secs(60);
        while !done() {
            assert!(Instant::now() < deadline, "{what}: {:?}", engine());
            std::thread::sleep(Duration::from_millis(2));
        }
    };
    // A long greedy reply holds the one place for several seconds.
    let first_prompt = server.prompt_tokens(&[("user", "First")]).len() as u64;
    let long = json!({
        "messages": user("First"), "max_tokens": LONG_REPLY, "temperature": 0, "stream": true,
    });
    let first = send(
        server.addr,
        "POST",
        "/v1/chat/completions",
        Some(&long.to_string()),
    );
    wait_for("the first request computes", &|| {
        engine().scheduler.generated_tokens > 0
    });
    let started = Instant::now();
    let second = json!({"messages": user("Second, waiting"), "max_tokens": 8, "stream": true});
    let waiting = send(
        server.addr,
        "POST",
        "/v1/chat/completions",
        Some(&second.to_string()),
    );
    wait_for("the second request is taken", &|| {
        engine().scheduler.submitted == 2
    });
    drop(waiting);
    wait_for("the second request is cancelled", &|| {
        engine().scheduler.cancelled == 1
    });
    let metrics = engine();
    // It never had a turn: only the first prompt was computed, and the first still runs.
    assert_eq!(
        metrics.scheduler.prefill_tokens,
        first_prompt - 1,
        "{metrics:?}"
    );
    assert_eq!(
        (metrics.scheduler.completed, metrics.live),
        (0, 1),
        "{metrics:?}"
    );
    println!(
        "noticed {:?} after the second request was sent; the first had {} tokens by then",
        started.elapsed(),
        metrics.scheduler.generated_tokens
    );
    drop(first);
    wait_for("the first request is cancelled", &|| {
        engine().scheduler.cancelled == 2
    });
    assert!(server.shutdown().is_clean());
}

/// Shutting down with replies in flight: a stream ends with an error event instead of
/// `[DONE]`, a waiting reply gets a 503, and the engine leaves nothing behind.
#[test]
fn shutdown_ends_replies_in_flight() {
    let mut server = TestServer::start(ServerOpts {
        cfg: EngineConfig {
            max_running: 1,
            admission_lookahead: 0,
            ..ServerOpts::long_context().cfg
        },
        ..ServerOpts::long_context()
    });
    assert_eq!(server.cache_files().len(), 1, "{:?}", server.cache_files());
    let addr = server.addr;
    let streaming = std::thread::spawn(move || {
        let body = json!({
            "messages": user("A long one"), "max_tokens": LONG_REPLY, "temperature": 0,
            "stream": true,
        });
        support::request(
            addr,
            "POST",
            "/v1/chat/completions",
            Some(&body.to_string()),
        )
    });
    // One sequence runs at a time, so this one waits behind the stream.
    let waiting = std::thread::spawn(move || {
        let body = json!({
            "messages": user("Another"), "max_tokens": LONG_REPLY, "temperature": 0,
        });
        support::request(
            addr,
            "POST",
            "/v1/chat/completions",
            Some(&body.to_string()),
        )
    });
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let metrics = server.state.engine().metrics();
        if metrics.scheduler.submitted == 2 && metrics.scheduler.generated_tokens > 5 {
            break;
        }
        assert!(Instant::now() < deadline, "{metrics:?}");
        std::thread::sleep(Duration::from_millis(2));
    }
    let report = server.shutdown();
    assert!(report.is_clean(), "{report:?}");
    assert_eq!(report.metrics.scheduler.completed, 0);

    let streamed = streaming.join().unwrap();
    assert_eq!(streamed.status, 200);
    let events = streamed.events();
    assert_ne!(events.last().unwrap(), "[DONE]");
    let error: Value = serde_json::from_str(events.last().unwrap()).unwrap();
    assert_eq!(error["error"]["code"], "shutting_down");
    let waited = waiting.join().unwrap();
    assert_eq!(waited.status, 503, "{}", waited.body);
    assert_eq!(waited.json()["error"]["code"], "shutting_down");

    assert!(
        server.cache_files().is_empty(),
        "{:?}",
        server.cache_files()
    );
    assert!(
        std::net::TcpStream::connect(addr).is_err(),
        "the port is closed"
    );
    assert!(server.state.shutdown_report().is_some());
}

#[test]
fn a_full_queue_answers_429() {
    let mut server = TestServer::start(ServerOpts {
        cfg: EngineConfig {
            max_running: 1,
            admission_lookahead: 0,
            max_queued: 1,
            ..ServerOpts::long_context().cfg
        },
        ..ServerOpts::long_context()
    });
    let addr = server.addr;
    // One running, one waiting in the scheduler, one waiting to be taken: the fourth and later
    // find no room. Open more than that, each on its own connection, and keep them open.
    let body = json!({
        "messages": user("Long"), "max_tokens": LONG_REPLY, "temperature": 0, "stream": true,
    })
    .to_string();
    // A 200 means a request is in the engine's queue of one, not that the engine has taken it
    // from there. Until it has, the next request finds that queue full; so wait for the engine
    // to take each of the first two, which it has room for.
    let taken = |count: usize| {
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            let metrics = server.state.engine().metrics();
            if metrics.scheduler.submitted == count as u64 {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "the engine never took request {count}: {metrics:?}"
            );
            std::thread::sleep(Duration::from_millis(2));
        }
    };
    let mut open = Vec::new();
    let mut refused = 0;
    for _ in 0..8 {
        let mut stream = send(addr, "POST", "/v1/chat/completions", Some(&body));
        let mut head = [0u8; 12];
        stream.read_exact(&mut head).unwrap();
        match &head[9..12] {
            b"200" => {
                open.push(stream);
                if open.len() <= 2 {
                    taken(open.len());
                }
            }
            b"429" => {
                let mut rest = Vec::new();
                stream.read_to_end(&mut rest).unwrap();
                let mut raw = head.to_vec();
                raw.extend(rest);
                let response = parse_response(&raw);
                assert_eq!(response.json()["error"]["code"], "queue_full");
                refused += 1;
            }
            other => panic!("status {}", String::from_utf8_lossy(other)),
        }
    }
    // The first reply runs for about a second, so no place frees up while these are sent.
    assert_eq!((open.len(), refused), (3, 5), "accepted and refused");
    drop(open);
    assert!(server.shutdown().is_clean());
}

#[test]
fn a_model_without_a_usable_template_or_tokenizer_is_refused() {
    use engine_scheduler::LaunchOptions;
    use engine_server::ModelSetup;
    let model = support::model_on_disk(256);
    let cfg = EngineConfig {
        max_context: 128,
        ..EngineConfig::default()
    };
    let launch = || LaunchOptions {
        backend: engine_scheduler::BackendChoice::Cpu,
        kv_memory_bytes: Some(8 << 20),
        ..LaunchOptions::default()
    };
    let setup = ModelSetup {
        model: model.path.clone(),
        ..ModelSetup::default()
    };
    // As written to disk it opens, and is listed under its file name.
    let (state, info) = engine_server::open(&setup, &cfg, launch()).unwrap();
    assert_eq!(state.template().name(), "chatml");
    assert_eq!(state.model_id(), "model");
    // The format's end-of-turn tokens end a sequence, besides the model's own.
    assert_eq!(info.eos, [support::END_OF_TEXT, support::IM_END]);
    drop(state);

    let err = |setup: &ModelSetup| {
        engine_server::open(setup, &cfg, launch())
            .err()
            .unwrap()
            .to_string()
    };
    let named = ModelSetup {
        chat_template: Some("mustache".to_owned()),
        ..setup.clone()
    };
    assert!(
        err(&named).contains("no chat template `mustache`"),
        "{}",
        err(&named)
    );
    let elsewhere = ModelSetup {
        tokenizer: Some(model.path.with_file_name("missing.json")),
        ..setup.clone()
    };
    assert!(
        err(&elsewhere).contains("no tokenizer at"),
        "{}",
        err(&elsewhere)
    );
    // A context longer than the model takes.
    let too_long = EngineConfig {
        max_context: 4096,
        ..EngineConfig::default()
    };
    let e = engine_server::open(&setup, &too_long, launch())
        .err()
        .unwrap()
        .to_string();
    assert!(e.contains("at most 256 positions"), "{e}");
}

/// A GGUF with no tokenizer.json beside it is served with the vocabulary it carries, which
/// tokenizes as the tokenizer.json it was made from.
#[test]
fn a_gguf_without_a_tokenizer_json_uses_its_own_vocabulary() {
    let model = support::model_with_vocab(256);
    assert!(!model.path.with_file_name("tokenizer.json").exists());
    let cfg = EngineConfig {
        max_context: 128,
        ..EngineConfig::default()
    };
    let launch = engine_scheduler::LaunchOptions {
        backend: engine_scheduler::BackendChoice::Cpu,
        kv_memory_bytes: Some(8 << 20),
        ..engine_scheduler::LaunchOptions::default()
    };
    let setup = engine_server::ModelSetup {
        model: model.path.clone(),
        ..engine_server::ModelSetup::default()
    };
    let (state, info) = engine_server::open(&setup, &cfg, launch).unwrap();
    assert_eq!(state.tokenizer_source(), "the model file's vocabulary");
    assert_eq!(info.eos, [support::END_OF_TEXT, support::IM_END]);
    let json = engine_core::Tokenizer::from_bytes(support::tokenizer_json().as_bytes()).unwrap();
    for text in [
        "<|im_start|>user\nhello, wörld 🙂<|im_end|>\n",
        "  two  spaces\n\n",
        "",
    ] {
        assert_eq!(
            state.tokenizer().encode(text, false).unwrap(),
            json.encode(text, false).unwrap(),
            "{text:?}"
        );
    }
}
