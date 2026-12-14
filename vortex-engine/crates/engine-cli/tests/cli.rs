//! The built `vortex` binary, on a tiny model.

#[path = "../../engine-server/tests/support/mod.rs"]
mod support;

use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Read};
use std::net::SocketAddr;
use std::process::{Child, Command, Output, Stdio};
use std::time::{Duration, Instant};

fn vortex() -> Command {
    Command::new(env!("CARGO_BIN_EXE_vortex"))
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

/// Runs `vortex` to its end. A command that should have ended and did not (a server that
/// started when it should have refused to) is stopped and fails the test.
fn run(args: &[&str]) -> Output {
    run_within(args, Duration::from_secs(120))
}

fn run_within(args: &[&str], limit: Duration) -> Output {
    let mut child = vortex()
        .args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("run vortex");
    fn collect(mut pipe: impl Read + Send + 'static) -> std::thread::JoinHandle<Vec<u8>> {
        std::thread::spawn(move || {
            let mut all = Vec::new();
            let _ = pipe.read_to_end(&mut all);
            all
        })
    }
    let stdout = collect(child.stdout.take().unwrap());
    let stderr = collect(child.stderr.take().unwrap());
    let deadline = Instant::now() + limit;
    let status = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break status;
        }
        if Instant::now() > deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!("`vortex {}` did not end", args.join(" "));
        }
        std::thread::sleep(Duration::from_millis(5));
    };
    Output {
        status,
        stdout: stdout.join().unwrap(),
        stderr: stderr.join().unwrap(),
    }
}

#[test]
fn version_help_and_mistakes() {
    let out = run(&["--version"]);
    assert!(out.status.success());
    assert_eq!(
        text(&out.stdout).trim(),
        format!("vortex {}", env!("CARGO_PKG_VERSION"))
    );
    let out = run(&["help"]);
    assert!(out.status.success() && text(&out.stdout).contains("vortex serve --model <FILE>"));
    let out = run(&["serve", "--help"]);
    assert!(out.status.success() && text(&out.stdout).contains("--port <N>"));

    for (args, what) in [
        (vec![], "no command given"),
        (vec!["dance"], "no command `dance`"),
        (vec!["serve"], "`--model` is required"),
        (
            vec!["serve", "--model", "m.gguf", "--prot", "1"],
            "unknown option `--prot`",
        ),
        (
            vec!["bench", "--model", "/nowhere/m.gguf", "--backend", "cpu"],
            "no tokenizer at",
        ),
    ] {
        let out = run(&args);
        assert_eq!(out.status.code(), Some(2), "{args:?}");
        assert!(out.stdout.is_empty(), "{args:?}");
        let err = text(&out.stderr);
        assert!(
            err.starts_with("vortex: ") && err.contains(what),
            "{args:?}: {err}"
        );
    }
}

#[test]
fn bench_on_a_tiny_model() {
    let model = support::model_on_disk(1024);
    let dir = tempfile::tempdir().unwrap();
    let bench = |extra: &[&str]| -> Value {
        let mut args = vec![
            "bench",
            "--model",
            model.path.to_str().unwrap(),
            "--backend",
            "cpu",
            "--context",
            "768",
            "--kv-memory-mb",
            "4",
            "--kv-dir",
            dir.path().to_str().unwrap(),
            "--kv-file-mb",
            "4",
            "--kv-io",
            "threads",
            "--requests",
            "6",
            "--concurrency",
            "3",
            "--max-tokens",
            "24",
            "--system-tokens",
            "400",
            "--json",
            "--log-level",
            "warn",
        ];
        args.extend_from_slice(extra);
        let out = run(&args);
        assert!(
            out.status.success(),
            "{}\n{}",
            text(&out.stdout),
            text(&out.stderr)
        );
        serde_json::from_slice(&out.stdout).expect("JSON on standard output")
    };
    let plain = bench(&[]);
    assert_eq!(plain["backend"], "cpu");
    assert_eq!(
        (&plain["requests"], &plain["concurrency"]),
        (&json!(6), &json!(3))
    );
    assert_eq!(plain["clean_shutdown"], true);
    assert_eq!(plain["finish"]["failed"], 0);
    let generated = plain["generated_tokens"].as_u64().unwrap();
    assert!((6..=6 * 24).contains(&generated), "{plain}");
    let system = plain["system_prompt_tokens"].as_u64().unwrap();
    assert!((400..460).contains(&system), "{plain}");
    // Five of six requests found the shared prompt in the cache, whole blocks of it.
    let cached = plain["cached_prompt_tokens"].as_u64().unwrap();
    assert!(cached >= 5 * (system / 16 * 16), "{plain}");
    assert!(cached < 6 * system, "{plain}");
    let rate = plain["prefix_hit_rate"].as_f64().unwrap();
    assert!(rate > 0.7 && rate < 5.5 / 6.0, "{plain}");
    assert!(plain["time_to_first_token_ms"]["p50"].as_f64().unwrap() > 0.0);
    assert!(plain["generated_tokens_per_second"].as_f64().unwrap() > 0.0);
    assert_eq!(plain["drafted_tokens"], 0);

    // The same run again gives the same output, and so does one with speculation.
    assert_eq!(bench(&[])["output_digest"], plain["output_digest"]);
    let speculating = bench(&["--speculate"]);
    assert_eq!(speculating["speculation"], true);
    assert_eq!(speculating["output_digest"], plain["output_digest"]);
    assert_eq!(speculating["generated_tokens"], plain["generated_tokens"]);
    // Sampling with another seed gives another.
    let sampled = bench(&["--temperature", "1", "--seed", "7"]);
    assert_ne!(sampled["output_digest"], plain["output_digest"]);
    assert_eq!(
        std::fs::read_dir(dir.path()).unwrap().count(),
        0,
        "cache files are gone"
    );

    // For people: the same numbers as text.
    let out = run(&[
        "bench",
        "--model",
        model.path.to_str().unwrap(),
        "--backend",
        "cpu",
        "--context",
        "256",
        "--kv-memory-mb",
        "4",
        "--requests",
        "2",
        "--max-tokens",
        "8",
        "--log-level",
        "warn",
    ]);
    let printed = text(&out.stdout);
    assert!(out.status.success(), "{printed}\n{}", text(&out.stderr));
    for part in [
        "backend:  cpu",
        "2 requests, 2 at once",
        "tokens/s",
        "first token: median",
        "shutdown:    clean",
    ] {
        assert!(printed.contains(part), "no `{part}` in\n{printed}");
    }

    // A workload that cannot fit is refused before anything is timed.
    let out = run(&[
        "bench",
        "--model",
        model.path.to_str().unwrap(),
        "--backend",
        "cpu",
        "--context",
        "256",
        "--kv-memory-mb",
        "4",
        "--system-tokens",
        "400",
    ]);
    assert_eq!(out.status.code(), Some(2));
    assert!(
        text(&out.stderr).contains("more than the context of 256"),
        "{}",
        text(&out.stderr)
    );
}

struct Server {
    child: Child,
    addr: SocketAddr,
    stderr: Option<std::thread::JoinHandle<String>>,
}

impl Server {
    fn start(args: &[&str]) -> Server {
        let mut child = vortex()
            .args(args)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("start vortex serve");
        let mut stderr = child.stderr.take().unwrap();
        let stderr = std::thread::spawn(move || {
            let mut all = String::new();
            let _ = stderr.read_to_string(&mut all);
            all
        });
        let mut line = String::new();
        BufReader::new(child.stdout.take().unwrap())
            .read_line(&mut line)
            .unwrap();
        let addr = line
            .trim()
            .strip_prefix("listening on http://")
            .unwrap_or_else(|| panic!("unexpected first line `{line}`"))
            .parse()
            .unwrap();
        Server {
            child,
            addr,
            stderr: Some(stderr),
        }
    }

    /// Sends SIGTERM and waits. Returns the exit code and what was written to standard error.
    #[cfg(unix)]
    fn terminate(mut self) -> (Option<i32>, String) {
        let pid = self.child.id().to_string();
        assert!(
            Command::new("kill")
                .args(["-TERM", &pid])
                .status()
                .unwrap()
                .success()
        );
        let deadline = Instant::now() + Duration::from_secs(30);
        let status = loop {
            if let Some(status) = self.child.try_wait().unwrap() {
                break status;
            }
            assert!(Instant::now() < deadline, "vortex serve did not stop");
            std::thread::sleep(Duration::from_millis(10));
        };
        (status.code(), self.stderr.take().unwrap().join().unwrap())
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        // Only if a test failed before `terminate`: this process's own child.
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[cfg(unix)]
#[test]
fn serve_answers_and_stops_on_sigterm() {
    let model = support::model_on_disk(5000);
    let dir = tempfile::tempdir().unwrap();
    let server = Server::start(&[
        "serve",
        "--model",
        model.path.to_str().unwrap(),
        "--backend",
        "cpu",
        "--port",
        "0",
        "--context",
        "4608",
        "--kv-memory-mb",
        "4",
        "--kv-dir",
        dir.path().to_str().unwrap(),
        "--kv-file-mb",
        "4",
        "--kv-io",
        "threads",
        "--model-id",
        "tiny-model",
        "--log-level",
        "warn",
    ]);
    assert!(server.addr.ip().is_loopback());
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);

    let health = support::request(server.addr, "GET", "/health", None);
    assert_eq!(health.status, 200);
    let models = support::request(server.addr, "GET", "/v1/models", None).json();
    assert_eq!(models["data"][0]["id"], "tiny-model");
    let body = json!({
        "messages": [{"role": "user", "content": "Hello"}], "max_tokens": 12, "stream": true,
        "temperature": 0,
    });
    let chat = |body: &Value| {
        support::request(
            server.addr,
            "POST",
            "/v1/chat/completions",
            Some(&body.to_string()),
        )
    };
    let (streamed, finish, done) = chat(&body).stream_text();
    assert!(done && finish.is_some());
    let mut whole = body.clone();
    whole["stream"] = json!(false);
    let reply = chat(&whole).json();
    assert_eq!(reply["model"], "tiny-model");
    assert_eq!(reply["choices"][0]["message"]["content"], streamed.as_str());
    let metrics = support::request(server.addr, "GET", "/metrics", None).body;
    assert!(
        metrics.contains("vortex_chat_requests_total{outcome=\"ok\"} 2\n"),
        "{metrics}"
    );

    // A request still running when the signal comes is ended, not waited for.
    let addr = server.addr;
    let long = std::thread::spawn(move || {
        let body = json!({
            "messages": [{"role": "user", "content": "Go on"}], "stream": true,
            "max_tokens": support::LONG_REPLY, "temperature": 0,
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
        let page = support::request(addr, "GET", "/metrics", None).body;
        if page.contains("vortex_requests_live 1\n") {
            break;
        }
        assert!(Instant::now() < deadline, "{page}");
        std::thread::sleep(Duration::from_millis(5));
    }
    let (code, stderr) = server.terminate();
    assert_eq!(code, Some(0), "{stderr}");
    assert!(stderr.contains("backend:  cpu"), "{stderr}");
    assert!(
        stderr.contains("stopped cleanly: 2 requests completed"),
        "{stderr}"
    );
    let cut = long.join().unwrap();
    assert!(
        !cut.stream_text().2,
        "the stream ended without [DONE]: {}",
        cut.body
    );
    assert_eq!(
        std::fs::read_dir(dir.path()).unwrap().count(),
        0,
        "the cache file is gone"
    );
    assert!(std::net::TcpStream::connect(addr).is_err());
}

#[test]
fn serve_refuses_what_it_cannot_do() {
    let model = support::model_on_disk(256);
    let path = model.path.to_str().unwrap();
    // A port that is taken.
    let taken = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = taken.local_addr().unwrap().port().to_string();
    for (args, what) in [
        (
            vec!["--context", "128", "--port", &port],
            "cannot listen on 127.0.0.1",
        ),
        (vec!["--context", "4096"], "at most 256 positions"),
        (
            vec!["--context", "128", "--host", "localhost"],
            "not an IP address",
        ),
        (
            vec!["--context", "128", "--chat-template", "alpaca"],
            "no chat template `alpaca`",
        ),
    ] {
        let mut all = vec![
            "serve",
            "--model",
            path,
            "--backend",
            "cpu",
            "--kv-memory-mb",
            "4",
        ];
        all.extend(args);
        // A refusal comes at once; a server that started instead is not left running for long.
        let out = run_within(&all, Duration::from_secs(20));
        assert_eq!(out.status.code(), Some(2), "{all:?}: {}", text(&out.stderr));
        assert!(
            text(&out.stderr).contains(what),
            "{all:?}: {}",
            text(&out.stderr)
        );
    }
}

/// A GGUF file written by hand: metadata and F32 tensors, laid out as llama.cpp does.
#[derive(Default)]
struct Gguf {
    kvs: Vec<u8>,
    n_kv: u64,
    tensors: Vec<(String, Vec<u64>, Vec<u8>)>,
}

impl Gguf {
    fn key(&mut self, key: &str, ty: u32) {
        self.kvs
            .extend_from_slice(&(key.len() as u64).to_le_bytes());
        self.kvs.extend_from_slice(key.as_bytes());
        self.kvs.extend_from_slice(&ty.to_le_bytes());
        self.n_kv += 1;
    }
    fn u32(mut self, key: &str, v: u32) -> Self {
        self.key(key, 4);
        self.kvs.extend_from_slice(&v.to_le_bytes());
        self
    }
    fn f32(mut self, key: &str, v: f32) -> Self {
        self.key(key, 6);
        self.kvs.extend_from_slice(&v.to_le_bytes());
        self
    }
    fn str(mut self, key: &str, v: &str) -> Self {
        self.key(key, 8);
        self.kvs.extend_from_slice(&(v.len() as u64).to_le_bytes());
        self.kvs.extend_from_slice(v.as_bytes());
        self
    }
    fn u64s(mut self, key: &str, v: &[u64]) -> Self {
        self.key(key, 9);
        self.kvs.extend_from_slice(&10u32.to_le_bytes());
        self.kvs.extend_from_slice(&(v.len() as u64).to_le_bytes());
        for x in v {
            self.kvs.extend_from_slice(&x.to_le_bytes());
        }
        self
    }
    fn bools(mut self, key: &str, v: &[bool]) -> Self {
        self.key(key, 9);
        self.kvs.extend_from_slice(&7u32.to_le_bytes());
        self.kvs.extend_from_slice(&(v.len() as u64).to_le_bytes());
        self.kvs.extend(v.iter().map(|&b| u8::from(b)));
        self
    }
    /// An F32 tensor with its shape outermost dimension first.
    fn tensor(mut self, name: &str, shape: &[u64]) -> Self {
        let n: u64 = shape.iter().product();
        self.tensors
            .push((name.to_owned(), shape.to_vec(), vec![0; n as usize * 4]));
        self
    }
    fn build(&self) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&self.n_kv.to_le_bytes());
        out.extend_from_slice(&self.kvs);
        let mut offset = 0u64;
        for (name, shape, data) in &self.tensors {
            out.extend_from_slice(&(name.len() as u64).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&(shape.len() as u32).to_le_bytes());
            for d in shape.iter().rev() {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&offset.to_le_bytes());
            offset = (offset + data.len() as u64).next_multiple_of(32);
        }
        out.resize(out.len().next_multiple_of(32), 0);
        for (_, _, data) in &self.tensors {
            out.extend_from_slice(data);
            out.resize(out.len().next_multiple_of(32), 0);
        }
        out
    }
}

/// The metadata of a small Qwen4 model, split over two files like the real 35B one: 5 layers
/// (linear, linear with PLE, linear, attention, then the next-token-prediction block).
fn tiny_qwen4_set(dir: &std::path::Path) -> std::path::PathBuf {
    let mut g = Gguf::default()
        .str("general.architecture", "qwen4exp")
        .str("general.name", "Tiny-Qwen4");
    for (key, v) in [
        ("block_count", 5),
        ("nextn_predict_layers", 1),
        ("context_length", 4096),
        ("embedding_length", 64),
        ("vocab_size", 300),
        ("attention.head_count", 4),
        ("attention.head_count_kv", 2),
        ("attention.key_length", 32),
        ("attention.value_length", 32),
        ("rope.dimension_count", 8),
        ("expert_count", 8),
        ("expert_used_count", 2),
        ("expert_feed_forward_length", 16),
        ("expert_shared_feed_forward_length", 16),
        ("ssm.conv_kernel", 4),
        ("ssm.state_size", 16),
        ("ssm.group_count", 2),
        ("ssm.time_step_rank", 4),
        ("ssm.inner_size", 64),
        ("hyper_connection.count", 4),
        ("hyper_connection.low_rank", 8),
        ("attention.indexer.head_count", 2),
        ("attention.indexer.key_length", 16),
        ("attention.indexer.top_k", 32),
        ("ple.ngram_size", 3),
        ("ple.heads_per_ngram", 2),
        ("ple.conv_kernel", 4),
        ("ple.eos_token_id", 299),
        ("embedding_length_per_layer_input", 8),
    ] {
        g = g.u32(&format!("qwen4exp.{key}"), v);
    }
    g = g
        .f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6)
        .f32("qwen4exp.rope.freq_base", 1e7)
        .u64s("qwen4exp.rope.dimension_sections", &[2, 1, 1, 0])
        .bools(
            "qwen4exp.attention.recurrent_layers",
            &[true, true, true, false, false],
        )
        .u64s("qwen4exp.attention.compress_ratios", &[0, 0, 0, 4, 4])
        .u64s("qwen4exp.ple.layers", &[1])
        .u64s("qwen4exp.ple.layer_multipliers", &[3, 5, 7])
        .u64s("qwen4exp.ple.head_offsets", &[0, 11, 24, 37])
        .u64s("qwen4exp.ple.head_vocab_sizes", &[11, 13, 13, 13])
        .u32("split.no", 0)
        .u32("split.count", 2)
        .u32("split.tensors.count", 2)
        .tensor("blk.0.ssm_norm.weight", &[16]);
    let part2 = Gguf::default()
        .u32("split.no", 1)
        .u32("split.count", 2)
        .tensor("per_layer_token_embd.weight", &[50, 8]);
    let first = dir.join("Tiny-Qwen4-00001-of-00002.gguf");
    std::fs::write(&first, g.build()).unwrap();
    std::fs::write(dir.join("Tiny-Qwen4-00002-of-00002.gguf"), part2.build()).unwrap();
    first
}

#[test]
fn inspect_a_model_it_runs() {
    let model = support::model_on_disk(1024);
    let out = run(&["inspect", "--model", model.path.to_str().unwrap()]);
    let stdout = text(&out.stdout);
    assert!(out.status.success(), "{}", text(&out.stderr));
    assert!(stdout.contains("architecture: qwen2"), "{stdout}");
    assert!(stdout.contains("configuration:\n  "), "{stdout}");
    assert!(stdout.ends_with("runs: yes\n"), "{stdout}");
    assert!(!stdout.contains("tensors:\n"), "{stdout}");
    let out = run(&[
        "inspect",
        "--model",
        model.path.to_str().unwrap(),
        "--tensors",
    ]);
    assert!(text(&out.stdout).contains("token_embd.weight"));
}

#[test]
fn inspect_a_split_qwen4_set() {
    let dir = tempfile::tempdir().unwrap();
    let first = tiny_qwen4_set(dir.path());
    let out = run(&["inspect", "--model", first.to_str().unwrap(), "--tensors"]);
    let stdout = text(&out.stdout);
    assert!(out.status.success(), "{}", text(&out.stderr));
    for want in [
        "file: a split set of 2 parts",
        "Tiny-Qwen4-00002-of-00002.gguf (0.0 GB, 1 tensor)",
        "architecture: qwen4exp (Tiny-Qwen4)",
        "4 trunk layers of width 64 (+1 next-token-prediction), vocabulary 300",
        "token mixers: 3 gated delta net, 1 full attention (layers 3)",
        "keys pooled by 4, top 32 cells",
        "experts: 8 of width 16, 2 per token",
        // One indexed trunk layer: (4 raw keys + 1 pooled) of 16 half floats per 4 tokens.
        "and 0.0 KiB of indexer keys",
        "n-gram embeddings (PLE) in layer 1: 4 heads of 8",
        "per_layer_token_embd.weight",
        "part 2 at byte ",
        // Split sets are run (stage 5); this one is a sketch without every tensor.
        "runs: no: invalid GGUF file: tensor `token_embd.weight` is missing",
    ] {
        assert!(stdout.contains(want), "no `{want}` in:\n{stdout}");
    }
    assert!(!stdout.contains("split GGUF set"), "{stdout}");

    // The second part alone is refused, naming the first.
    let second = dir.path().join("Tiny-Qwen4-00002-of-00002.gguf");
    let out = run(&["inspect", "--model", second.to_str().unwrap()]);
    assert_eq!(out.status.code(), Some(2));
    assert!(text(&out.stderr).contains("open the first part, Tiny-Qwen4-00001-of-00002.gguf"));

    // Without its second part, the set does not open.
    std::fs::remove_file(&second).unwrap();
    let out = run(&["inspect", "--model", first.to_str().unwrap()]);
    assert_eq!(out.status.code(), Some(2));
    assert!(text(&out.stderr).contains("part 2 of 2 of the split set is missing"));
}
