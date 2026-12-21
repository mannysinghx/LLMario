//! Shared by the server's tests: a tiny model and tokenizer on disk, a server on a real
//! loopback socket, and a small blocking HTTP/1.1 client.

#![allow(dead_code)] // each test binary uses a different part of this module

#[path = "../../../engine-scheduler/tests/rig/mod.rs"]
pub mod rig;

use engine_backend::ModelWeights;
use engine_core::{EngineConfig, ModelArch, Tokenizer};
use engine_scheduler::{
    BackendChoice, EngineInfo, IoEngineKind, LaunchOptions, Sampling, ShutdownReport,
};
use engine_server::template::{ChatMessage, ChatTemplate};
use engine_server::{AppState, ModelSetup};
use engine_weights::Dtype;
use rig::kit::{GgufExtras, TinyModel, TinySpec, write_gguf_with};
use rig::{RigOpts, Which};
use serde_json::Value;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::Arc;
use std::time::Duration;
use tempfile::TempDir;

pub const IM_START: u32 = 0;
pub const IM_END: u32 = 1;
pub const END_OF_TEXT: u32 = 2;
/// Three special tokens and one token per byte.
pub const VOCAB: u32 = 3 + 256;

/// The characters a byte-level tokenizer writes the 256 bytes as (GPT-2's table): printable
/// Latin-1 characters stand for themselves, the other 68 bytes for U+0100 onwards.
fn byte_alphabet() -> Vec<char> {
    let printable = |b: u32| (33..=126).contains(&b) || (161..=172).contains(&b) || b >= 174;
    let mut alphabet: Vec<char> = (0..256u32)
        .filter(|&b| printable(b))
        .map(|b| char::from_u32(b).unwrap())
        .collect();
    let others = 256 - alphabet.len() as u32;
    alphabet.extend((0..others).map(|n| char::from_u32(256 + n).unwrap()));
    alphabet.sort_unstable();
    assert_eq!(alphabet.len(), 256);
    alphabet
}

/// A byte-level tokenizer in the `tokenizer.json` format with ChatML's special tokens and no
/// merges: every byte of text is one token.
pub fn tokenizer_json() -> String {
    let mut vocab = serde_json::Map::new();
    let specials = ["<|im_start|>", "<|im_end|>", "<|endoftext|>"];
    for special in specials {
        vocab.insert(special.into(), vocab.len().into());
    }
    for c in byte_alphabet() {
        vocab.insert(c.to_string(), vocab.len().into());
    }
    assert_eq!(vocab.len() as u32, VOCAB);
    let added: Vec<Value> = specials
        .iter()
        .enumerate()
        .map(|(id, content)| {
            serde_json::json!({
                "id": id, "content": content, "single_word": false, "lstrip": false,
                "rstrip": false, "normalized": false, "special": true
            })
        })
        .collect();
    serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": {
            "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true,
            "use_regex": true
        },
        "post_processor": null,
        "decoder": {
            "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true,
            "use_regex": true
        },
        "model": {
            "type": "BPE", "dropout": null, "unk_token": null,
            "continuing_subword_prefix": null, "end_of_word_suffix": null,
            "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
            "vocab": vocab, "merges": []
        }
    })
    .to_string()
}

#[derive(Debug, Clone)]
pub struct ServerOpts {
    pub cfg: EngineConfig,
    pub backend: BackendChoice,
    /// Blocks of KV memory.
    pub tier0_blocks: u32,
    /// Blocks of cache file; 0 for none.
    pub file_blocks: u32,
    /// The longest sequence the model itself takes.
    pub max_positions: u32,
}

impl Default for ServerOpts {
    fn default() -> Self {
        ServerOpts {
            cfg: EngineConfig {
                max_context: 512,
                max_prefill_chunk: 64,
                max_batch_tokens: 128,
                max_batch_rows: 16,
                max_running: 8,
                admission_lookahead: 2,
                max_queued: 32,
                ..EngineConfig::default()
            },
            backend: BackendChoice::Cpu,
            tier0_blocks: 256,
            file_blocks: 256,
            max_positions: 1024,
        }
    }
}

/// Tokens in a reply that is meant to be still running when the test acts on it. Greedy, on a
/// server with [`ServerOpts::long_context`], it takes on the order of a second, a thousand
/// times a test's polling interval. A short reply is over in milliseconds, and a test that
/// counted on catching it in flight would be counting on a slow machine.
pub const LONG_REPLY: u32 = 4500;

impl ServerOpts {
    /// Room for a prompt and a reply of [`LONG_REPLY`] tokens.
    pub fn long_context() -> ServerOpts {
        ServerOpts {
            cfg: EngineConfig {
                max_context: 4608,
                ..ServerOpts::default().cfg
            },
            tier0_blocks: 512,
            max_positions: 5000,
            ..ServerOpts::default()
        }
    }
}

pub struct TestServer {
    pub addr: SocketAddr,
    pub state: Arc<AppState>,
    pub info: EngineInfo,
    pub opts: ServerOpts,
    pub weights: Arc<ModelWeights>,
    pub tokenizer: Tokenizer,
    stop: Option<tokio::sync::oneshot::Sender<()>>,
    thread: Option<std::thread::JoinHandle<Option<ShutdownReport>>>,
    model: TinyModel,
    kv_dir: TempDir,
}

/// A tiny ChatML model on disk with no tokenizer beside it: the GGUF carries the vocabulary
/// of [`tokenizer_json`] itself, as `tokenizer.ggml.*` (byte-level BPE, Qwen 2's split).
pub fn model_with_vocab(max_positions: u32) -> TinyModel {
    let spec = TinySpec {
        vocab: VOCAB,
        max_positions,
        ..TinySpec::small(ModelArch::Qwen25, Dtype::Q8_0)
    };
    let specials = ["<|im_start|>", "<|im_end|>", "<|endoftext|>"];
    let tokens: Vec<String> = specials
        .iter()
        .map(|s| (*s).to_owned())
        .chain(byte_alphabet().into_iter().map(String::from))
        .collect();
    let types: Vec<u32> = (0..tokens.len())
        .map(|i| if i < 3 { 3 } else { 1 })
        .collect();
    let extras = GgufExtras {
        string_meta: vec![
            (
                "tokenizer.chat_template".to_owned(),
                "{% for m in messages %}{{ '<|im_start|>' + m.role }}{% endfor %}".to_owned(),
            ),
            ("tokenizer.ggml.model".to_owned(), "gpt2".to_owned()),
            ("tokenizer.ggml.pre".to_owned(), "qwen2".to_owned()),
        ],
        u32_meta: vec![("tokenizer.ggml.eos_token_id".to_owned(), END_OF_TEXT)],
        string_arrays: vec![
            ("tokenizer.ggml.tokens".to_owned(), tokens),
            ("tokenizer.ggml.merges".to_owned(), Vec::new()),
        ],
        u32_arrays: vec![("tokenizer.ggml.token_type".to_owned(), types)],
        ..GgufExtras::default()
    };
    write_gguf_with(&spec, &extras)
}

/// A tiny ChatML model on disk, with its tokenizer beside it.
pub fn model_on_disk(max_positions: u32) -> TinyModel {
    let spec = TinySpec {
        vocab: VOCAB,
        max_positions,
        ..TinySpec::small(ModelArch::Qwen25, Dtype::Q8_0)
    };
    let extras = GgufExtras {
        string_meta: vec![(
            "tokenizer.chat_template".to_owned(),
            "{% for m in messages %}{{ '<|im_start|>' + m.role }}{% endfor %}".to_owned(),
        )],
        u32_meta: vec![("tokenizer.ggml.eos_token_id".to_owned(), END_OF_TEXT)],
        ..GgufExtras::default()
    };
    let model = write_gguf_with(&spec, &extras);
    std::fs::write(
        model.path.with_file_name("tokenizer.json"),
        tokenizer_json(),
    )
    .unwrap();
    model
}

impl TestServer {
    pub fn start(opts: ServerOpts) -> TestServer {
        let model = model_on_disk(opts.max_positions);
        let kv_dir = tempfile::tempdir().unwrap();
        let setup = ModelSetup {
            model: model.path.clone(),
            model_id: Some("tiny".to_owned()),
            ..ModelSetup::default()
        };
        let probe = engine_scheduler::launch(
            &model.path,
            &opts.cfg,
            &LaunchOptions {
                backend: BackendChoice::Cpu,
                kv_memory_bytes: Some(64 << 20),
                ..LaunchOptions::default()
            },
        )
        .unwrap();
        // Blocks are rounded up to 4 KiB slots.
        let slot = (probe.info.block_bytes as u64).next_multiple_of(4096);
        drop(probe);
        let launch = LaunchOptions {
            backend: opts.backend,
            kv_memory_bytes: Some(u64::from(opts.tier0_blocks) * slot),
            kv_host_bytes: 32 * slot,
            kv_dir: (opts.file_blocks > 0).then(|| kv_dir.path().to_owned()),
            kv_file_bytes: u64::from(opts.file_blocks) * slot,
            // The platform's own way is `io_uring` on Linux, which the CI container forbids.
            io_engine: IoEngineKind::ThreadPool,
            // Tests run many servers at once, each with its own engine: two threads each,
            // not one for every processor.
            cpu_threads: Some(2),
            ..LaunchOptions::default()
        };
        let (state, info) = engine_server::open(&setup, &opts.cfg, launch).unwrap();
        assert_eq!(info.tier0_blocks, opts.tier0_blocks);

        let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
        let (ready, bound) = std::sync::mpsc::channel();
        let serving = state.clone();
        let thread = std::thread::spawn(move || {
            let runtime = tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .enable_all()
                .build()
                .unwrap();
            runtime.block_on(async move {
                let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                ready.send(listener.local_addr().unwrap()).unwrap();
                let shutdown = async move {
                    let _ = stopped.await;
                };
                engine_server::run(listener, serving, shutdown)
                    .await
                    .unwrap()
            })
        });
        let addr = bound.recv_timeout(Duration::from_secs(30)).unwrap();
        let weights = Arc::new(ModelWeights::open(&model.path).unwrap());
        let tokenizer = Tokenizer::from_bytes(tokenizer_json().as_bytes()).unwrap();
        TestServer {
            addr,
            state,
            info,
            opts,
            weights,
            tokenizer,
            stop: Some(stop),
            thread: Some(thread),
            model,
            kv_dir,
        }
    }

    /// Asks the server to stop and waits for it. Returns the engine's report.
    pub fn shutdown(&mut self) -> ShutdownReport {
        self.stop.take().expect("shut down once").send(()).unwrap();
        self.thread
            .take()
            .unwrap()
            .join()
            .expect("the server thread")
            .expect("the engine's shutdown report")
    }

    /// Files left in the cache directory.
    pub fn cache_files(&self) -> Vec<String> {
        std::fs::read_dir(self.kv_dir.path())
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect()
    }

    pub fn get(&self, path: &str) -> HttpResponse {
        request(self.addr, "GET", path, None)
    }

    pub fn post(&self, path: &str, body: &Value) -> HttpResponse {
        request(self.addr, "POST", path, Some(&body.to_string()))
    }

    pub fn chat(&self, body: &Value) -> HttpResponse {
        self.post("/v1/chat/completions", body)
    }

    /// The prompt's tokens, as the server makes them.
    pub fn prompt_tokens(&self, messages: &[(&str, &str)]) -> Vec<u32> {
        let messages: Vec<ChatMessage> = messages
            .iter()
            .map(|(role, content)| ChatMessage {
                role: (*role).to_owned(),
                content: (*content).to_owned(),
            })
            .collect();
        let text = ChatTemplate::ChatMl.render(&messages);
        self.tokenizer.encode(&text, false).unwrap()
    }

    /// What the model produces for `prompt` with no server, scheduler or cache in between: a
    /// fresh backend of the server's kind fed the prompt and then one token per batch. Returns
    /// the tokens and whether they ended with an end-of-sequence token.
    pub fn reference(
        &self,
        prompt: &[u32],
        max_tokens: u32,
        sampling: Sampling,
    ) -> (Vec<u32>, bool) {
        let backend = match self.info.backend {
            "cpu" => Which::Cpu,
            #[cfg(target_os = "macos")]
            "metal" => Which::Metal,
            "vulkan" => Which::Vulkan,
            other => panic!("no reference for the {other} backend"),
        };
        let opts = RigOpts {
            backend,
            cfg: self.opts.cfg.clone(),
            eos: self.info.eos.clone(),
            kv_dtype: self.info.kv_dtype,
            ..RigOpts::default()
        };
        let (tokens, reason) = rig::reference(&self.weights, &opts, prompt, max_tokens, sampling);
        (tokens, reason == engine_scheduler::FinishReason::Stop)
    }

    pub fn decode(&self, tokens: &[u32]) -> String {
        self.tokenizer.decode(tokens, true).unwrap()
    }
}

impl Drop for TestServer {
    fn drop(&mut self) {
        if let Some(stop) = self.stop.take() {
            let _ = stop.send(());
        }
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

#[derive(Debug, Clone)]
pub struct HttpResponse {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: String,
}

impl HttpResponse {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(n, _)| n.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    pub fn json(&self) -> Value {
        serde_json::from_str(&self.body).unwrap_or_else(|e| panic!("not JSON ({e}): {}", self.body))
    }

    /// The `data:` payloads of a server-sent-event body, in order.
    pub fn events(&self) -> Vec<String> {
        sse_payloads(&self.body)
    }

    /// For a streamed chat reply: the text, the finish reason, and whether `[DONE]` ended it.
    pub fn stream_text(&self) -> (String, Option<String>, bool) {
        let events = self.events();
        let done = events.last().is_some_and(|e| e == "[DONE]");
        let mut text = String::new();
        let mut finish = None;
        for event in events.iter().filter(|e| *e != "[DONE]") {
            let value: Value = serde_json::from_str(event).unwrap();
            for choice in value["choices"].as_array().into_iter().flatten() {
                if let Some(piece) = choice["delta"]["content"].as_str() {
                    text.push_str(piece);
                }
                if let Some(reason) = choice["finish_reason"].as_str() {
                    finish = Some(reason.to_owned());
                }
            }
        }
        (text, finish, done)
    }
}

pub fn sse_payloads(body: &str) -> Vec<String> {
    body.split("\n\n")
        .filter_map(|event| {
            let data: Vec<&str> = event
                .lines()
                .filter_map(|line| line.strip_prefix("data:"))
                .map(|rest| rest.strip_prefix(' ').unwrap_or(rest))
                .collect();
            (!data.is_empty()).then(|| data.join("\n"))
        })
        .collect()
}

fn dechunk(mut body: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        let line_end = body
            .windows(2)
            .position(|w| w == b"\r\n")
            .expect("a chunk size line");
        let size_text = std::str::from_utf8(&body[..line_end]).unwrap();
        let size = usize::from_str_radix(size_text.split(';').next().unwrap().trim(), 16).unwrap();
        body = &body[line_end + 2..];
        if size == 0 {
            return out;
        }
        out.extend_from_slice(&body[..size]);
        body = &body[size + 2..];
    }
}

pub fn parse_response(raw: &[u8]) -> HttpResponse {
    let head_end = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .unwrap_or_else(|| panic!("no header end in {:?}", String::from_utf8_lossy(raw)));
    let head = std::str::from_utf8(&raw[..head_end]).unwrap();
    let mut lines = head.split("\r\n");
    let status_line = lines.next().unwrap();
    let status = status_line.split(' ').nth(1).unwrap().parse().unwrap();
    let headers: Vec<(String, String)> = lines
        .filter_map(|line| line.split_once(':'))
        .map(|(n, v)| (n.trim().to_owned(), v.trim().to_owned()))
        .collect();
    let chunked = headers
        .iter()
        .any(|(n, v)| n.eq_ignore_ascii_case("transfer-encoding") && v.contains("chunked"));
    let body = &raw[head_end + 4..];
    let body = if chunked {
        dechunk(body)
    } else {
        body.to_vec()
    };
    HttpResponse {
        status,
        headers,
        body: String::from_utf8(body).expect("a UTF-8 body"),
    }
}

pub fn send(addr: SocketAddr, method: &str, path: &str, body: Option<&str>) -> TcpStream {
    let mut stream = TcpStream::connect(addr).expect("connect to the server");
    stream
        .set_read_timeout(Some(Duration::from_secs(300)))
        .unwrap();
    let body = body.unwrap_or("");
    let head = format!(
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\
         Content-Type: application/json\r\nContent-Length: {}\r\n\r\n",
        body.len()
    );
    stream.write_all(head.as_bytes()).unwrap();
    stream.write_all(body.as_bytes()).unwrap();
    stream
}

/// One request on its own connection; the whole response is read.
pub fn request(addr: SocketAddr, method: &str, path: &str, body: Option<&str>) -> HttpResponse {
    let mut stream = send(addr, method, path, body);
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).expect("read the response");
    parse_response(&raw)
}
