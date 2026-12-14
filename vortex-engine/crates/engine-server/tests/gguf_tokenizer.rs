//! The tokenizer built from a GGUF file's vocabulary (`Tokenizer::from_gguf`) against the two
//! references it must agree with, on a fixed set of texts. Ignored by default: both need files
//! from outside the repository.
//!
//! ```text
//! # Against a model's own tokenizer.json (Qwen2.5-0.5B: its GGUF and its tokenizer.json):
//! VORTEX_TEST_MODEL=<model.gguf> VORTEX_TEST_TOKENIZER=<tokenizer.json> \
//!     cargo test -p engine-server --test gguf_tokenizer -- --ignored --nocapture
//!
//! # Against llama.cpp, on any number of GGUF files (it reads their vocabularies only):
//! VORTEX_LLAMA_TOKENIZE=<llama.cpp>/build/bin/llama-tokenize \
//! VORTEX_GGUF_VOCABS=<a.gguf>:<b.gguf> \
//!     cargo test -p engine-server --test gguf_tokenizer -- --ignored --nocapture
//! ```

use engine_core::Tokenizer;
use engine_weights::GgufFile;
use std::path::Path;
use std::process::Command;

/// Texts that exercise every part of the split patterns and the special tokens.
const TEXTS: &[&str] = &[
    "Hello, world! This is a test.",
    "fn main() {\n    let x: Vec<u32> = (0..10).map(|i| i * 2).collect();\n    println!(\"{x:?}\");\n}\n",
    "def f(a, b):\n\treturn a ** b  # power\n\n\nprint(f(2, 10))",
    "I'm sure you'll see they've DON'T WON'T it's I'D",
    "12345 3.14159 1,000,000 0x1F 2026-12-14",
    "中文测试：你好，世界！日本語のテキスト。한국어 텍스트.",
    "Emoji: 🙂👍🏽🇮🇳 👨‍👩‍👧 ❤️",
    "Hindi: नमस्ते दुनिया। Arabic: مرحبا بالعالم. Thai: สวัสดีครับ",
    "   leading spaces, trailing spaces   \n\n\n  \r\n\tmixed\t \n",
    "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>",
    "<tool_call>{\"name\": \"f\"}</tool_call> <|endoftext|>",
    "a",
    "",
    "Mixed: naïve café résumé Ångström façade",
    // Words that are tokens of Qwen 4's vocabulary which its merges do not make: Qwen 4 takes
    // them whole (llama.cpp's `ignore_merges`), Qwen 2 spells them out.
    "Selanjutnya, terdapat Kaffee di Negeri ini; dikkat obchod derrota.",
];

/// Texts that are not in Unicode's composed form (NFC). A `tokenizer.json` of Qwen normalises
/// to NFC first and llama.cpp does not, so these are compared with llama.cpp only.
const UNNORMALISED: &[&str] = &["Decomposed: e\u{301}te\u{301} n\u{303}o"];

fn from_gguf(path: &Path) -> Tokenizer {
    let file = GgufFile::open(path).expect("open the GGUF file");
    Tokenizer::from_gguf(&file).expect("build the tokenizer from its vocabulary")
}

#[test]
#[ignore = "needs VORTEX_TEST_MODEL=<model.gguf> and VORTEX_TEST_TOKENIZER=<tokenizer.json>"]
fn a_gguf_vocabulary_tokenizes_as_the_models_tokenizer_json() {
    let model = std::env::var("VORTEX_TEST_MODEL").expect("set VORTEX_TEST_MODEL");
    let json = std::env::var("VORTEX_TEST_TOKENIZER").expect("set VORTEX_TEST_TOKENIZER");
    let ours = from_gguf(Path::new(&model));
    let theirs = Tokenizer::from_file(Path::new(&json)).unwrap();
    let mut tokens = 0;
    for text in TEXTS {
        let want = theirs.encode(text, false).unwrap();
        let got = ours.encode(text, false).unwrap();
        assert_eq!(got, want, "{text:?}");
        assert_eq!(ours.decode(&got, false).unwrap(), *text);
        tokens += got.len();
    }
    println!(
        "{} texts, {tokens} tokens: the same ids as {json}",
        TEXTS.len()
    );
}

/// llama.cpp's ids for `text`: `llama-tokenize --ids`, which prints a list such as `[1, 2]`.
fn llama_tokenize(tool: &str, model: &Path, text: &str) -> Vec<u32> {
    let out = Command::new(tool)
        .arg("-m")
        .arg(model)
        .args(["--ids", "--log-disable", "--no-bos", "-p", text])
        .output()
        .expect("run llama-tokenize");
    assert!(
        out.status.success(),
        "llama-tokenize: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).unwrap();
    let list = stdout
        .lines()
        .rev()
        .find(|l| l.starts_with('['))
        .unwrap_or_else(|| panic!("no id list in {stdout:?}"));
    list.trim_matches(|c| c == '[' || c == ']')
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.parse().unwrap())
        .collect()
}

#[test]
#[ignore = "needs VORTEX_LLAMA_TOKENIZE=<llama-tokenize> and VORTEX_GGUF_VOCABS=<a.gguf>:<b.gguf>"]
fn a_gguf_vocabulary_tokenizes_as_llama_cpp() {
    let tool = std::env::var("VORTEX_LLAMA_TOKENIZE").expect("set VORTEX_LLAMA_TOKENIZE");
    let models = std::env::var("VORTEX_GGUF_VOCABS").expect("set VORTEX_GGUF_VOCABS");
    for model in models.split(':').map(Path::new) {
        let ours = from_gguf(model);
        let mut tokens = 0;
        for text in TEXTS.iter().chain(UNNORMALISED).filter(|t| !t.is_empty()) {
            let want = llama_tokenize(&tool, model, text);
            let got = ours.encode(text, false).unwrap();
            assert_eq!(got, want, "{}: {text:?}", model.display());
            tokens += got.len();
        }
        println!(
            "{}: {tokens} tokens, the same ids as llama.cpp",
            model.display()
        );
    }
}

/// The real Qwen4 file's own template is recognised as the built-in Qwen4 format, not as plain
/// ChatML (whose markers it also contains).
#[test]
#[ignore = "needs VORTEX_QWEN4_MODEL=<the first file of the Qwen4 set>"]
fn the_real_qwen4_template_is_recognised() {
    use engine_server::template::ChatTemplate;
    let model = std::env::var("VORTEX_QWEN4_MODEL").expect("set VORTEX_QWEN4_MODEL");
    let text = engine_server::model_template_text(Path::new(&model))
        .unwrap()
        .expect("the file carries a template");
    assert!(text.contains("<|im_start|>"));
    assert_eq!(
        ChatTemplate::choose(None, Some(&text)).unwrap(),
        ChatTemplate::Qwen4
    );
    println!("{} bytes of template: qwen4", text.len());
}
