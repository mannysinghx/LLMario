//! A thin wrapper around the Hugging Face `tokenizers` crate.
//!
//! The wrapper exists so that the rest of the engine sees engine types only: token ids are `u32`,
//! errors are [`EngineError`], and the five generic parameters of the library's tokenizer never
//! appear in an engine signature.
//!
//! A tokenizer comes from a `tokenizer.json` file, or from the vocabulary a GGUF file carries
//! ([`Tokenizer::from_gguf`]), which most GGUF downloads have instead of a `tokenizer.json`.
//! The GGUF route follows llama.cpp b13132 (`src/llama-vocab.cpp`), which is what such files
//! are made for: a byte-level BPE over the file's tokens and merges, after a split by the
//! pattern its pre-tokenizer name stands for. Only the names in [`GGUF_PRE_TOKENIZERS`] are
//! known; any other is refused by name, as is a vocabulary that is not byte-level BPE
//! (`tokenizer.ggml.model` other than `gpt2`, such as SentencePiece's `llama`).
//!
//! Tokenization runs on the control plane (request intake and response streaming), never inside
//! the execution plane's per-token loop, so the allocations the library makes here do not touch
//! invariant 1 of `CLAUDE.md`.

use crate::arch::GgufMetadata;
use crate::error::{EngineError, Result};
use std::path::Path;
use tokenizers::decoders::DecoderWrapper;
use tokenizers::models::ModelWrapper;
use tokenizers::normalizers::NormalizerWrapper;
use tokenizers::pre_tokenizers::PreTokenizerWrapper;
use tokenizers::processors::PostProcessorWrapper;

fn tok_err(e: tokenizers::Error) -> EngineError {
    EngineError::Tokenizer(e.to_string())
}

/// The split pattern of Qwen 2 (and Qwen 2.5), as its `tokenizer.json` has it. llama.cpp keeps
/// the same pattern with the case-insensitive group spelled out, because its own regex engine
/// lacks `(?i:)`; this one (`fancy-regex`) has it.
const QWEN2_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// The split pattern of Qwen 3.5 and Qwen 4: Qwen 2's, with combining marks (`\p{M}`) kept in
/// words (llama.cpp's `LLAMA_VOCAB_PRE_TYPE_QWEN35`).
const QWEN35_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// The pre-tokenizer names (`tokenizer.ggml.pre`) a GGUF vocabulary may have: the split pattern
/// each stands for, and whether a word that is itself a token is taken whole, before any merge
/// (llama.cpp's `ignore_merges`). As llama.cpp b13132 maps them.
pub const GGUF_PRE_TOKENIZERS: [(&str, &str, bool); 4] = [
    (
        "kimi-k2",
        r"\p{Han}+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        false,
    ),
    ("qwen2", QWEN2_PATTERN, false),
    ("qwen35", QWEN35_PATTERN, false),
    ("qwen4", QWEN35_PATTERN, true),
];

/// `tokenizer.ggml.token_type` of a control token (such as `<|im_start|>`): matched in text
/// as a whole, and left out of decoded text when special tokens are skipped.
const TOKEN_CONTROL: u64 = 3;
/// `tokenizer.ggml.token_type` of a user-defined token (such as `<tool_call>`): matched in
/// text as a whole, and kept in decoded text.
const TOKEN_USER_DEFINED: u64 = 4;

/// A tokenizer loaded from a `tokenizer.json` file (BPE, SentencePiece/Unigram, WordPiece), or
/// built from a GGUF file's vocabulary.
pub struct Tokenizer {
    inner: tokenizers::Tokenizer,
    /// A GGUF vocabulary's beginning-of-sequence token, put first when special tokens are
    /// added (`tokenizer.ggml.add_bos_token`). A `tokenizer.json` does this with its own
    /// post-processor instead.
    bos: Option<u32>,
}

impl Tokenizer {
    /// Loads a `tokenizer.json` file.
    pub fn from_file(path: &Path) -> Result<Tokenizer> {
        let bytes = std::fs::read(path).map_err(|e| EngineError::io("read", path, e))?;
        Tokenizer::from_bytes(&bytes)
    }

    /// Parses the contents of a `tokenizer.json` file.
    pub fn from_bytes(json: &[u8]) -> Result<Tokenizer> {
        let inner = tokenizers::Tokenizer::from_bytes(json).map_err(tok_err)?;
        Ok(Tokenizer { inner, bos: None })
    }

    /// Builds the tokenizer a GGUF file's vocabulary describes (`tokenizer.ggml.*`). See the
    /// module documentation for what is supported.
    pub fn from_gguf<M: GgufMetadata + ?Sized>(meta: &M) -> Result<Tokenizer> {
        use tokenizers::models::bpe::BPE;
        use tokenizers::pre_tokenizers::byte_level::ByteLevel;
        use tokenizers::pre_tokenizers::sequence::Sequence;
        use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
        use tokenizers::{AddedToken, SplitDelimiterBehavior};

        let bad = |what: String| EngineError::Tokenizer(format!("the GGUF vocabulary: {what}"));
        match meta.meta_str("tokenizer.ggml.model") {
            Some("gpt2") => {}
            Some(other) => {
                return Err(bad(format!(
                    "`tokenizer.ggml.model` is `{other}`; only byte-level BPE (`gpt2`) is \
                     built from a GGUF file. Name a tokenizer.json instead"
                )));
            }
            None => return Err(bad("there is no `tokenizer.ggml.model`".to_owned())),
        }
        let pre = meta.meta_str("tokenizer.ggml.pre").unwrap_or("default");
        let Some(&(_, pattern, ignore_merges)) =
            GGUF_PRE_TOKENIZERS.iter().find(|(name, _, _)| *name == pre)
        else {
            let known: Vec<&str> = GGUF_PRE_TOKENIZERS.iter().map(|p| p.0).collect();
            return Err(bad(format!(
                "the pre-tokenizer `{pre}` is not one the engine knows ({}). Name a \
                 tokenizer.json instead",
                known.join(", ")
            )));
        };
        let tokens = meta
            .meta_str_array("tokenizer.ggml.tokens")
            .ok_or_else(|| bad("`tokenizer.ggml.tokens` is missing".to_owned()))?;
        let merges = meta
            .meta_str_array("tokenizer.ggml.merges")
            .ok_or_else(|| bad("`tokenizer.ggml.merges` is missing".to_owned()))?;
        let types = meta
            .meta_u64_array("tokenizer.ggml.token_type")
            .unwrap_or_default();
        if !types.is_empty() && types.len() != tokens.len() {
            return Err(bad(format!(
                "{} token types for {} tokens",
                types.len(),
                tokens.len()
            )));
        }
        let mut vocab = tokenizers::models::bpe::Vocab::default();
        vocab.reserve(tokens.len());
        for (id, &token) in tokens.iter().enumerate() {
            let id = u32::try_from(id).map_err(|_| bad("too many tokens".to_owned()))?;
            // A repeated token keeps its first id, as llama.cpp's text-to-token map does.
            vocab.entry(token.to_owned()).or_insert(id);
        }
        let merges = merges
            .iter()
            .map(|m| {
                m.split_once(' ')
                    .map(|(a, b)| (a.to_owned(), b.to_owned()))
                    .ok_or_else(|| bad(format!("the merge `{m}` is not two tokens")))
            })
            .collect::<Result<Vec<_>>>()?;
        let bpe = BPE::builder()
            .vocab_and_merges(vocab, merges)
            .ignore_merges(ignore_merges)
            .build()
            .map_err(tok_err)?;
        let mut inner = tokenizers::Tokenizer::new(bpe);
        let split = Split::new(
            SplitPattern::Regex(pattern.to_owned()),
            SplitDelimiterBehavior::Isolated,
            false,
        )
        .map_err(tok_err)?;
        inner.with_pre_tokenizer(Some(Sequence::new(vec![
            split.into(),
            ByteLevel::new(false, false, false).into(),
        ])));
        inner.with_decoder(Some(ByteLevel::new(false, false, false)));
        let mut control = Vec::new();
        let mut user = Vec::new();
        for (&token, &kind) in tokens.iter().zip(&types) {
            match kind {
                TOKEN_CONTROL => control.push(AddedToken::from(token, true).normalized(false)),
                TOKEN_USER_DEFINED => user.push(AddedToken::from(token, false).normalized(false)),
                _ => {}
            }
        }
        inner.add_special_tokens(control).map_err(tok_err)?;
        inner.add_tokens(user).map_err(tok_err)?;
        let bos = if meta.meta_bool("tokenizer.ggml.add_bos_token") == Some(true) {
            let id = meta
                .meta_u64("tokenizer.ggml.bos_token_id")
                .ok_or_else(|| {
                    bad("`add_bos_token` is set and there is no `bos_token_id`".to_owned())
                })?;
            Some(u32::try_from(id).map_err(|_| bad(format!("bos_token_id {id}")))?)
        } else {
            None
        };
        Ok(Tokenizer { inner, bos })
    }

    /// Number of tokens, added and special tokens included.
    pub fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(true)
    }

    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }

    pub fn id_to_token(&self, id: u32) -> Option<String> {
        self.inner.id_to_token(id)
    }

    /// Tokenizes `text`. With `add_special_tokens` the tokenizer's post-processor runs, which for
    /// most chat models prepends the beginning-of-sequence token.
    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>> {
        let mut ids = Vec::new();
        self.encode_into(text, add_special_tokens, &mut ids)?;
        Ok(ids)
    }

    /// As [`Tokenizer::encode`], appending to `out` so that a caller can reuse one buffer.
    pub fn encode_into(
        &self,
        text: &str,
        add_special_tokens: bool,
        out: &mut Vec<u32>,
    ) -> Result<()> {
        // `encode_fast` skips the character-offset bookkeeping, which the engine never reads.
        let encoding = self
            .inner
            .encode_fast(text, add_special_tokens)
            .map_err(tok_err)?;
        if let (true, Some(bos)) = (add_special_tokens, self.bos) {
            out.push(bos);
        }
        out.extend_from_slice(encoding.get_ids());
        Ok(())
    }

    /// Turns token ids back into text in one go.
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        self.inner.decode(ids, skip_special_tokens).map_err(tok_err)
    }

    /// Starts an incremental decoder for one generated sequence.
    pub fn stream_decoder(&self, skip_special_tokens: bool) -> StreamDecoder<'_> {
        StreamDecoder {
            inner: self.inner.decode_stream(skip_special_tokens),
            tokenizer: self,
            skip_special_tokens,
            ids: Vec::new(),
            emitted: String::new(),
        }
    }
}

/// Decodes a sequence one token at a time, for streaming responses.
///
/// Decoding tokens one by one is not the same as decoding them together: a multi-byte character
/// can be split across tokens, and some decoders alter spacing depending on the neighbours. The
/// decoder therefore holds text back until it is certain. What [`step`](Self::step) returned
/// so far, followed by what [`finish`](Self::finish) returns at the end of the sequence, equals
/// [`Tokenizer::decode`] over the same ids.
pub struct StreamDecoder<'a> {
    inner: tokenizers::DecodeStream<
        'a,
        ModelWrapper,
        NormalizerWrapper,
        PreTokenizerWrapper,
        PostProcessorWrapper,
        DecoderWrapper,
    >,
    tokenizer: &'a Tokenizer,
    skip_special_tokens: bool,
    /// Every token fed so far, and the text returned for them: what `finish` needs to tell
    /// what is still held back.
    ids: Vec<u32>,
    emitted: String,
}

impl StreamDecoder<'_> {
    /// Feeds the next token. Returns the text that became certain, or `None` when the token only
    /// completes part of a character.
    pub fn step(&mut self, id: u32) -> Result<Option<String>> {
        self.ids.push(id);
        let piece = self.inner.step(id).map_err(tok_err)?;
        if let Some(piece) = &piece {
            self.emitted.push_str(piece);
        }
        Ok(piece)
    }

    /// The sequence has ended: returns the text that was still held back, if any. That is the
    /// case when the sequence stops inside a multi-byte character (a token limit can cut one);
    /// the bytes that never became a character come out as U+FFFD, as they do in
    /// [`Tokenizer::decode`].
    pub fn finish(&mut self) -> Result<Option<String>> {
        let whole = self.tokenizer.decode(&self.ids, self.skip_special_tokens)?;
        let rest = whole.strip_prefix(self.emitted.as_str()).unwrap_or("");
        debug_assert!(
            whole.starts_with(self.emitted.as_str()),
            "streamed text {:?} is not the start of {whole:?}",
            self.emitted
        );
        if rest.is_empty() {
            return Ok(None);
        }
        self.emitted.push_str(rest);
        Ok(Some(rest.to_owned()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokenizers::pre_tokenizers::byte_level::ByteLevel;

    /// A small byte-level BPE tokenizer in the `tokenizer.json` format: the 256 byte symbols,
    /// one special token and enough merges to make "hello" and " world" single tokens.
    fn tiny_tokenizer_json() -> String {
        let mut alphabet: Vec<char> = ByteLevel::alphabet().into_iter().collect();
        alphabet.sort_unstable();
        assert_eq!(alphabet.len(), 256);
        let mut vocab = serde_json::Map::new();
        vocab.insert("<|bos|>".into(), 0.into());
        for c in alphabet {
            let id = vocab.len();
            vocab.insert(c.to_string(), id.into());
        }
        let merges = [
            ("h", "e"),
            ("l", "l"),
            ("he", "ll"),
            ("hell", "o"),
            ("Ġ", "w"),
            ("o", "r"),
            ("Ġw", "or"),
            ("l", "d"),
            ("Ġwor", "ld"),
        ];
        for (a, b) in merges {
            let id = vocab.len();
            vocab.insert(format!("{a}{b}"), id.into());
        }
        let merges: Vec<String> = merges.iter().map(|(a, b)| format!("{a} {b}")).collect();
        serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [{
                "id": 0, "content": "<|bos|>", "single_word": false, "lstrip": false,
                "rstrip": false, "normalized": false, "special": true
            }],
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
                "vocab": vocab, "merges": merges
            }
        })
        .to_string()
    }

    fn tiny() -> Tokenizer {
        Tokenizer::from_bytes(tiny_tokenizer_json().as_bytes()).unwrap()
    }

    #[test]
    fn encodes_with_the_merge_table() {
        let t = tiny();
        assert_eq!(t.vocab_size(), 1 + 256 + 9);
        let hello = t.token_to_id("hello").unwrap();
        let world = t.token_to_id("Ġworld").unwrap();
        assert_eq!(t.encode("hello world", false).unwrap(), [hello, world]);
        assert_eq!(t.id_to_token(hello).as_deref(), Some("hello"));
        assert_eq!(t.id_to_token(100_000), None);
        // An unmerged word falls back to byte symbols, one token per byte.
        assert_eq!(t.encode("xyz", false).unwrap().len(), 3);
    }

    #[test]
    fn encode_into_appends() {
        let t = tiny();
        let mut ids = vec![7];
        t.encode_into("hello", false, &mut ids).unwrap();
        t.encode_into(" world", false, &mut ids).unwrap();
        assert_eq!(ids.len(), 3);
        assert_eq!(ids[0], 7);
        assert_eq!(&ids[1..], t.encode("hello world", false).unwrap());
    }

    #[test]
    fn round_trips_text_including_multibyte_characters() {
        let t = tiny();
        for text in [
            "hello world",
            "héllo wörld",
            "日本語のテキスト",
            "emoji 🌍🚀 and\ttabs\nnewlines",
            "",
        ] {
            let ids = t.encode(text, false).unwrap();
            assert_eq!(t.decode(&ids, false).unwrap(), text, "{text:?}");
        }
    }

    #[test]
    fn special_tokens_are_matched_and_can_be_skipped() {
        let t = tiny();
        let ids = t.encode("<|bos|>hello", false).unwrap();
        assert_eq!(ids, [0, t.token_to_id("hello").unwrap()]);
        assert_eq!(t.decode(&ids, false).unwrap(), "<|bos|>hello");
        assert_eq!(t.decode(&ids, true).unwrap(), "hello");
    }

    #[test]
    fn streaming_decode_equals_one_shot_decode() {
        let t = tiny();
        let text = "hello wörld 🌍 日本";
        let ids = t.encode(text, false).unwrap();
        // The emoji is four bytes and therefore four tokens here, so some steps return nothing.
        assert!(ids.len() > text.chars().count());
        let mut stream = t.stream_decoder(false);
        let mut out = String::new();
        let mut held_back = 0;
        for id in ids {
            match stream.step(id).unwrap() {
                Some(chunk) => {
                    assert!(
                        !chunk.contains('\u{FFFD}'),
                        "partial character in {chunk:?}"
                    );
                    out.push_str(&chunk);
                }
                None => held_back += 1,
            }
        }
        assert_eq!(out, text);
        assert!(held_back > 0);
        // Nothing was held back at the end.
        assert_eq!(stream.finish().unwrap(), None);
    }

    /// A sequence cut inside a character: the bytes held back come out at the end, as the
    /// replacement character one-shot decoding gives them.
    #[test]
    fn a_sequence_cut_inside_a_character_is_flushed_at_the_end() {
        let t = tiny();
        let ids = t.encode("hello 🌍", false).unwrap();
        for cut in 1..=3 {
            let ids = &ids[..ids.len() - cut];
            let mut stream = t.stream_decoder(false);
            let mut out = String::new();
            for &id in ids {
                if let Some(chunk) = stream.step(id).unwrap() {
                    out.push_str(&chunk);
                }
            }
            assert_eq!(out, "hello ", "cut {cut}");
            let tail = stream.finish().unwrap().expect("held-back text");
            assert!(tail.chars().all(|c| c == '\u{FFFD}'), "{tail:?}");
            out.push_str(&tail);
            assert_eq!(out, t.decode(ids, false).unwrap(), "cut {cut}");
            // Once flushed, nothing more.
            assert_eq!(stream.finish().unwrap(), None);
        }
    }

    #[test]
    fn errors_are_engine_errors() {
        assert!(matches!(
            Tokenizer::from_bytes(b"{ not a tokenizer"),
            Err(EngineError::Tokenizer(_))
        ));
        let dir = tempfile::tempdir().unwrap();
        assert!(matches!(
            Tokenizer::from_file(&dir.path().join("tokenizer.json")),
            Err(EngineError::Io { op: "read", .. })
        ));
        let path = dir.path().join("tokenizer.json");
        std::fs::write(&path, tiny_tokenizer_json()).unwrap();
        let t = Tokenizer::from_file(&path).unwrap();
        assert_eq!(t.vocab_size(), 266);
    }

    /// GGUF metadata in memory, for [`Tokenizer::from_gguf`].
    #[derive(Default)]
    struct Vocab {
        strings: std::collections::HashMap<&'static str, String>,
        ints: std::collections::HashMap<&'static str, u64>,
        bools: std::collections::HashMap<&'static str, bool>,
        tokens: Vec<String>,
        types: Vec<u64>,
        merges: Vec<String>,
    }

    impl GgufMetadata for Vocab {
        fn meta_str(&self, key: &str) -> Option<&str> {
            self.strings.get(key).map(String::as_str)
        }
        fn meta_u64(&self, key: &str) -> Option<u64> {
            self.ints.get(key).copied()
        }
        fn meta_f64(&self, _: &str) -> Option<f64> {
            None
        }
        fn meta_array_len(&self, _: &str) -> Option<usize> {
            None
        }
        fn has_tensor(&self, _: &str) -> bool {
            false
        }
        fn meta_u64_array(&self, key: &str) -> Option<Vec<u64>> {
            (key == "tokenizer.ggml.token_type").then(|| self.types.clone())
        }
        fn meta_str_array(&self, key: &str) -> Option<Vec<&str>> {
            match key {
                "tokenizer.ggml.tokens" => Some(self.tokens.iter().map(String::as_str).collect()),
                "tokenizer.ggml.merges" => Some(self.merges.iter().map(String::as_str).collect()),
                _ => None,
            }
        }
        fn meta_bool(&self, key: &str) -> Option<bool> {
            self.bools.get(key).copied()
        }
    }

    /// The 256 byte symbols, a control and a user-defined token, "hello" and " world" by
    /// merges, and "xyz", a token no merge makes.
    fn tiny_vocab(pre: &str) -> Vocab {
        let mut v = Vocab::default();
        v.strings.insert("tokenizer.ggml.model", "gpt2".into());
        v.strings.insert("tokenizer.ggml.pre", pre.into());
        let mut alphabet: Vec<char> = ByteLevel::alphabet().into_iter().collect();
        alphabet.sort_unstable();
        let push = |v: &mut Vocab, token: &str, kind: u64| {
            v.tokens.push(token.to_owned());
            v.types.push(kind);
        };
        push(&mut v, "<|im_start|>", TOKEN_CONTROL);
        for c in alphabet {
            push(&mut v, &c.to_string(), 1);
        }
        let merges = [
            ("h", "e"),
            ("l", "l"),
            ("he", "ll"),
            ("hell", "o"),
            ("Ġ", "w"),
            ("o", "r"),
            ("Ġw", "or"),
            ("l", "d"),
            ("Ġwor", "ld"),
        ];
        for (a, b) in merges {
            push(&mut v, &format!("{a}{b}"), 1);
            v.merges.push(format!("{a} {b}"));
        }
        push(&mut v, "xyz", 1);
        push(&mut v, "<tool_call>", TOKEN_USER_DEFINED);
        v
    }

    #[test]
    fn a_gguf_vocabulary_becomes_a_tokenizer() {
        let t = Tokenizer::from_gguf(&tiny_vocab("qwen2")).unwrap();
        let id = |s: &str| t.token_to_id(s).unwrap();
        assert_eq!(t.vocab_size(), 1 + 256 + 9 + 2);
        let ids = t.encode("hello world", false).unwrap();
        assert_eq!(ids, [id("hello"), id("Ġworld")]);
        // Control and user-defined tokens are matched whole; decoding can leave out the control
        // tokens only.
        let ids = t.encode("<|im_start|>hello<tool_call>", false).unwrap();
        assert_eq!(ids, [0, id("hello"), id("<tool_call>")]);
        assert_eq!(t.decode(&ids, true).unwrap(), "hello<tool_call>");
        assert_eq!(
            t.decode(&ids, false).unwrap(),
            "<|im_start|>hello<tool_call>"
        );
        // Bytes outside any merge, and text that round-trips.
        let text = "héllo, 世界 🙂\n\n  x";
        let ids = t.encode(text, false).unwrap();
        assert_eq!(t.decode(&ids, false).unwrap(), text);
        // No beginning-of-sequence token unless the file asks for one.
        assert_eq!(t.encode("hello", true).unwrap(), [id("hello")]);
    }

    #[test]
    fn qwen4_takes_a_whole_word_that_is_a_token() {
        // "xyz" is a token, but no merge makes it: Qwen 2 spells it out, Qwen 4 (llama.cpp's
        // `ignore_merges`) takes it whole.
        let qwen2 = Tokenizer::from_gguf(&tiny_vocab("qwen2")).unwrap();
        assert_eq!(qwen2.encode("xyz", false).unwrap().len(), 3);
        let qwen4 = Tokenizer::from_gguf(&tiny_vocab("qwen4")).unwrap();
        assert_eq!(
            qwen4.encode("xyz", false).unwrap(),
            [qwen4.token_to_id("xyz").unwrap()]
        );
        // Qwen 3.5's split keeps a combining mark in its word; Qwen 2's ends the word before
        // the mark, which starts the next piece.
        let qwen35 = Tokenizer::from_gguf(&tiny_vocab("qwen35")).unwrap();
        let pieces = |t: &Tokenizer| {
            use tokenizers::{OffsetReferential, OffsetType, PreTokenizedString, PreTokenizer};
            let pre = t.inner.get_pre_tokenizer().unwrap();
            let mut text = PreTokenizedString::from("e\u{301}tre");
            pre.pre_tokenize(&mut text).unwrap();
            text.get_splits(OffsetReferential::Original, OffsetType::Char)
                .into_iter()
                .map(|(piece, _, _)| piece.to_owned())
                .collect::<Vec<_>>()
        };
        assert_eq!(pieces(&qwen35).len(), 1, "{:?}", pieces(&qwen35));
        assert_eq!(pieces(&qwen2).len(), 2, "{:?}", pieces(&qwen2));
    }

    #[test]
    fn a_gguf_vocabulary_can_ask_for_a_first_token() {
        let mut v = tiny_vocab("qwen2");
        v.bools.insert("tokenizer.ggml.add_bos_token", true);
        assert!(Tokenizer::from_gguf(&v).is_err(), "no bos_token_id");
        v.ints.insert("tokenizer.ggml.bos_token_id", 0);
        let t = Tokenizer::from_gguf(&v).unwrap();
        let hello = t.token_to_id("hello").unwrap();
        assert_eq!(t.encode("hello", true).unwrap(), [0, hello]);
        assert_eq!(t.encode("hello", false).unwrap(), [hello]);
    }

    #[test]
    fn unknown_gguf_vocabularies_are_refused_by_name() {
        let err = |v: &Vocab| Tokenizer::from_gguf(v).err().unwrap().to_string();
        let e = err(&tiny_vocab("falcon"));
        assert!(e.contains("`falcon`") && e.contains("qwen4"), "{e}");
        let mut v = tiny_vocab("qwen2");
        v.strings.insert("tokenizer.ggml.model", "llama".into());
        assert!(err(&v).contains("`llama`"), "{}", err(&v));
        let mut v = tiny_vocab("qwen2");
        v.types.pop();
        assert!(err(&v).contains("token types"), "{}", err(&v));
        let mut v = tiny_vocab("qwen2");
        v.merges.push("nospace".into());
        assert!(err(&v).contains("`nospace`"), "{}", err(&v));
        let mut v = tiny_vocab("qwen2");
        v.strings.remove("tokenizer.ggml.model");
        assert!(err(&v).contains("tokenizer.ggml.model"), "{}", err(&v));
    }
}
