//! A thin wrapper around the Hugging Face `tokenizers` crate.
//!
//! The wrapper exists so that the rest of the engine sees engine types only: token ids are `u32`,
//! errors are [`EngineError`], and the five generic parameters of the library's tokenizer never
//! appear in an engine signature.
//!
//! Tokenization runs on the control plane (request intake and response streaming), never inside
//! the execution plane's per-token loop, so the allocations the library makes here do not touch
//! invariant 1 of `CLAUDE.md`.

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

/// A tokenizer loaded from a `tokenizer.json` file (BPE, SentencePiece/Unigram, WordPiece).
pub struct Tokenizer {
    inner: tokenizers::Tokenizer,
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
        Ok(Tokenizer { inner })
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
}
