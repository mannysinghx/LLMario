//! What a caller hands the scheduler, and what it gets back.
//!
//! A request is a prompt (token ids), a limit on the output and sampling settings. Its answer
//! is a [`TokenStream`]: token ids as they are produced, then one [`StreamEvent::Done`]. The
//! two sides are joined by a lock-free ring created with the request, sized so that it can
//! never be full, so the scheduler's thread neither waits for a slow reader nor allocates to
//! deliver a token.
//!
//! Text is not this crate's business: tokenizing the prompt and turning ids back into text
//! happen on the caller's thread.

use engine_core::{EngineError, Result};
use engine_proto::spsc::{self, Consumer, Producer};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// How the next token is chosen from the model's logits.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sampling {
    /// 0 picks the most likely token every time (greedy).
    pub temperature: f32,
    /// Nucleus sampling: only the most likely tokens whose probabilities add up to this are
    /// candidates. 1 keeps all of them.
    pub top_p: f32,
    /// The random choices of a request are a function of this and the token's position, so the
    /// same request gives the same output however it is batched.
    pub seed: u64,
}

impl Sampling {
    pub const GREEDY: Sampling = Sampling {
        temperature: 0.0,
        top_p: 1.0,
        seed: 0,
    };

    /// The number in `[0, 1)` that picks the token computed from the token at `position`. It
    /// depends on nothing but the seed and the position.
    pub fn draw(&self, position: u64) -> f32 {
        crate::scheduler::draw(self.seed, position)
    }

    pub fn is_greedy(&self) -> bool {
        self.temperature == 0.0
    }

    pub fn validate(&self) -> Result<()> {
        let ok = self.temperature.is_finite()
            && (0.0..=100.0).contains(&self.temperature)
            && self.top_p > 0.0
            && self.top_p <= 1.0;
        if ok {
            Ok(())
        } else {
            Err(EngineError::Config(format!(
                "sampling needs 0 <= temperature <= 100 and 0 < top_p <= 1, got {} and {}",
                self.temperature, self.top_p
            )))
        }
    }
}

impl Default for Sampling {
    fn default() -> Self {
        Sampling::GREEDY
    }
}

/// Why a request ended without the model finishing it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Failure {
    /// The backend or the cache reported an error; the engine's log has it.
    Engine,
    /// The request needs more KV blocks than tier 0 can hold, even alone.
    CacheTooSmall,
    /// The engine was shut down before the request finished.
    Shutdown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    /// The model produced an end-of-sequence token.
    Stop,
    /// `max_tokens` were produced, or the context is full.
    Length,
    /// The caller cancelled the request or dropped its stream.
    Cancelled,
    Failed(Failure),
}

/// Token counts of a finished request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Usage {
    pub prompt_tokens: u32,
    /// Prompt tokens whose keys and values the cache already had.
    pub cached_tokens: u32,
    pub completion_tokens: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamEvent {
    Token(u32),
    /// Always the last event of a stream.
    Done {
        reason: FinishReason,
        usage: Usage,
    },
}

/// Called by the scheduler's thread after it has pushed events to a stream, to wake whoever
/// reads it. It must not block.
pub type Waker = Arc<dyn Fn() + Send + Sync>;

/// A request on its way to the scheduler. Made by [`GenerationRequest::new`].
pub struct GenerationRequest {
    /// The prompt, with room for the output behind it.
    pub(crate) tokens: Vec<u32>,
    pub(crate) prompt_len: u32,
    pub(crate) max_tokens: u32,
    pub(crate) sampling: Sampling,
    pub(crate) events: Producer<StreamEvent>,
    pub(crate) cancel: Arc<AtomicBool>,
    pub(crate) wake: Option<Waker>,
}

impl GenerationRequest {
    /// A request to continue `prompt` by at most `max_tokens` tokens, and the stream its output
    /// arrives on. Every allocation the request needs is made here, on the caller's thread.
    pub fn new(
        mut prompt: Vec<u32>,
        max_tokens: u32,
        sampling: Sampling,
    ) -> Result<(GenerationRequest, TokenStream)> {
        if prompt.is_empty() {
            return Err(EngineError::Config("the prompt has no tokens".to_owned()));
        }
        if max_tokens == 0 {
            return Err(EngineError::Config(
                "max_tokens must be at least 1".to_owned(),
            ));
        }
        sampling.validate()?;
        let prompt_len = u32::try_from(prompt.len())
            .map_err(|_| EngineError::Config("the prompt is too long".to_owned()))?;
        prompt.reserve_exact(max_tokens as usize);
        // Every token and the final event fit, so a push never finds the ring full.
        let (events, consumer) = spsc::channel(max_tokens as usize + 1)?;
        let cancel = Arc::new(AtomicBool::new(false));
        Ok((
            GenerationRequest {
                tokens: prompt,
                prompt_len,
                max_tokens,
                sampling,
                events,
                cancel: Arc::clone(&cancel),
                wake: None,
            },
            TokenStream {
                events: consumer,
                cancel,
                finished: false,
            },
        ))
    }

    /// Has the scheduler call `wake` whenever it has pushed events to this request's stream.
    /// Ends a request that never reached the scheduler.
    pub(crate) fn fail(mut self, failure: Failure) {
        let usage = Usage {
            prompt_tokens: self.prompt_len,
            cached_tokens: 0,
            completion_tokens: 0,
        };
        let done = StreamEvent::Done {
            reason: FinishReason::Failed(failure),
            usage,
        };
        // The ring has room: nothing was ever put in it.
        let _ = self.events.push(done);
        if let Some(wake) = &self.wake {
            wake();
        }
    }

    pub fn with_waker(mut self, wake: Waker) -> GenerationRequest {
        self.wake = Some(wake);
        self
    }

    pub fn prompt(&self) -> &[u32] {
        &self.tokens[..self.prompt_len as usize]
    }

    pub fn max_tokens(&self) -> u32 {
        self.max_tokens
    }

    pub fn sampling(&self) -> Sampling {
        self.sampling
    }
}

/// The output of one request. Dropping it cancels the request.
pub struct TokenStream {
    events: Consumer<StreamEvent>,
    cancel: Arc<AtomicBool>,
    finished: bool,
}

impl TokenStream {
    /// The next event, if one has arrived. Never blocks. After [`StreamEvent::Done`] it returns
    /// `None` for good.
    pub fn try_next(&mut self) -> Option<StreamEvent> {
        if self.finished {
            return None;
        }
        let event = self.events.pop()?;
        if matches!(event, StreamEvent::Done { .. }) {
            self.finished = true;
        }
        Some(event)
    }

    /// Whether [`StreamEvent::Done`] has been read.
    pub fn is_finished(&self) -> bool {
        self.finished
    }

    /// Whether the scheduler dropped the request without a final event. That happens only if
    /// the engine's thread died.
    pub fn is_abandoned(&self) -> bool {
        !self.finished && self.events.is_closed() && self.events.is_empty()
    }

    /// Asks the scheduler to stop. The stream still ends with [`StreamEvent::Done`]; tokens
    /// produced before the scheduler noticed arrive before it.
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Release);
    }
}

impl std::fmt::Debug for TokenStream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TokenStream")
            .field("waiting", &self.events.len())
            .field("finished", &self.finished)
            .finish()
    }
}

impl Drop for TokenStream {
    fn drop(&mut self) {
        self.cancel();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_request_is_checked_when_it_is_made() {
        assert!(GenerationRequest::new(vec![], 4, Sampling::GREEDY).is_err());
        assert!(GenerationRequest::new(vec![1], 0, Sampling::GREEDY).is_err());
        for (temperature, top_p) in [(-0.1, 1.0), (f32::NAN, 1.0), (1.0, 0.0), (1.0, 1.5)] {
            let sampling = Sampling {
                temperature,
                top_p,
                seed: 1,
            };
            assert!(
                GenerationRequest::new(vec![1], 4, sampling).is_err(),
                "{sampling:?}"
            );
        }
        let (request, _stream) =
            GenerationRequest::new(vec![5, 6, 7], 9, Sampling::GREEDY).unwrap();
        assert_eq!(request.prompt(), &[5, 6, 7]);
        // Room for the whole output was reserved with the request.
        assert!(request.tokens.capacity() >= 3 + 9);
        assert!(request.events.capacity() >= 10);
    }

    #[test]
    fn a_stream_ends_with_done_and_cancels_when_dropped() {
        let (mut request, mut stream) =
            GenerationRequest::new(vec![1], 2, Sampling::GREEDY).unwrap();
        assert_eq!(stream.try_next(), None);
        request.events.push(StreamEvent::Token(9)).unwrap();
        let done = StreamEvent::Done {
            reason: FinishReason::Stop,
            usage: Usage::default(),
        };
        request.events.push(done).unwrap();
        assert_eq!(stream.try_next(), Some(StreamEvent::Token(9)));
        assert!(!stream.is_finished());
        assert_eq!(stream.try_next(), Some(done));
        assert!(stream.is_finished());
        assert_eq!(stream.try_next(), None);

        assert!(!request.cancel.load(Ordering::Acquire));
        drop(stream);
        assert!(request.cancel.load(Ordering::Acquire));
        assert!(request.events.is_closed());
    }

    #[test]
    fn a_dropped_request_is_seen_by_the_reader() {
        let (request, mut stream) = GenerationRequest::new(vec![1], 2, Sampling::GREEDY).unwrap();
        assert!(!stream.is_abandoned());
        drop(request);
        assert!(stream.is_abandoned());
        assert_eq!(stream.try_next(), None);
    }
}
