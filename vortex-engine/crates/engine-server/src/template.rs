//! Chat templates: how a list of messages becomes the text the model was trained on.
//!
//! A model file carries its template as a Jinja program. This server does not run Jinja. It
//! has the formats of the model families the engine supports built in, and recognises which
//! one a model uses from the markers in the model's own template text. A model whose template
//! has no known marker is refused unless a template is named explicitly.
//!
//! Qwen4's template is ChatML with two additions, so it is recognised before ChatML: a system
//! line that sets the reasoning effort, and a reply that opens with `<think>`. Without them
//! the model would be prompted wrongly with no error.
//!
//! The built-in formats render the messages and nothing else. A default system message that a
//! model's own template would add when the conversation has none (Qwen's does) is **not**
//! added: send a system message to have one.

use engine_core::{EngineError, Result};

/// One message of a conversation, as the templates see it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatMessage {
    /// "system", "user" or "assistant".
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatTemplate {
    /// `<|im_start|>role\ncontent<|im_end|>\n` (Qwen and others).
    ChatMl,
    /// `<|start_header_id|>role<|end_header_id|>\n\ncontent<|eot_id|>` after
    /// `<|begin_of_text|>` (Llama 3).
    Llama3,
    /// Qwen4's own template (`qwen4exp` files) for text messages: ChatML, after a system line
    /// [`QWEN4_EFFORT_LINE`]; earlier replies as `<think></think>` and their trimmed text; the
    /// reply opened with `<think>`. The model writes its reasoning, `</think>`, then the
    /// answer, and all of it is returned as the reply's text.
    Qwen4,
    Kimi,
}

/// The system line Qwen4's template writes first: its default reasoning effort, `high`.
pub const QWEN4_EFFORT_LINE: &str = "Reasoning effort is set to high.";

/// What only Qwen4's template text contains.
const QWEN4_MARKER: &str = "Reasoning effort is set to ";

impl ChatTemplate {
    /// The template named `name` ("chatml" or "llama3").
    pub fn parse(name: &str) -> Option<ChatTemplate> {
        match name {
            "kimi" => Some(ChatTemplate::Kimi),
            "chatml" => Some(ChatTemplate::ChatMl),
            "llama3" => Some(ChatTemplate::Llama3),
            "qwen4" => Some(ChatTemplate::Qwen4),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            ChatTemplate::Kimi => "kimi",
            ChatTemplate::ChatMl => "chatml",
            ChatTemplate::Llama3 => "llama3",
            ChatTemplate::Qwen4 => "qwen4",
        }
    }

    /// The built-in format that `template_text`, a model's own template, uses.
    pub fn detect(template_text: &str) -> Option<ChatTemplate> {
        // Qwen4's template also writes ChatML's markers, so it is recognised first.
        if template_text.contains(QWEN4_MARKER) && template_text.contains("<|im_start|>") {
            return Some(ChatTemplate::Qwen4);
        }
        if template_text.contains("<|im_middle|>") && template_text.contains("<|im_assistant|>") {
            return Some(ChatTemplate::Kimi);
        }
        let chatml = template_text.contains("<|im_start|>");
        let llama3 = template_text.contains("<|start_header_id|>");
        match (chatml, llama3) {
            (true, false) => Some(ChatTemplate::ChatMl),
            (false, true) => Some(ChatTemplate::Llama3),
            _ => None,
        }
    }

    /// The template to use: the one named, or else the one the model's own template text shows.
    pub fn choose(named: Option<&str>, model_template: Option<&str>) -> Result<ChatTemplate> {
        if let Some(name) = named {
            return ChatTemplate::parse(name).ok_or_else(|| {
                EngineError::Config(format!(
                    "no chat template `{name}`: the built-in ones are chatml, llama3, kimi and qwen4"
                ))
            });
        }
        match model_template {
            Some(text) => ChatTemplate::detect(text).ok_or_else(|| {
                EngineError::Unsupported(
                    "the model's chat template is none of ChatML, Llama 3, Kimi and Qwen4; name one \
                     of the built-in templates (chatml, llama3, kimi, qwen4) if one of them fits the \
                     model"
                        .to_owned(),
                )
            }),
            None => Err(EngineError::Unsupported(
                "the model file carries no chat template; name one of the built-in templates \
                 (chatml, llama3, kimi, qwen4)"
                    .to_owned(),
            )),
        }
    }

    /// The prompt for `messages`, ending where the assistant's reply begins. The text holds the
    /// format's special tokens, so it is tokenized without adding any.
    pub fn render(self, messages: &[ChatMessage]) -> String {
        let size: usize = messages.iter().map(|m| m.content.len() + 48).sum();
        let mut out = String::with_capacity(size + 48);
        match self {
            ChatTemplate::Kimi => {
                for m in messages {
                    out.push_str(match m.role.as_str() {
                        "user" => "<|im_user|>",
                        "assistant" => "<|im_assistant|>",
                        _ => "<|im_system|>",
                    });
                    out.push_str(&m.role);
                    out.push_str("<|im_middle|>");
                    out.push_str(&m.content);
                    out.push_str("<|im_end|>");
                }
                out.push_str("<|im_assistant|>assistant<|im_middle|>");
            }
            ChatTemplate::ChatMl => {
                for m in messages {
                    out.push_str("<|im_start|>");
                    out.push_str(&m.role);
                    out.push('\n');
                    out.push_str(&m.content);
                    out.push_str("<|im_end|>\n");
                }
                out.push_str("<|im_start|>assistant\n");
            }
            ChatTemplate::Llama3 => {
                out.push_str("<|begin_of_text|>");
                for m in messages {
                    out.push_str("<|start_header_id|>");
                    out.push_str(&m.role);
                    out.push_str("<|end_header_id|>\n\n");
                    // The reference template trims each message.
                    out.push_str(m.content.trim());
                    out.push_str("<|eot_id|>");
                }
                out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
            }
            ChatTemplate::Qwen4 => {
                out.push_str("<|im_start|>system\n");
                out.push_str(QWEN4_EFFORT_LINE);
                out.push_str("<|im_end|>\n");
                for m in messages {
                    out.push_str("<|im_start|>");
                    if m.role == "assistant" {
                        // No reasoning is kept for earlier replies, and the template trims
                        // their text.
                        out.push_str("assistant\n<think></think>");
                        out.push_str(m.content.trim());
                    } else {
                        out.push_str(&m.role);
                        out.push('\n');
                        out.push_str(&m.content);
                    }
                    out.push_str("<|im_end|>\n");
                }
                out.push_str("<|im_start|>assistant\n<think>");
            }
        }
        out
    }

    /// The tokens that end the assistant's turn in this format. Whichever of them the tokenizer
    /// has end a sequence, besides the model's own end-of-sequence token.
    pub fn end_tokens(self) -> &'static [&'static str] {
        match self {
            ChatTemplate::Kimi => &["<|im_end|>", "[EOT]", "[EOS]"],
            ChatTemplate::ChatMl | ChatTemplate::Qwen4 => &["<|im_end|>", "<|endoftext|>"],
            ChatTemplate::Llama3 => &["<|eot_id|>", "<|end_of_text|>"],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn message(role: &str, content: &str) -> ChatMessage {
        ChatMessage {
            role: role.to_owned(),
            content: content.to_owned(),
        }
    }

    #[test]
    fn kimi_renders_like_gguf_text_template() {
        let t = ChatTemplate::detect("<|im_user|><|im_middle|><|im_assistant|>").unwrap();
        assert_eq!(
            t.render(&[message("system", "Short"), message("user", "Hi")]),
            "<|im_system|>system<|im_middle|>Short<|im_end|><|im_user|>user<|im_middle|>Hi<|im_end|><|im_assistant|>assistant<|im_middle|>"
        );
    }

    #[test]
    fn chatml_renders_as_qwen_expects() {
        let prompt = ChatTemplate::ChatMl.render(&[
            message("system", "Be brief."),
            message("user", "Hi"),
            message("assistant", "Hello."),
            message("user", "Bye"),
        ]);
        assert_eq!(
            prompt,
            "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n\
             <|im_start|>assistant\nHello.<|im_end|>\n<|im_start|>user\nBye<|im_end|>\n\
             <|im_start|>assistant\n"
        );
    }

    #[test]
    fn llama3_renders_as_llama_expects() {
        let prompt = ChatTemplate::Llama3
            .render(&[message("system", "Be brief."), message("user", "  Hi \n")]);
        assert_eq!(
            prompt,
            "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nBe brief.<|eot_id|>\
             <|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>\
             <|start_header_id|>assistant<|end_header_id|>\n\n"
        );
    }

    /// What llama.cpp b13132's own Jinja engine renders from the real Qwen4 file's template
    /// for the same messages (`llama-server --jinja --chat-template-file`, `/apply-template`,
    /// checked on 2026-12-14; docs/PROGRESS.md says how).
    #[test]
    fn qwen4_renders_as_its_template_does() {
        let prompt = ChatTemplate::Qwen4.render(&[
            message("system", "Be brief."),
            message("user", "Hi"),
            message("assistant", "  Hello. \n"),
            message("user", " Bye\n"),
        ]);
        assert_eq!(
            prompt,
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n\
             <|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n\
             <|im_start|>assistant\n<think></think>Hello.<|im_end|>\n\
             <|im_start|>user\n Bye\n<|im_end|>\n<|im_start|>assistant\n<think>"
        );
        assert_eq!(
            ChatTemplate::Qwen4.render(&[message("user", "2+2?")]),
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n\
             <|im_start|>user\n2+2?<|im_end|>\n<|im_start|>assistant\n<think>"
        );
    }

    #[test]
    fn a_template_is_recognised_from_the_models_own_text() {
        // Qwen4's template has ChatML's markers too; its effort line tells it apart.
        let qwen4 = "{{- '<|im_start|>system\\n' + 'Reasoning effort is set to ' + effort }}";
        assert_eq!(ChatTemplate::detect(qwen4), Some(ChatTemplate::Qwen4));
        assert_eq!(ChatTemplate::parse("qwen4"), Some(ChatTemplate::Qwen4));
        assert_eq!(ChatTemplate::Qwen4.end_tokens()[0], "<|im_end|>");
        let qwen = "{%- for message in messages %}{{- '<|im_start|>' + message.role }}";
        let llama = "{{- '<|start_header_id|>' + message['role'] + '<|end_header_id|>' }}";
        assert_eq!(ChatTemplate::detect(qwen), Some(ChatTemplate::ChatMl));
        assert_eq!(ChatTemplate::detect(llama), Some(ChatTemplate::Llama3));
        assert_eq!(ChatTemplate::detect("[INST] {{ content }} [/INST]"), None);
        // Both markers: not something to guess about.
        assert_eq!(ChatTemplate::detect(&format!("{qwen}{llama}")), None);
    }

    #[test]
    fn choosing_a_template() {
        let qwen = "'<|im_start|>' + role";
        assert_eq!(
            ChatTemplate::choose(None, Some(qwen)).unwrap(),
            ChatTemplate::ChatMl
        );
        // A name wins over the model's text.
        assert_eq!(
            ChatTemplate::choose(Some("llama3"), Some(qwen)).unwrap(),
            ChatTemplate::Llama3
        );
        let err = ChatTemplate::choose(None, Some("[INST]")).unwrap_err();
        assert!(matches!(err, EngineError::Unsupported(_)), "{err}");
        let err = ChatTemplate::choose(None, None).unwrap_err();
        assert!(err.to_string().contains("no chat template"), "{err}");
        let err = ChatTemplate::choose(Some("jinja"), Some(qwen)).unwrap_err();
        assert!(matches!(err, EngineError::Config(_)), "{err}");
        assert_eq!(ChatTemplate::parse("chatml").unwrap().name(), "chatml");
        assert_eq!(ChatTemplate::ChatMl.end_tokens()[0], "<|im_end|>");
        assert_eq!(ChatTemplate::Llama3.end_tokens()[0], "<|eot_id|>");
    }
}
