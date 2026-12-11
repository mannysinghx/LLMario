//! Chat templates: how a list of messages becomes the text the model was trained on.
//!
//! A model file carries its template as a Jinja program. This server does not run Jinja. It
//! has the two formats of the model families the engine supports built in, and recognises
//! which one a model uses from the markers in the model's own template text. A model whose
//! template has neither marker is refused unless a template is named explicitly.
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
}

impl ChatTemplate {
    /// The template named `name` ("chatml" or "llama3").
    pub fn parse(name: &str) -> Option<ChatTemplate> {
        match name {
            "chatml" => Some(ChatTemplate::ChatMl),
            "llama3" => Some(ChatTemplate::Llama3),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            ChatTemplate::ChatMl => "chatml",
            ChatTemplate::Llama3 => "llama3",
        }
    }

    /// The built-in format that `template_text`, a model's own template, uses.
    pub fn detect(template_text: &str) -> Option<ChatTemplate> {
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
                    "no chat template `{name}`: the built-in ones are chatml and llama3"
                ))
            });
        }
        match model_template {
            Some(text) => ChatTemplate::detect(text).ok_or_else(|| {
                EngineError::Unsupported(
                    "the model's chat template is neither ChatML nor Llama 3; name one of the \
                     built-in templates (chatml, llama3) if one of them fits the model"
                        .to_owned(),
                )
            }),
            None => Err(EngineError::Unsupported(
                "the model file carries no chat template; name one of the built-in templates \
                 (chatml, llama3)"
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
        }
        out
    }

    /// The tokens that end the assistant's turn in this format. Whichever of them the tokenizer
    /// has end a sequence, besides the model's own end-of-sequence token.
    pub fn end_tokens(self) -> &'static [&'static str] {
        match self {
            ChatTemplate::ChatMl => &["<|im_end|>", "<|endoftext|>"],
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

    #[test]
    fn a_template_is_recognised_from_the_models_own_text() {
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
