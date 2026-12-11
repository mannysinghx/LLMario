//! The OpenAI chat-completions wire format: what is accepted, and what is refused by name.
//!
//! Anything this server does not implement is refused with a 400 that says so. A request is
//! never served with a parameter quietly ignored when ignoring it changes the answer.

use crate::template::ChatMessage;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// An error in OpenAI's shape: `{"error": {"message", "type", "param", "code"}}`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApiError {
    pub status: StatusCode,
    pub kind: &'static str,
    pub message: String,
    pub param: Option<&'static str>,
    pub code: Option<&'static str>,
}

impl ApiError {
    pub fn invalid(param: &'static str, message: impl Into<String>) -> ApiError {
        ApiError {
            status: StatusCode::BAD_REQUEST,
            kind: "invalid_request_error",
            message: message.into(),
            param: Some(param),
            code: None,
        }
    }

    pub fn unsupported(param: &'static str, what: &str) -> ApiError {
        ApiError {
            code: Some("unsupported_parameter"),
            ..ApiError::invalid(param, format!("{what} is not supported by this server"))
        }
    }

    pub fn server(status: StatusCode, code: &'static str, message: impl Into<String>) -> ApiError {
        ApiError {
            status,
            kind: "server_error",
            message: message.into(),
            param: None,
            code: Some(code),
        }
    }

    pub fn body(&self) -> Value {
        serde_json::json!({
            "error": {
                "message": self.message,
                "type": self.kind,
                "param": self.param,
                "code": self.code,
            }
        })
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.status, axum::Json(self.body())).into_response()
    }
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum Content {
    Text(String),
    Parts(Vec<Part>),
}

#[derive(Debug, Deserialize)]
struct Part {
    #[serde(rename = "type")]
    kind: String,
    text: Option<String>,
}

#[derive(Debug, Deserialize)]
struct Message {
    role: String,
    content: Option<Content>,
    tool_calls: Option<Value>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum Stop {
    One(String),
    Many(Vec<String>),
}

#[derive(Debug, Deserialize)]
struct StreamOptions {
    include_usage: Option<bool>,
}

/// The request body. Fields this server does not know are ignored; fields it knows and does not
/// implement are refused in [`ChatRequest::validate`].
#[derive(Debug, Deserialize)]
pub struct ChatRequest {
    model: Option<String>,
    messages: Vec<Message>,
    max_tokens: Option<u64>,
    max_completion_tokens: Option<u64>,
    temperature: Option<f64>,
    top_p: Option<f64>,
    seed: Option<i64>,
    stream: Option<bool>,
    stream_options: Option<StreamOptions>,
    stop: Option<Stop>,
    n: Option<u64>,
    tools: Option<Value>,
    tool_choice: Option<Value>,
    functions: Option<Value>,
    function_call: Option<Value>,
    logprobs: Option<bool>,
    top_logprobs: Option<u64>,
    logit_bias: Option<Value>,
    response_format: Option<Value>,
    presence_penalty: Option<f64>,
    frequency_penalty: Option<f64>,
}

/// A request that passed validation.
#[derive(Debug, Clone, PartialEq)]
pub struct ChatParams {
    /// The model name the client sent, if any. It is not checked: one model is loaded.
    pub model: Option<String>,
    pub messages: Vec<ChatMessage>,
    pub max_tokens: Option<u32>,
    pub temperature: f32,
    pub top_p: f32,
    pub seed: Option<u64>,
    pub stream: bool,
    pub include_usage: bool,
    pub stop: Vec<String>,
}

fn is_empty_collection(value: &Value) -> bool {
    match value {
        Value::Null => true,
        Value::Array(a) => a.is_empty(),
        Value::Object(o) => o.is_empty(),
        _ => false,
    }
}

impl ChatRequest {
    /// Parses a request body.
    pub fn parse(body: &[u8]) -> Result<ChatRequest, ApiError> {
        serde_json::from_slice(body).map_err(|e| {
            ApiError::invalid(
                "body",
                format!("the request body is not a chat request: {e}"),
            )
        })
    }

    pub fn validate(self) -> Result<ChatParams, ApiError> {
        if self.tools.as_ref().is_some_and(|v| !is_empty_collection(v))
            || self
                .functions
                .as_ref()
                .is_some_and(|v| !is_empty_collection(v))
        {
            return Err(ApiError::unsupported("tools", "tool calling"));
        }
        let wants_a_tool = |v: &Value| !v.is_null() && v.as_str() != Some("none");
        if self.tool_choice.as_ref().is_some_and(wants_a_tool)
            || self.function_call.as_ref().is_some_and(wants_a_tool)
        {
            return Err(ApiError::unsupported("tool_choice", "tool calling"));
        }
        if self.n.is_some_and(|n| n != 1) {
            return Err(ApiError::unsupported("n", "more than one choice (n > 1)"));
        }
        if self.logprobs == Some(true) || self.top_logprobs.is_some_and(|n| n > 0) {
            return Err(ApiError::unsupported(
                "logprobs",
                "returning log probabilities",
            ));
        }
        if self
            .logit_bias
            .as_ref()
            .is_some_and(|v| !is_empty_collection(v))
        {
            return Err(ApiError::unsupported("logit_bias", "logit_bias"));
        }
        if let Some(format) = &self.response_format {
            let kind = format.get("type").and_then(Value::as_str);
            if !format.is_null() && kind != Some("text") {
                return Err(ApiError::unsupported(
                    "response_format",
                    "a response format other than text",
                ));
            }
        }
        if self.presence_penalty.is_some_and(|p| p != 0.0) {
            return Err(ApiError::unsupported(
                "presence_penalty",
                "presence_penalty",
            ));
        }
        if self.frequency_penalty.is_some_and(|p| p != 0.0) {
            return Err(ApiError::unsupported(
                "frequency_penalty",
                "frequency_penalty",
            ));
        }

        if self.messages.is_empty() {
            return Err(ApiError::invalid("messages", "messages must not be empty"));
        }
        let mut messages = Vec::with_capacity(self.messages.len());
        for message in self.messages {
            let role = match message.role.as_str() {
                "system" | "user" | "assistant" => message.role,
                // OpenAI's newer name for the system role.
                "developer" => "system".to_owned(),
                "tool" | "function" => {
                    return Err(ApiError::unsupported("messages", "a tool message"));
                }
                other => {
                    return Err(ApiError::invalid(
                        "messages",
                        format!("unknown role `{other}`: use system, user or assistant"),
                    ));
                }
            };
            if message
                .tool_calls
                .as_ref()
                .is_some_and(|v| !is_empty_collection(v))
            {
                return Err(ApiError::unsupported(
                    "messages",
                    "a message with tool calls",
                ));
            }
            let content = match message.content {
                Some(Content::Text(text)) => text,
                Some(Content::Parts(parts)) => {
                    let mut text = String::new();
                    for part in parts {
                        match (part.kind.as_str(), part.text) {
                            ("text", Some(t)) => text.push_str(&t),
                            (kind, _) => {
                                return Err(ApiError::unsupported(
                                    "messages",
                                    &format!("message content of type `{kind}`"),
                                ));
                            }
                        }
                    }
                    text
                }
                None => {
                    return Err(ApiError::invalid("messages", "a message has no content"));
                }
            };
            messages.push(ChatMessage { role, content });
        }

        let temperature = self.temperature.unwrap_or(1.0);
        if !(0.0..=2.0).contains(&temperature) {
            return Err(ApiError::invalid(
                "temperature",
                format!("temperature must be between 0 and 2, got {temperature}"),
            ));
        }
        let top_p = self.top_p.unwrap_or(1.0);
        if !(top_p > 0.0 && top_p <= 1.0) {
            return Err(ApiError::invalid(
                "top_p",
                format!("top_p must be above 0 and at most 1, got {top_p}"),
            ));
        }
        let max_tokens = match self.max_completion_tokens.or(self.max_tokens) {
            Some(0) => {
                return Err(ApiError::invalid(
                    "max_tokens",
                    "max_tokens must be at least 1",
                ));
            }
            Some(n) => Some(u32::try_from(n).unwrap_or(u32::MAX)),
            None => None,
        };
        let stop = match self.stop {
            None => Vec::new(),
            Some(Stop::One(s)) => vec![s],
            Some(Stop::Many(many)) => many,
        };
        if stop.len() > 4 || stop.iter().any(String::is_empty) {
            return Err(ApiError::invalid(
                "stop",
                "stop takes up to four strings, none of them empty",
            ));
        }
        Ok(ChatParams {
            model: self.model,
            messages,
            max_tokens,
            temperature: temperature as f32,
            top_p: top_p as f32,
            // Any 64 bits are a seed.
            seed: self.seed.map(|s| s as u64),
            stream: self.stream.unwrap_or(false),
            include_usage: self
                .stream_options
                .and_then(|o| o.include_usage)
                .unwrap_or(false),
            stop,
        })
    }
}

/// `usage` of a response.
#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
pub struct UsageBody {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
    pub prompt_tokens_details: PromptDetails,
}

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
pub struct PromptDetails {
    /// Prompt tokens that were not computed because their KV blocks were cached.
    pub cached_tokens: u32,
}

impl UsageBody {
    pub fn new(prompt: u32, cached: u32, completion: u32) -> UsageBody {
        UsageBody {
            prompt_tokens: prompt,
            completion_tokens: completion,
            total_tokens: prompt + completion,
            prompt_tokens_details: PromptDetails {
                cached_tokens: cached,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params(json: &str) -> Result<ChatParams, ApiError> {
        ChatRequest::parse(json.as_bytes())?.validate()
    }

    #[test]
    fn a_plain_request_takes_openais_defaults() {
        let p =
            params(r#"{"model": "m", "messages": [{"role": "user", "content": "Hi"}]}"#).unwrap();
        assert_eq!(p.model.as_deref(), Some("m"));
        assert_eq!(p.messages.len(), 1);
        assert_eq!(
            (p.messages[0].role.as_str(), p.messages[0].content.as_str()),
            ("user", "Hi")
        );
        assert_eq!((p.temperature, p.top_p), (1.0, 1.0));
        assert_eq!((p.max_tokens, p.seed), (None, None));
        assert!(!p.stream && !p.include_usage && p.stop.is_empty());
    }

    #[test]
    fn every_supported_field_is_read() {
        let p = params(
            r#"{"messages": [
                    {"role": "developer", "content": "Be brief."},
                    {"role": "user", "content": [{"type": "text", "text": "a"},
                                                 {"type": "text", "text": "b"}]}],
                "max_tokens": 7, "max_completion_tokens": 9, "temperature": 0, "top_p": 0.5,
                "seed": -1, "stream": true, "stream_options": {"include_usage": true},
                "stop": ["x", "y"], "n": 1, "user": "someone", "tools": [],
                "tool_choice": "none", "logprobs": false, "presence_penalty": 0,
                "response_format": {"type": "text"}, "something_new": {"a": 1}}"#,
        )
        .unwrap();
        assert_eq!(p.messages[0].role, "system");
        assert_eq!(p.messages[1].content, "ab");
        // The newer name wins.
        assert_eq!(p.max_tokens, Some(9));
        assert_eq!((p.temperature, p.top_p), (0.0, 0.5));
        assert_eq!(p.seed, Some(u64::MAX));
        assert!(p.stream && p.include_usage);
        assert_eq!(p.stop, ["x", "y"]);
        assert_eq!(
            params(r#"{"messages":[{"role":"user","content":"x"}],"stop":"s"}"#)
                .unwrap()
                .stop,
            ["s"]
        );
    }

    #[test]
    fn what_is_not_implemented_is_refused_by_name() {
        let user = r#""messages": [{"role": "user", "content": "x"}]"#;
        for (extra, param) in [
            (r#""tools": [{"type": "function"}]"#, "tools"),
            (r#""functions": [{"name": "f"}]"#, "tools"),
            (r#""tool_choice": "auto""#, "tool_choice"),
            (r#""n": 2"#, "n"),
            (r#""logprobs": true"#, "logprobs"),
            (r#""top_logprobs": 3"#, "logprobs"),
            (r#""logit_bias": {"5": 10}"#, "logit_bias"),
            (
                r#""response_format": {"type": "json_object"}"#,
                "response_format",
            ),
            (r#""presence_penalty": 0.5"#, "presence_penalty"),
            (r#""frequency_penalty": -1"#, "frequency_penalty"),
        ] {
            let err = params(&format!("{{{user}, {extra}}}")).unwrap_err();
            assert_eq!(err.status, StatusCode::BAD_REQUEST, "{extra}");
            assert_eq!(err.param, Some(param), "{extra}");
            assert_eq!(err.code, Some("unsupported_parameter"), "{extra}");
            assert!(err.message.contains("not supported"), "{}", err.message);
        }
        for messages in [
            r#"[{"role": "tool", "content": "x"}]"#,
            r#"[{"role": "assistant", "content": "x", "tool_calls": [{"id": "1"}]}]"#,
            r#"[{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}]"#,
        ] {
            let err = params(&format!(r#"{{"messages": {messages}}}"#)).unwrap_err();
            assert_eq!(err.code, Some("unsupported_parameter"), "{messages}");
        }
    }

    #[test]
    fn bad_values_are_refused() {
        let user = r#""messages": [{"role": "user", "content": "x"}]"#;
        for (extra, param) in [
            (r#""temperature": 2.5"#, "temperature"),
            (r#""temperature": -0.1"#, "temperature"),
            (r#""top_p": 0"#, "top_p"),
            (r#""top_p": 1.5"#, "top_p"),
            (r#""max_tokens": 0"#, "max_tokens"),
            (r#""stop": ["a", "b", "c", "d", "e"]"#, "stop"),
            (r#""stop": [""]"#, "stop"),
        ] {
            let err = params(&format!("{{{user}, {extra}}}")).unwrap_err();
            assert_eq!(
                (err.status, err.param),
                (StatusCode::BAD_REQUEST, Some(param)),
                "{extra}"
            );
            assert_eq!(err.kind, "invalid_request_error");
        }
        for body in [
            r#"{"messages": []}"#,
            r#"{"messages": [{"role": "wizard", "content": "x"}]}"#,
            r#"{"messages": [{"role": "assistant"}]}"#,
        ] {
            assert_eq!(params(body).unwrap_err().param, Some("messages"), "{body}");
        }
        for body in [
            "",
            "not json",
            "[]",
            r#"{"model": "m"}"#,
            r#"{"messages": "hi"}"#,
        ] {
            let err = params(body).unwrap_err();
            assert_eq!(
                (err.status, err.param),
                (StatusCode::BAD_REQUEST, Some("body")),
                "{body}"
            );
        }
    }

    #[test]
    fn an_error_has_openais_shape() {
        let err = ApiError::unsupported("n", "more than one choice");
        let body = err.body();
        assert_eq!(body["error"]["type"], "invalid_request_error");
        assert_eq!(body["error"]["param"], "n");
        assert_eq!(body["error"]["code"], "unsupported_parameter");
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap()
                .contains("not supported")
        );
        let usage = serde_json::to_value(UsageBody::new(10, 6, 5)).unwrap();
        assert_eq!(usage["total_tokens"], 15);
        assert_eq!(usage["prompt_tokens_details"]["cached_tokens"], 6);
    }
}
