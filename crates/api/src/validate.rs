//! Chat request validation and upstream body construction (field allowlist).
//!
//! Only documented, implemented fields are forwarded. Features we do not support return a
//! clear 400 instead of being silently ignored; harmless client metadata (e.g. `user`,
//! `metadata`, `store`) is dropped.
//!
//! Reasoning ("thinking") controls are forwarded to every backend: `reasoning_effort`,
//! `enable_thinking` and `chat_template_kwargs` (see [`parse_thinking`] and
//! [`ValidatedChat::upstream_body_for`]).
//!
//! Tool calling and constrained output (`tools`, `tool_choice`, `parallel_tool_calls`,
//! `response_format` other than text, `tool` messages, assistant `tool_calls`) are implemented by
//! LLMario's own engine only. [`parse_chat`] records them in [`ValidatedChat::native_only`] and
//! [`require_native`] refuses them for the other backends once the backend is known.

use llmario_core::{BackendKind, ResolvedProfile, RuntimeError};
use serde_json::{json, Map, Value};

/// Sampling / control fields forwarded verbatim when present.
const PASS_THROUGH: &[&str] = &[
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "stop",
    "seed",
    "presence_penalty",
    "frequency_penalty",
    "repetition_penalty",
];

/// Fields handled one by one in [`parse_chat`] (everything else outside [`PASS_THROUGH`] is
/// dropped).
const HANDLED: &[&str] = &[
    "model",
    "messages",
    "stream",
    "stream_options",
    "max_tokens",
    "max_completion_tokens",
    "n",
    "response_format",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "reasoning_effort",
    "enable_thinking",
    "chat_template_kwargs",
];

/// Chat-template variables the engine fills in itself; a client may not set them.
const RESERVED_TEMPLATE_VARS: &[&str] = &[
    "messages",
    "tools",
    "add_generation_prompt",
    "bos_token",
    "eos_token",
];
/// Limits on `chat_template_kwargs`: entries, name length, string-value length.
const MAX_TEMPLATE_VARS: usize = 16;
const MAX_TEMPLATE_NAME: usize = 64;
const MAX_TEMPLATE_STRING: usize = 256;

/// Fields that request a feature this release does not implement.
const UNSUPPORTED: &[(&str, &str)] = &[
    ("functions", "legacy function calling (use 'tools')"),
    ("function_call", "tool/function calling"),
    ("logprobs", "logprobs"),
    ("top_logprobs", "logprobs"),
    ("logit_bias", "logit_bias"),
    ("audio", "audio output"),
    ("modalities", "non-text modalities"),
    ("prediction", "predicted outputs"),
];

#[derive(Debug)]
pub struct ValidatedChat {
    pub model: String,
    pub stream: bool,
    pub client_wants_usage: bool,
    pub max_tokens: u64,
    pub approx_prompt_tokens: u64,
    /// Features in this request that only the native engine implements (empty = any backend).
    pub native_only: Vec<&'static str>,
    body: Map<String, Value>,
}

/// Refuse native-only features on the other backends.
pub fn require_native(v: &ValidatedChat, backend: BackendKind) -> Result<(), RuntimeError> {
    if v.native_only.is_empty() || backend == BackendKind::Native {
        return Ok(());
    }
    Err(RuntimeError::Unsupported(format!(
        "{} is supported only by LLMario's own engine, and this model is served by {backend}; \
         enable it with [backends.native] enabled = true (GGUF models of supported architectures)",
        v.native_only.join(" and ")
    )))
}

impl ValidatedChat {
    /// Body for the engine: allowlisted fields, engine-local `model`, usage always requested
    /// on streams (the gateway needs it for metrics and strips it if the client did not ask).
    pub fn upstream_body(&self, upstream_model: &str) -> Value {
        let mut b = self.body.clone();
        b.insert("model".into(), json!(upstream_model));
        b.insert("max_tokens".into(), json!(self.max_tokens));
        b.insert("stream".into(), json!(self.stream));
        if self.stream {
            b.insert("stream_options".into(), json!({"include_usage": true}));
        }
        Value::Object(b)
    }

    /// [`Self::upstream_body`] with the reasoning controls in the form `backend` takes.
    /// llama-server reads the OpenAI `reasoning_effort` field itself (and answers 400 with the
    /// levels the model's template knows when it is given another). MLX-LM and LLMario's engine
    /// only take template variables, so the level goes into `chat_template_kwargs` for them;
    /// LLMario's engine also reads `enable_thinking` at the top level (it decides from it where
    /// constrained output starts) and refuses fields it does not know.
    pub fn upstream_body_for(&self, upstream_model: &str, backend: BackendKind) -> Value {
        let mut b = self.upstream_body(upstream_model);
        if !matches!(backend, BackendKind::Mlx | BackendKind::Native) {
            return b;
        }
        if let Value::Object(o) = &mut b {
            if let Some(Value::String(effort)) = o.remove("reasoning_effort") {
                if !effort_is_off(&effort) {
                    let kw = o
                        .entry("chat_template_kwargs")
                        .or_insert_with(|| Value::Object(Map::new()));
                    if let Some(kw) = kw.as_object_mut() {
                        kw.entry("reasoning_effort")
                            .or_insert(Value::String(effort));
                    }
                }
            }
            let thinking = o
                .get("chat_template_kwargs")
                .and_then(|kw| kw.get("enable_thinking"))
                .and_then(Value::as_bool);
            if let (BackendKind::Native, Some(t)) = (backend, thinking) {
                o.insert("enable_thinking".into(), json!(t));
            }
        }
        b
    }
}

/// `reasoning_effort` values that switch reasoning off (OpenAI's "none"; Qwen's "off").
fn effort_is_off(effort: &str) -> bool {
    effort == "none" || effort == "off"
}

/// Reasoning ("thinking") controls. Accepted: `reasoning_effort` (OpenAI: a level name),
/// `enable_thinking` (the Qwen-style switch, a boolean) and `chat_template_kwargs` (variables
/// for the model's chat template, as llama.cpp, MLX-LM and LLMario's engine take them: up to
/// 16 booleans, numbers or short strings). Returns the fields to forward: `reasoning_effort`
/// as given, and one merged `chat_template_kwargs` in which a variable the client set wins over
/// the top-level `enable_thinking`, which wins over `reasoning_effort` "none" / "off"
/// (sent as `enable_thinking = false`, which every engine understands).
fn parse_thinking(obj: &Map<String, Value>) -> Result<Map<String, Value>, RuntimeError> {
    let mut kwargs = Map::new();
    if let Some(v) = obj.get("chat_template_kwargs").filter(|v| !v.is_null()) {
        let given = v
            .as_object()
            .ok_or_else(|| invalid("'chat_template_kwargs' must be an object"))?;
        if given.len() > MAX_TEMPLATE_VARS {
            return Err(invalid(format!(
                "'chat_template_kwargs' may hold at most {MAX_TEMPLATE_VARS} variables"
            )));
        }
        for (k, val) in given {
            let name_ok = !k.is_empty()
                && k.len() <= MAX_TEMPLATE_NAME
                && k.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_');
            if !name_ok {
                return Err(invalid(
                    "chat_template_kwargs: variable names are 1 to 64 letters, digits or underscores",
                ));
            }
            if RESERVED_TEMPLATE_VARS.contains(&k.as_str()) {
                return Err(invalid(format!(
                    "chat_template_kwargs.{k} is set by the engine and cannot be overridden"
                )));
            }
            let value_ok = match val {
                Value::Bool(_) | Value::Number(_) => true,
                Value::String(s) => s.len() <= MAX_TEMPLATE_STRING,
                _ => false,
            };
            if !value_ok {
                return Err(invalid(format!(
                    "chat_template_kwargs.{k} must be a boolean, a number or a string of at most {MAX_TEMPLATE_STRING} bytes"
                )));
            }
            if k == "enable_thinking" && !val.is_boolean() {
                return Err(invalid(
                    "chat_template_kwargs.enable_thinking must be true or false",
                ));
            }
            kwargs.insert(k.clone(), val.clone());
        }
    }
    if let Some(v) = obj.get("enable_thinking").filter(|v| !v.is_null()) {
        let on = v
            .as_bool()
            .ok_or_else(|| invalid("'enable_thinking' must be true or false"))?;
        kwargs.entry("enable_thinking").or_insert(Value::Bool(on));
    }
    let mut out = Map::new();
    if let Some(v) = obj.get("reasoning_effort").filter(|v| !v.is_null()) {
        let effort = v
            .as_str()
            .filter(|s| {
                !s.is_empty()
                    && s.len() <= 16
                    && s.bytes().all(|b| b.is_ascii_lowercase() || b == b'_')
            })
            .ok_or_else(|| {
                invalid("'reasoning_effort' must be a level name such as \"none\", \"low\", \"medium\" or \"high\"")
            })?;
        if effort_is_off(effort) {
            kwargs
                .entry("enable_thinking")
                .or_insert(Value::Bool(false));
        }
        out.insert("reasoning_effort".into(), json!(effort));
    }
    if !kwargs.is_empty() {
        out.insert("chat_template_kwargs".into(), Value::Object(kwargs));
    }
    Ok(out)
}

fn invalid(msg: impl Into<String>) -> RuntimeError {
    RuntimeError::InvalidRequest(msg.into())
}

/// Parse and check the client body. Profile-dependent limits are applied by [`check_limits`].
pub fn parse_chat(v: &Value) -> Result<ValidatedChat, RuntimeError> {
    let obj = v
        .as_object()
        .ok_or_else(|| invalid("request body must be a JSON object"))?;
    for (k, what) in UNSUPPORTED {
        if obj
            .get(*k)
            .is_some_and(|x| !x.is_null() && x != &json!([]) && x != &json!(false))
        {
            return Err(RuntimeError::Unsupported(format!(
                "'{k}' is not supported: {what} is not implemented in this release"
            )));
        }
    }
    let mut native_only: Vec<&'static str> = Vec::new();
    let mut extended = Map::new();
    if let Some(rf) = obj.get("response_format").filter(|x| !x.is_null()) {
        match rf.get("type").and_then(Value::as_str) {
            Some("text") => {}
            Some("json_object") | Some("json_schema") => {
                native_only.push("JSON mode / constrained output (response_format)");
                extended.insert("response_format".into(), rf.clone());
            }
            _ => {
                return Err(invalid(
                    "response_format.type must be text, json_object or json_schema",
                ))
            }
        }
    }
    if let Some(t) = obj.get("tools").filter(|x| !x.is_null()) {
        let arr = t
            .as_array()
            .ok_or_else(|| invalid("'tools' must be an array"))?;
        for (i, d) in arr.iter().enumerate() {
            let ok = match d.get("type").and_then(Value::as_str) {
                // Built-in tools the native engine runs itself (web access must be enabled).
                Some("web_search") | Some("web_fetch") => true,
                Some("function") => d
                    .pointer("/function/name")
                    .and_then(Value::as_str)
                    .is_some(),
                _ => false,
            };
            if !ok {
                return Err(invalid(format!(
                    "tools[{i}] must be {{\"type\":\"function\",\"function\":{{\"name\":...}}}}, {{\"type\":\"web_search\"}} or {{\"type\":\"web_fetch\"}}"
                )));
            }
        }
        if !arr.is_empty() {
            native_only.push("tool calling");
            extended.insert("tools".into(), t.clone());
            for k in ["tool_choice", "parallel_tool_calls"] {
                if let Some(v) = obj.get(k).filter(|v| !v.is_null()) {
                    extended.insert(k.into(), v.clone());
                }
            }
        }
    }
    if let Some(n) = obj.get("n").and_then(Value::as_u64) {
        if n != 1 {
            return Err(RuntimeError::Unsupported(
                "n > 1 is not supported; send separate requests".into(),
            ));
        }
    }

    let model = obj
        .get("model")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| invalid("'model' is required"))?
        .to_string();
    let stream = obj.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let client_wants_usage = v
        .pointer("/stream_options/include_usage")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let msgs = obj
        .get("messages")
        .and_then(Value::as_array)
        .filter(|m| !m.is_empty())
        .ok_or_else(|| invalid("'messages' must be a non-empty array"))?;
    let mut out_msgs = Vec::with_capacity(msgs.len());
    let mut prompt_chars = 0usize;
    for (i, m) in msgs.iter().enumerate() {
        let role = m
            .get("role")
            .and_then(Value::as_str)
            .ok_or_else(|| invalid(format!("messages[{i}].role is required")))?;
        match role {
            "system" | "developer" | "user" | "assistant" | "tool" => {}
            "function" => {
                return Err(RuntimeError::Unsupported(format!(
                    "messages[{i}]: role 'function' is the legacy function-calling API; use 'tool'"
                )))
            }
            other => return Err(invalid(format!("messages[{i}]: unknown role '{other}'"))),
        }
        let content = match m.get("content") {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Array(parts)) => {
                let mut text = String::new();
                for (j, p) in parts.iter().enumerate() {
                    match p.get("type").and_then(Value::as_str) {
                        Some("text") => text.push_str(p.get("text").and_then(Value::as_str).unwrap_or("")),
                        Some(t) => {
                            return Err(RuntimeError::Unsupported(format!(
                                "messages[{i}].content[{j}]: '{t}' input is not supported (text-only models in this release)"
                            )))
                        }
                        None => return Err(invalid(format!("messages[{i}].content[{j}].type is required"))),
                    }
                }
                text
            }
            Some(Value::Null) | None if role == "assistant" => String::new(),
            _ => {
                return Err(invalid(format!(
                    "messages[{i}].content must be a string or an array of text parts"
                )))
            }
        };
        prompt_chars += content.len();
        // `developer` is the newer name for `system`; engines' chat templates expect `system`.
        let role = if role == "developer" { "system" } else { role };
        let mut out = json!({"role": role, "content": content});
        if role == "tool" {
            let id = m
                .get("tool_call_id")
                .and_then(Value::as_str)
                .ok_or_else(|| invalid(format!("messages[{i}].tool_call_id is required")))?;
            out["tool_call_id"] = json!(id);
            if !native_only.contains(&"tool calling") {
                native_only.push("tool calling");
            }
        }
        if let Some(calls) = m.get("tool_calls").filter(|t| !t.is_null()) {
            let arr = calls
                .as_array()
                .ok_or_else(|| invalid(format!("messages[{i}].tool_calls must be an array")))?;
            for (j, c) in arr.iter().enumerate() {
                let name = c.pointer("/function/name").and_then(Value::as_str);
                let args = c.pointer("/function/arguments");
                if role != "assistant"
                    || name.is_none()
                    || !args.is_some_and(|a| a.is_string() || a.is_object())
                {
                    return Err(invalid(format!(
                        "messages[{i}].tool_calls[{j}] must be an assistant tool call with function.name and function.arguments"
                    )));
                }
                prompt_chars +=
                    name.unwrap_or("").len() + args.map(|a| a.to_string().len()).unwrap_or(0);
            }
            if !arr.is_empty() {
                out["tool_calls"] = calls.clone();
                if !native_only.contains(&"tool calling") {
                    native_only.push("tool calling");
                }
            }
        }
        out_msgs.push(out);
    }

    let max_tokens = obj
        .get("max_completion_tokens")
        .or_else(|| obj.get("max_tokens"))
        .filter(|v| !v.is_null())
        .map(|v| {
            v.as_u64()
                .filter(|n| *n > 0)
                .ok_or_else(|| invalid("max_tokens must be a positive integer"))
        })
        .transpose()?
        .unwrap_or(0);

    let mut body = Map::new();
    body.insert("messages".into(), Value::Array(out_msgs));
    body.extend(extended);
    for k in PASS_THROUGH {
        if let Some(v) = obj.get(*k).filter(|v| !v.is_null()) {
            body.insert((*k).into(), v.clone());
        }
    }
    if let Some(t) = body.get("temperature").and_then(Value::as_f64) {
        if !(0.0..=2.0).contains(&t) {
            return Err(invalid("temperature must be between 0 and 2"));
        }
    }
    body.extend(parse_thinking(obj)?);
    for k in obj.keys() {
        if !HANDLED.contains(&k.as_str()) && !PASS_THROUGH.contains(&k.as_str()) {
            tracing::debug!(field = %k, "dropping unrecognised request field");
        }
    }

    Ok(ValidatedChat {
        model,
        stream,
        client_wants_usage,
        max_tokens,
        // ~4 bytes/token for English; an estimate used only to reject clear overflows early.
        approx_prompt_tokens: (prompt_chars / 4) as u64,
        native_only,
        body,
    })
}

/// Apply per-engine limits: default/cap `max_tokens`, reject prompts that cannot fit.
pub fn check_limits(v: &mut ValidatedChat, profile: &ResolvedProfile) -> Result<(), RuntimeError> {
    let ctx = profile.ctx_per_slot as u64;
    if v.approx_prompt_tokens >= ctx {
        return Err(RuntimeError::ContextOverflow(format!(
            "prompt is roughly {} tokens but each request may use {ctx} tokens with the '{}' profile; shorten the prompt or restart with a larger --context",
            v.approx_prompt_tokens, profile.kind
        )));
    }
    if v.max_tokens == 0 {
        v.max_tokens = (profile.default_max_tokens as u64).min(ctx - v.approx_prompt_tokens);
    }
    if v.max_tokens > ctx {
        return Err(RuntimeError::ContextOverflow(format!(
            "max_tokens {} exceeds the per-request context of {ctx} tokens",
            v.max_tokens
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use llmario_core::ProfileKind;

    fn ok(v: Value) -> ValidatedChat {
        parse_chat(&v).unwrap()
    }
    fn code(v: Value) -> &'static str {
        parse_chat(&v).unwrap_err().code()
    }

    #[test]
    fn minimal_request_and_allowlist() {
        let v = ok(json!({
            "model": "m", "messages": [{"role": "developer", "content": "be brief"}, {"role": "user", "content": "hi"}],
            "temperature": 0.2, "user": "abc", "draft_model": "evil/repo", "adapters": "x", "metadata": {}
        }));
        let up = v.upstream_body("default_model");
        assert_eq!(
            up["model"], "default_model",
            "client model never reaches the engine"
        );
        assert!(
            up.get("draft_model").is_none()
                && up.get("adapters").is_none()
                && up.get("user").is_none()
        );
        assert_eq!(up["temperature"], 0.2);
        assert_eq!(up["messages"][0]["role"], "system");
        assert!(up.get("stream_options").is_none());
    }

    #[test]
    fn text_parts_are_flattened() {
        let v = ok(
            json!({"model": "m", "messages": [{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}]}),
        );
        assert_eq!(v.upstream_body("x")["messages"][0]["content"], "ab");
    }

    #[test]
    fn native_only_features_are_recorded_and_refused_elsewhere() {
        let tools = json!([{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]);
        let v = ok(
            json!({"model": "m", "messages": [{"role":"user","content":"x"}], "tools": tools, "tool_choice": "required"}),
        );
        assert_eq!(v.native_only, vec!["tool calling"]);
        let up = v.upstream_body("e");
        assert_eq!(up["tools"], tools);
        assert_eq!(up["tool_choice"], "required");
        assert!(require_native(&v, BackendKind::Native).is_ok());
        assert_eq!(
            require_native(&v, BackendKind::LlamaCpp)
                .unwrap_err()
                .code(),
            "unsupported_feature"
        );
        assert_eq!(
            require_native(&v, BackendKind::Mlx).unwrap_err().code(),
            "unsupported_feature"
        );

        // Tool round trip: assistant tool_calls and a tool result are kept for the engine.
        let v = ok(json!({"model": "m", "messages": [
            {"role": "user", "content": "w?"},
            {"role": "assistant", "content": null, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "18C"}
        ]}));
        let up = v.upstream_body("e");
        assert_eq!(
            up["messages"][1]["tool_calls"][0]["function"]["name"],
            "get_weather"
        );
        assert_eq!(up["messages"][2]["tool_call_id"], "c1");
        assert_eq!(v.native_only, vec!["tool calling"]);
        assert_eq!(
            code(json!({"model": "m", "messages": [{"role":"tool","content":"x"}]})),
            "invalid_request",
            "tool_call_id is required"
        );

        let v = ok(
            json!({"model": "m", "messages": [{"role":"user","content":"x"}], "response_format": {"type":"json_object"}}),
        );
        assert_eq!(
            v.upstream_body("e")["response_format"]["type"],
            "json_object"
        );
        assert!(require_native(&v, BackendKind::LlamaCpp).is_err());

        // Built-in web tools are native-only tool calling too.
        let v = ok(
            json!({"model": "m", "messages": [{"role":"user","content":"x"}], "tools": [{"type": "web_search"}, {"type": "web_fetch"}]}),
        );
        assert_eq!(v.native_only, vec!["tool calling"]);
        assert_eq!(v.upstream_body("e")["tools"][0]["type"], "web_search");
        assert_eq!(
            code(
                json!({"model": "m", "messages": [{"role":"user","content":"x"}], "tools": [{"type": "computer_use"}]})
            ),
            "invalid_request"
        );

        // Plain requests stay valid everywhere.
        let v = ok(
            json!({"model": "m", "messages": [{"role":"user","content":"x"}], "tools": [], "response_format": {"type":"text"}}),
        );
        assert!(v.native_only.is_empty());
        assert!(require_native(&v, BackendKind::LlamaCpp).is_ok());
        assert!(v.upstream_body("e").get("tools").is_none());
    }

    #[test]
    fn unsupported_features_are_explicit() {
        assert_eq!(
            code(
                json!({"model": "m", "messages": [{"role":"user","content":"x"}], "functions": [{"name":"f"}]})
            ),
            "unsupported_feature"
        );
        assert_eq!(
            code(
                json!({"model": "m", "messages": [{"role":"user","content":"x"}], "tools": [{"type":"function"}]})
            ),
            "invalid_request"
        );
        assert_eq!(
            code(
                json!({"model": "m", "messages": [{"role":"user","content":[{"type":"image_url","image_url":{"url":"x"}}]}]})
            ),
            "unsupported_feature"
        );
        assert_eq!(
            code(json!({"model": "m", "messages": [{"role":"user","content":"x"}], "n": 2})),
            "unsupported_feature"
        );
        // Empty tools array / text response_format are fine.
        ok(
            json!({"model": "m", "messages": [{"role":"user","content":"x"}], "tools": [], "response_format": {"type":"text"}}),
        );
    }

    #[test]
    fn malformed_requests() {
        assert_eq!(code(json!([])), "invalid_request");
        assert_eq!(
            code(json!({"messages": [{"role":"user","content":"x"}]})),
            "invalid_request"
        );
        assert_eq!(
            code(json!({"model": "m", "messages": []})),
            "invalid_request"
        );
        assert_eq!(
            code(json!({"model": "m", "messages": [{"role":"wizard","content":"x"}]})),
            "invalid_request"
        );
        assert_eq!(
            code(
                json!({"model": "m", "messages": [{"role":"user","content":"x"}], "max_tokens": 0})
            ),
            "invalid_request"
        );
        assert_eq!(
            code(
                json!({"model": "m", "messages": [{"role":"user","content":"x"}], "temperature": 7})
            ),
            "invalid_request"
        );
    }

    #[test]
    fn streaming_always_requests_usage_upstream() {
        let v =
            ok(json!({"model": "m", "stream": true, "messages": [{"role":"user","content":"x"}]}));
        assert!(!v.client_wants_usage);
        assert_eq!(
            v.upstream_body("x")["stream_options"]["include_usage"],
            true
        );
    }

    #[test]
    fn limits() {
        let p = ResolvedProfile::resolve(ProfileKind::Latency, Some(1024));
        let mut v = ok(json!({"model": "m", "messages": [{"role":"user","content":"x"}]}));
        check_limits(&mut v, &p).unwrap();
        assert_eq!(v.max_tokens, 1024, "default capped to remaining context");
        let mut long =
            ok(json!({"model": "m", "messages": [{"role":"user","content":"x".repeat(8000)}]}));
        assert_eq!(
            check_limits(&mut long, &p).unwrap_err().code(),
            "context_length_exceeded"
        );
        let mut big = ok(
            json!({"model": "m", "max_tokens": 5000, "messages": [{"role":"user","content":"x"}]}),
        );
        assert_eq!(
            check_limits(&mut big, &p).unwrap_err().code(),
            "context_length_exceeded"
        );
    }
    fn chat(extra: Value) -> Value {
        let mut v = json!({"model": "m", "messages": [{"role": "user", "content": "x"}]});
        for (k, x) in extra.as_object().unwrap() {
            v[k] = x.clone();
        }
        v
    }

    #[test]
    fn reasoning_controls_are_forwarded() {
        // Without them nothing is added.
        let plain = ok(chat(json!({}))).upstream_body("e");
        assert!(
            plain.get("chat_template_kwargs").is_none() && plain.get("reasoning_effort").is_none()
        );

        // Template variables go through as given; llama-server also gets the effort as it is.
        let v = ok(chat(json!({
            "reasoning_effort": "low",
            "chat_template_kwargs": {"enable_thinking": true, "preserve_thinking": false, "budget": 512, "style": "brief"}
        })));
        let up = v.upstream_body_for("e", BackendKind::LlamaCpp);
        assert_eq!(up["reasoning_effort"], "low");
        assert_eq!(
            up["chat_template_kwargs"],
            json!({"enable_thinking": true, "preserve_thinking": false, "budget": 512, "style": "brief"})
        );
        assert!(up.get("enable_thinking").is_none());

        // "none" / "off" also switch thinking off through the template variable.
        for off in ["none", "off"] {
            let up = ok(chat(json!({"reasoning_effort": off})))
                .upstream_body_for("e", BackendKind::LlamaCpp);
            assert_eq!(up["reasoning_effort"], off);
            assert_eq!(
                up["chat_template_kwargs"],
                json!({"enable_thinking": false})
            );
        }

        // The Qwen-style top-level switch becomes a template variable.
        let up = ok(chat(json!({"enable_thinking": false})))
            .upstream_body_for("e", BackendKind::LlamaCpp);
        assert_eq!(
            up["chat_template_kwargs"],
            json!({"enable_thinking": false})
        );
        assert!(up.get("enable_thinking").is_none());

        // Precedence: an explicit variable, then the top-level switch, then the effort.
        let up = ok(chat(json!({
            "reasoning_effort": "none", "enable_thinking": false,
            "chat_template_kwargs": {"enable_thinking": true}
        })))
        .upstream_body("e");
        assert_eq!(up["chat_template_kwargs"]["enable_thinking"], true);
        let up = ok(chat(
            json!({"reasoning_effort": "none", "enable_thinking": true}),
        ))
        .upstream_body("e");
        assert_eq!(up["chat_template_kwargs"]["enable_thinking"], true);

        // null means "not given".
        let up = ok(chat(json!({"reasoning_effort": null, "enable_thinking": null, "chat_template_kwargs": null})))
            .upstream_body("e");
        assert!(up.get("chat_template_kwargs").is_none() && up.get("reasoning_effort").is_none());
    }

    #[test]
    fn reasoning_controls_per_backend() {
        let v = ok(chat(
            json!({"reasoning_effort": "high", "chat_template_kwargs": {"enable_thinking": true}}),
        ));
        // MLX-LM and LLMario's engine take the level as a template variable only.
        for backend in [BackendKind::Mlx, BackendKind::Native] {
            let up = v.upstream_body_for("e", backend);
            assert!(up.get("reasoning_effort").is_none(), "{backend}");
            assert_eq!(
                up["chat_template_kwargs"],
                json!({"enable_thinking": true, "reasoning_effort": "high"}),
                "{backend}"
            );
        }
        // LLMario's engine also reads the switch at the top level; MLX-LM does not get it there.
        assert_eq!(
            v.upstream_body_for("e", BackendKind::Native)["enable_thinking"],
            true
        );
        assert!(v
            .upstream_body_for("e", BackendKind::Mlx)
            .get("enable_thinking")
            .is_none());

        // "none" is expressed by the switch alone; a variable the client set is kept.
        let off = ok(chat(json!({"reasoning_effort": "none"})));
        let up = off.upstream_body_for("e", BackendKind::Native);
        assert!(up.get("reasoning_effort").is_none());
        assert_eq!(
            up["chat_template_kwargs"],
            json!({"enable_thinking": false})
        );
        assert_eq!(up["enable_thinking"], false);
        let own = ok(chat(
            json!({"reasoning_effort": "high", "chat_template_kwargs": {"reasoning_effort": "low"}}),
        ));
        assert_eq!(
            own.upstream_body_for("e", BackendKind::Mlx)["chat_template_kwargs"]
                ["reasoning_effort"],
            "low"
        );

        // The mock engine gets what llama-server gets; a request without controls is unchanged.
        assert_eq!(
            v.upstream_body_for("e", BackendKind::Mock),
            v.upstream_body("e")
        );
        let plain = ok(chat(json!({"temperature": 0.5})));
        for backend in [
            BackendKind::LlamaCpp,
            BackendKind::Mlx,
            BackendKind::Native,
            BackendKind::Mock,
        ] {
            assert_eq!(
                plain.upstream_body_for("e", backend),
                plain.upstream_body("e"),
                "{backend}"
            );
        }
    }

    #[test]
    fn reasoning_controls_are_checked() {
        for bad in [
            json!({"reasoning_effort": 3}),
            json!({"reasoning_effort": ""}),
            json!({"reasoning_effort": "High"}),
            json!({"reasoning_effort": "a".repeat(17)}),
            json!({"enable_thinking": "no"}),
            json!({"chat_template_kwargs": "enable_thinking=false"}),
            json!({"chat_template_kwargs": {"enable_thinking": "false"}}),
            json!({"chat_template_kwargs": {"x": {"nested": 1}}}),
            json!({"chat_template_kwargs": {"x": [1, 2]}}),
            json!({"chat_template_kwargs": {"x": null}}),
            json!({"chat_template_kwargs": {"x": "y".repeat(257)}}),
            json!({"chat_template_kwargs": {"bad name": true}}),
            json!({"chat_template_kwargs": {"": true}}),
            json!({"chat_template_kwargs": {"n".repeat(65): true}}),
            json!({"chat_template_kwargs": {"messages": "x"}}),
            json!({"chat_template_kwargs": {"tools": "x"}}),
            json!({"chat_template_kwargs": {"add_generation_prompt": false}}),
        ] {
            assert_eq!(code(chat(bad.clone())), "invalid_request", "{bad}");
        }
        let many: Map<String, Value> = (0..17).map(|i| (format!("v{i}"), json!(i))).collect();
        assert_eq!(
            code(chat(json!({"chat_template_kwargs": many}))),
            "invalid_request"
        );
        let most: Map<String, Value> = (0..16).map(|i| (format!("v{i}"), json!(i))).collect();
        ok(chat(json!({"chat_template_kwargs": most})));
        ok(chat(
            json!({"chat_template_kwargs": {"x": "y".repeat(256), "n".repeat(64): 1.5}}),
        ));
        ok(chat(json!({"chat_template_kwargs": {}})));
    }
}
