//! Engine configuration: the tunables `CLAUDE.md` names, with its defaults.

use crate::error::{EngineError, Result};
use serde::{Deserialize, Serialize};

/// KV block sizes the engine supports, in tokens (`CLAUDE.md` §5.1).
pub const KV_BLOCK_TOKENS: [u32; 2] = [16, 32];

/// Occupancy thresholds of a KV tier, in percent of its blocks (`CLAUDE.md` §5.1).
///
/// Percentages are integers so that the comparison against a block count is exact.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Watermarks {
    /// Eviction pauses once occupancy falls to this.
    pub low_pct: u8,
    /// Background demotion (tier 0 → 1 → 2) starts at this.
    pub high_pct: u8,
    /// Blocks mirrored on NVMe are dropped at once at this, then the lowest-priority sequence is
    /// preempted.
    pub critical_pct: u8,
}

impl Default for Watermarks {
    fn default() -> Self {
        Watermarks {
            low_pct: 70,
            high_pct: 85,
            critical_pct: 95,
        }
    }
}

impl Watermarks {
    pub fn validate(&self) -> Result<()> {
        let ordered = 0 < self.low_pct
            && self.low_pct < self.high_pct
            && self.high_pct < self.critical_pct
            && self.critical_pct <= 100;
        if ordered {
            Ok(())
        } else {
            Err(EngineError::Config(format!(
                "watermarks must satisfy 0 < low < high < critical <= 100, got {} / {} / {}",
                self.low_pct, self.high_pct, self.critical_pct
            )))
        }
    }

    /// Whether `used` of `total` blocks is at or above `pct` percent.
    pub fn reached(used: u64, total: u64, pct: u8) -> bool {
        // u128 so that neither product can overflow.
        u128::from(used) * 100 >= u128::from(total) * u128::from(pct)
    }
}

/// N-gram lookahead speculation (`CLAUDE.md` §7, Phase 4): a draft of the next tokens is taken
/// from an earlier place in the sequence where the same tokens occurred, and the model checks
/// the whole draft in one batch. Output is the same with it on or off; only speed changes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SpeculationConfig {
    /// Off by default: a rejected draft costs batch rows that produced nothing.
    pub enabled: bool,
    /// Tokens that must repeat before a draft is taken from what followed them.
    pub ngram: u32,
    /// Longest draft, in tokens.
    pub max_draft: u32,
    /// A sequence stops drafting while fewer than this percentage of its recent draft tokens
    /// were accepted.
    pub min_acceptance_pct: u8,
}

impl Default for SpeculationConfig {
    fn default() -> Self {
        SpeculationConfig {
            enabled: false,
            ngram: 3,
            max_draft: 8,
            min_acceptance_pct: 50,
        }
    }
}

impl SpeculationConfig {
    pub fn validate(&self) -> Result<()> {
        if self.ngram == 0 || self.max_draft == 0 || self.min_acceptance_pct > 100 {
            return Err(EngineError::Config(format!(
                "speculation needs ngram >= 1, max_draft >= 1 and min_acceptance_pct <= 100, got \
                 {} / {} / {}",
                self.ngram, self.max_draft, self.min_acceptance_pct
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EngineConfig {
    /// Tokens per KV block: 16 (default) or 32.
    pub kv_block_tokens: u32,
    pub watermarks: Watermarks,
    /// Largest number of prompt tokens one sequence contributes to a single batch.
    pub max_prefill_chunk: u32,
    /// Most tokens in one batch, prefill and decode together.
    pub max_batch_tokens: u32,
    /// Most rows in one batch. A decoding sequence takes one row, and one more per drafted
    /// token.
    pub max_batch_rows: u32,
    /// Longest sequence, in tokens (prompt and output together).
    pub max_context: u32,
    /// Most sequences computed at once. Further requests wait in a queue.
    pub max_running: u32,
    /// Waiting requests that are begun ahead of their turn, so that the blocks of their prompt
    /// that are on NVMe are read back while the running sequences compute.
    pub admission_lookahead: u32,
    /// Most requests waiting for a turn. One more is refused.
    pub max_queued: u32,
    pub speculation: SpeculationConfig,
}

impl Default for EngineConfig {
    fn default() -> Self {
        EngineConfig {
            kv_block_tokens: 16,
            watermarks: Watermarks::default(),
            max_prefill_chunk: 512,
            max_batch_tokens: 512 + 64,
            max_batch_rows: 64,
            max_context: 4096,
            max_running: 16,
            admission_lookahead: 4,
            max_queued: 256,
            speculation: SpeculationConfig::default(),
        }
    }
}

impl EngineConfig {
    /// Parses a JSON object. Absent keys take their defaults, unknown keys are an error, and the
    /// result is validated.
    pub fn from_json_str(json: &str) -> Result<Self> {
        let value: serde_json::Value =
            serde_json::from_str(json).map_err(|e| EngineError::Config(e.to_string()))?;
        // serde also accepts a JSON array for a struct (fields by position), so `[]` would
        // otherwise parse as "all defaults". Only objects are configuration.
        let nested_is_object = |key: &str| value.get(key).is_none_or(serde_json::Value::is_object);
        if !value.is_object() || !nested_is_object("watermarks") || !nested_is_object("speculation")
        {
            return Err(EngineError::Config(
                "the configuration, its `watermarks` and its `speculation` must be JSON objects"
                    .into(),
            ));
        }
        let config: EngineConfig =
            serde_json::from_value(value).map_err(|e| EngineError::Config(e.to_string()))?;
        config.validate()?;
        Ok(config)
    }

    pub fn validate(&self) -> Result<()> {
        let bad = |reason: String| Err(EngineError::Config(reason));
        if !KV_BLOCK_TOKENS.contains(&self.kv_block_tokens) {
            return bad(format!(
                "kv_block_tokens must be 16 or 32, got {}",
                self.kv_block_tokens
            ));
        }
        if self.max_prefill_chunk == 0 {
            return bad("max_prefill_chunk must be at least 1".into());
        }
        if self.max_batch_tokens == 0
            || self.max_batch_rows == 0
            || self.max_running == 0
            || self.max_queued == 0
        {
            return bad(
                "max_batch_tokens, max_batch_rows, max_running and max_queued must be at least 1"
                    .into(),
            );
        }
        if self.max_context < 2 {
            return bad(format!(
                "max_context must be at least 2 (one prompt token and one of output), got {}",
                self.max_context
            ));
        }
        self.speculation.validate()?;
        self.watermarks.validate()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_match_the_spec() {
        let c = EngineConfig::default();
        assert_eq!(c.kv_block_tokens, 16);
        assert_eq!(c.max_prefill_chunk, 512);
        assert!(!c.speculation.enabled);
        assert_eq!(
            (
                c.watermarks.low_pct,
                c.watermarks.high_pct,
                c.watermarks.critical_pct
            ),
            (70, 85, 95)
        );
        c.validate().unwrap();
    }

    #[test]
    fn json_overrides_and_defaults() {
        let c = EngineConfig::from_json_str("{}").unwrap();
        assert_eq!(c, EngineConfig::default());
        let c = EngineConfig::from_json_str(
            r#"{"kv_block_tokens": 32, "watermarks": {"high_pct": 80}}"#,
        )
        .unwrap();
        assert_eq!(c.kv_block_tokens, 32);
        assert_eq!(c.watermarks.high_pct, 80);
        assert_eq!(c.watermarks.low_pct, 70);
        assert_eq!(c.max_prefill_chunk, 512);
        let c = EngineConfig::from_json_str(
            r#"{"max_running": 4, "speculation": {"enabled": true, "max_draft": 5}}"#,
        )
        .unwrap();
        assert_eq!(c.max_running, 4);
        assert_eq!(c.max_batch_rows, 64);
        assert!(c.speculation.enabled);
        assert_eq!((c.speculation.ngram, c.speculation.max_draft), (3, 5));
    }

    #[test]
    fn invalid_values_are_refused() {
        for json in [
            r#"{"kv_block_tokens": 24}"#,
            r#"{"max_prefill_chunk": 0}"#,
            r#"{"watermarks": {"low_pct": 90}}"#,
            r#"{"watermarks": {"critical_pct": 101}}"#,
            r#"{"watermarks": {"low_pct": 0}}"#,
            r#"{"kv_block_token": 16}"#,
            r#"[]"#,
            r#"{"watermarks": []}"#,
            r#"{"watermarks": [60, 80, 90]}"#,
            r#"{"max_batch_rows": 0}"#,
            r#"{"max_running": 0}"#,
            r#"{"max_queued": 0}"#,
            r#"{"max_context": 1}"#,
            r#"{"speculation": []}"#,
            r#"{"speculation": {"ngram": 0}}"#,
            r#"{"speculation": {"max_draft": 0}}"#,
            r#"{"speculation": {"min_acceptance_pct": 101}}"#,
            r#"{"speculation": {"draft": 4}}"#,
            r#"not json"#,
        ] {
            let err = EngineConfig::from_json_str(json).unwrap_err();
            assert!(matches!(err, EngineError::Config(_)), "{json}: {err}");
        }
    }

    #[test]
    fn watermark_comparison_is_exact() {
        // 85 % of 1,000 blocks is 850.
        assert!(!Watermarks::reached(849, 1000, 85));
        assert!(Watermarks::reached(850, 1000, 85));
        // 70 % of 3 blocks is 2.1, so 2 is below and 3 is above.
        assert!(!Watermarks::reached(2, 3, 70));
        assert!(Watermarks::reached(3, 3, 70));
        assert!(Watermarks::reached(u64::MAX, u64::MAX, 100));
        assert!(Watermarks::reached(0, 0, 95));
    }
}
