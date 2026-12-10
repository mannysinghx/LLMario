//! Execution-path selection: which installed variant and which backend serve a request.
//!
//! Rules (no silent substitution):
//! - An exact model id is served by the backend for its format, or refused with the reason.
//! - A family name (e.g. `qwen3-1.7b`) picks among installed variants: the configured
//!   `backends.prefer` first, then MLX on Apple Silicon, then llama.cpp, except that when two or
//!   more installed variants have decode speeds measured on this computer (`bench`), the faster
//!   one goes first. The chosen concrete id is reported back in the response `model` field and
//!   headers.

use crate::adapter::BackendStatus;
use crate::autotune::Autotune;
use llmario_core::{BackendKind, Config, ModelFormat, ProfileKind, ResolvedProfile, RuntimeError};
use llmario_hardware::HardwareReport;
use llmario_registry::{ModelEntry, Registry};
use std::collections::HashMap;

#[derive(Clone, Debug)]
pub struct Selection {
    pub model: ModelEntry,
    pub backend: BackendKind,
    pub profile: ResolvedProfile,
    pub reason: String,
}

pub fn backend_for(format: ModelFormat) -> BackendKind {
    match format {
        ModelFormat::Gguf => BackendKind::LlamaCpp,
        ModelFormat::Mlx => BackendKind::Mlx,
        ModelFormat::Mock => BackendKind::Mock,
    }
}

/// The backend that serves a specific installed model: GGUF goes to LLMario's own engine when
/// it is enabled, available and reports support for the model's architecture (and llama.cpp is
/// not explicitly preferred); everything else follows [`backend_for`].
pub fn backend_of(
    m: &ModelEntry,
    statuses: &HashMap<BackendKind, BackendStatus>,
    cfg: &Config,
) -> BackendKind {
    let b = backend_for(m.format);
    if b == BackendKind::LlamaCpp && cfg.backends.prefer != Some(BackendKind::LlamaCpp) {
        if let Some(s) = statuses.get(&BackendKind::Native) {
            let arch_ok = m
                .architecture
                .as_deref()
                .is_some_and(|a| s.supports_architecture(a) == Some(true));
            if s.available && arch_ok {
                return BackendKind::Native;
            }
        }
    }
    b
}

/// Clamp the profile to what the model supports.
pub fn effective_profile(
    kind: ProfileKind,
    ctx_override: Option<u32>,
    model: &ModelEntry,
) -> ResolvedProfile {
    let mut p = ResolvedProfile::resolve(kind, ctx_override);
    if let Some(max) = model.shape.as_ref().and_then(|s| s.context_max) {
        if max > 0 && p.ctx_per_slot > max {
            p.ctx_per_slot = max;
        }
    }
    p
}

pub fn select(
    name: &str,
    registry: &Registry,
    statuses: &HashMap<BackendKind, BackendStatus>,
    hw: &HardwareReport,
    cfg: &Config,
    profile: ProfileKind,
) -> Result<Selection, RuntimeError> {
    select_measured(
        name,
        registry,
        statuses,
        hw,
        cfg,
        profile,
        &Autotune::default(),
    )
}

/// [`select`], but when no engine preference is configured and two or more installed variants
/// have plain decode speeds measured on this computer (`tuned`), the faster one goes first.
/// A single measurement never reorders anything.
pub fn select_measured(
    name: &str,
    registry: &Registry,
    statuses: &HashMap<BackendKind, BackendStatus>,
    hw: &HardwareReport,
    cfg: &Config,
    profile: ProfileKind,
    tuned: &Autotune,
) -> Result<Selection, RuntimeError> {
    let candidates = registry.resolve(name);
    if candidates.is_empty() {
        return Err(RuntimeError::ModelNotFound(name.to_string()));
    }
    let exact = candidates.len() == 1 && candidates[0].id == name;

    let rank = |m: &ModelEntry| -> u8 {
        let b = backend_of(m, statuses, cfg);
        if cfg.backends.prefer == Some(b) {
            0
        } else if hw.apple_silicon && b == BackendKind::Mlx {
            1
        } else if b == BackendKind::LlamaCpp {
            2
        } else {
            3
        }
    };
    let mut sorted: Vec<&ModelEntry> = candidates;
    sorted.sort_by_key(|m| (rank(m), m.id.clone()));
    let mut by_measurement = false;
    if cfg.backends.prefer.is_none() {
        let fp = hw.fingerprint();
        let speed = |m: &ModelEntry| {
            tuned.family_speed(&fp, &[m.id.as_str()], backend_of(m, statuses, cfg))
        };
        let measured: Vec<(usize, f64)> = sorted
            .iter()
            .enumerate()
            .filter_map(|(i, m)| speed(m).map(|s| (i, s)))
            .collect();
        if measured.len() >= 2 {
            // Reorder only the measured candidates, within the positions they already hold.
            let slots: Vec<usize> = measured.iter().map(|(i, _)| *i).collect();
            let mut fastest = measured.clone();
            fastest.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let reordered: Vec<&ModelEntry> = fastest.iter().map(|(i, _)| sorted[*i]).collect();
            by_measurement = reordered.first() != slots.first().map(|i| &sorted[*i]);
            for (slot, m) in slots.into_iter().zip(reordered) {
                sorted[slot] = m;
            }
        }
    }

    let mut rejected = Vec::new();
    for m in sorted {
        let backend = backend_of(m, statuses, cfg);
        match statuses.get(&backend) {
            Some(s) if s.available => {
                // A model pulled from the catalog keeps its catalog id.
                let min_build = llmario_registry::Catalog::shared()
                    .get(&m.id)
                    .and_then(|c| c.min_llamacpp_build);
                if let (Some(have), Some(min)) = (s.too_old_for(min_build), min_build) {
                    rejected.push(format!(
                        "{} needs llama.cpp build {min} or newer, and yours is build {have}; update the engine",
                        m.id
                    ));
                    continue;
                }
                if let Some(arch) = m.architecture.as_deref() {
                    if s.supports_architecture(arch) == Some(false) {
                        rejected.push(format!(
                            "{} uses the '{arch}' architecture, which your {backend} ({}) cannot load; update the engine",
                            m.id,
                            s.version.as_deref().unwrap_or("unknown version")
                        ));
                        continue;
                    }
                }
                let reason = if exact {
                    format!("{} requested explicitly → {backend}", m.id)
                } else {
                    format!(
                        "family '{name}' → {} via {backend} ({})",
                        m.id,
                        if by_measurement {
                            "fastest measured on this computer"
                        } else {
                            "ranked by preference/hardware"
                        }
                    )
                };
                return Ok(Selection {
                    profile: effective_profile(profile, cfg.runtime.context, m),
                    model: m.clone(),
                    backend,
                    reason,
                });
            }
            Some(s) => rejected.push(format!("{} needs {backend}: {}", m.id, s.detail)),
            None => rejected.push(format!(
                "{} needs {backend}, which this build does not include",
                m.id
            )),
        }
    }
    Err(RuntimeError::BackendUnavailable(format!(
        "no available backend can serve '{name}': {}. Run `{} doctor`.",
        rejected.join("; "),
        llmario_core::APP_NAME
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::tests::{hw, model};

    fn status(kind: BackendKind, available: bool) -> (BackendKind, BackendStatus) {
        (
            kind,
            BackendStatus {
                kind,
                available,
                path: None,
                version: None,
                tested_version: String::new(),
                detail: if available {
                    "ok".into()
                } else {
                    "not installed".into()
                },
                architectures: None,
                build: None,
            },
        )
    }

    fn reg() -> Registry {
        let mut g = model(1.0);
        g.id = "q-gguf".into();
        g.family = Some("q".into());
        let mut x = model(1.0);
        x.id = "q-mlx".into();
        x.family = Some("q".into());
        x.format = ModelFormat::Mlx;
        Registry::in_memory(vec![g, x])
    }

    #[test]
    fn family_prefers_mlx_on_apple_silicon() {
        let mut h = hw(64, None);
        h.apple_silicon = true;
        let st: HashMap<_, _> = [
            status(BackendKind::Mlx, true),
            status(BackendKind::LlamaCpp, true),
        ]
        .into();
        let s = select(
            "q",
            &reg(),
            &st,
            &h,
            &Config::default(),
            ProfileKind::Latency,
        )
        .unwrap();
        assert_eq!(s.model.id, "q-mlx");
        h.apple_silicon = false;
        let s = select(
            "q",
            &reg(),
            &st,
            &h,
            &Config::default(),
            ProfileKind::Latency,
        )
        .unwrap();
        assert_eq!(s.model.id, "q-gguf");
    }

    #[test]
    fn config_preference_wins() {
        let mut h = hw(64, None);
        h.apple_silicon = true;
        let mut cfg = Config::default();
        cfg.backends.prefer = Some(BackendKind::LlamaCpp);
        let st: HashMap<_, _> = [
            status(BackendKind::Mlx, true),
            status(BackendKind::LlamaCpp, true),
        ]
        .into();
        assert_eq!(
            select("q", &reg(), &st, &h, &cfg, ProfileKind::Latency)
                .unwrap()
                .model
                .id,
            "q-gguf"
        );
    }

    /// Qwen4's catalog entry names the llama.cpp build it needs: an older build knows the
    /// architecture name but cannot load the model, so it is refused with the reason. An unknown
    /// build number is not treated as too old.
    #[test]
    fn catalog_minimum_build_is_enforced() {
        let h = hw(64, None);
        let mut m = model(23.0);
        m.id = "qwen4-35b-a3b-gguf-q4kxl".into();
        m.architecture = Some("qwen4exp".into());
        let r = Registry::in_memory(vec![m]);
        let with_build = |build: Option<u32>| -> HashMap<BackendKind, BackendStatus> {
            let (k, mut s) = status(BackendKind::LlamaCpp, true);
            s.build = build;
            s.architectures = Some(std::sync::Arc::new(
                ["qwen4exp".to_string()].into_iter().collect(),
            ));
            [(k, s)].into()
        };
        let pick = |st: &HashMap<BackendKind, BackendStatus>| {
            select(
                "qwen4-35b-a3b-gguf-q4kxl",
                &r,
                st,
                &h,
                &Config::default(),
                ProfileKind::Latency,
            )
        };
        let err = pick(&with_build(Some(11146))).unwrap_err();
        assert_eq!(err.code(), "backend_unavailable");
        let msg = err.to_string();
        assert!(
            msg.contains("needs llama.cpp build 12977 or newer") && msg.contains("build 11146"),
            "{msg}"
        );
        assert!(pick(&with_build(Some(12976))).is_err());
        assert!(pick(&with_build(Some(12977))).is_ok());
        assert!(pick(&with_build(Some(13132))).is_ok());
        assert!(pick(&with_build(None)).is_ok());

        // The same rule as one answer, for the library view.
        let st = with_build(Some(11146));
        let s = &st[&BackendKind::LlamaCpp];
        assert_eq!(s.supports(Some("qwen4exp"), Some(12977)), Some(false));
        assert_eq!(s.supports(Some("qwen4exp"), None), Some(true));
        assert_eq!(s.supports(Some("other"), None), Some(false));
        assert_eq!(s.supports(None, None), None);
        // Another engine's build number is not compared with llama.cpp's.
        let (_, mut mlx) = status(BackendKind::Mlx, true);
        mlx.build = Some(1);
        assert_eq!(mlx.supports(None, Some(12977)), None);
    }

    #[test]
    fn exact_id_never_substituted() {
        let h = hw(64, None);
        let st: HashMap<_, _> = [
            status(BackendKind::Mlx, false),
            status(BackendKind::LlamaCpp, true),
        ]
        .into();
        let err = select(
            "q-mlx",
            &reg(),
            &st,
            &h,
            &Config::default(),
            ProfileKind::Latency,
        )
        .unwrap_err();
        assert_eq!(err.code(), "backend_unavailable");
        // The family still resolves to the working variant.
        assert_eq!(
            select(
                "q",
                &reg(),
                &st,
                &h,
                &Config::default(),
                ProfileKind::Latency
            )
            .unwrap()
            .model
            .id,
            "q-gguf"
        );
        assert_eq!(
            select(
                "nope",
                &reg(),
                &st,
                &h,
                &Config::default(),
                ProfileKind::Latency
            )
            .unwrap_err()
            .code(),
            "model_not_found"
        );
    }

    #[test]
    fn unsupported_architecture_is_skipped_or_refused() {
        let mut h = hw(64, None);
        h.apple_silicon = true;
        let (k, mut mlx) = status(BackendKind::Mlx, true);
        mlx.architectures = Some(std::sync::Arc::new(["qwen3".to_string()].into()));
        let st: HashMap<_, _> = [(k, mlx), status(BackendKind::LlamaCpp, true)].into();
        let mut r = reg();
        for m in r.models.iter_mut() {
            m.architecture = Some(if m.format == ModelFormat::Mlx {
                "gemma4_unified".into()
            } else {
                "gemma4".into()
            });
        }
        // Family: the MLX variant is skipped (engine cannot load it), llama.cpp is used.
        assert_eq!(
            select("q", &r, &st, &h, &Config::default(), ProfileKind::Latency)
                .unwrap()
                .model
                .id,
            "q-gguf"
        );
        // Exact id: refused with the reason, never substituted.
        let err = select(
            "q-mlx",
            &r,
            &st,
            &h,
            &Config::default(),
            ProfileKind::Latency,
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("gemma4_unified") && err.contains("update the engine"),
            "{err}"
        );
    }

    #[test]
    fn context_clamped_to_model_max() {
        let mut m = model(1.0);
        m.shape.as_mut().unwrap().context_max = Some(2048);
        assert_eq!(
            effective_profile(ProfileKind::Latency, None, &m).ctx_per_slot,
            2048
        );
        assert_eq!(
            effective_profile(ProfileKind::Latency, Some(1024), &m).ctx_per_slot,
            1024
        );
    }
}
