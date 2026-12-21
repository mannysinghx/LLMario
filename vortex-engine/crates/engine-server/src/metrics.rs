//! `/metrics`: the engine's counters in the Prometheus text exposition format, written by hand
//! (a counter is a line of text; no metrics library is needed for that).

use engine_scheduler::EngineMetrics;
use std::fmt::Write;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// Upper bounds of the time-to-first-token histogram's buckets, in seconds.
const BUCKETS: [f64; 11] = [
    0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0,
];

/// A fixed-bucket histogram of durations. Lock-free: one counter per bucket.
#[derive(Debug, Default)]
pub struct Histogram {
    /// Observations per bucket; the last counts those above every bound.
    buckets: [AtomicU64; BUCKETS.len() + 1],
    sum_micros: AtomicU64,
}

impl Histogram {
    pub fn observe(&self, value: Duration) {
        let seconds = value.as_secs_f64();
        let bucket = BUCKETS
            .iter()
            .position(|&bound| seconds <= bound)
            .unwrap_or(BUCKETS.len());
        self.buckets[bucket].fetch_add(1, Ordering::Relaxed);
        self.sum_micros
            .fetch_add(value.as_micros() as u64, Ordering::Relaxed);
    }

    pub fn count(&self) -> u64 {
        self.buckets.iter().map(|b| b.load(Ordering::Relaxed)).sum()
    }

    fn write(&self, out: &mut String, name: &str, help: &str) {
        let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} histogram");
        let mut cumulative = 0;
        for (bound, bucket) in BUCKETS.iter().zip(&self.buckets) {
            cumulative += bucket.load(Ordering::Relaxed);
            let _ = writeln!(out, "{name}_bucket{{le=\"{bound}\"}} {cumulative}");
        }
        cumulative += self.buckets[BUCKETS.len()].load(Ordering::Relaxed);
        let _ = writeln!(out, "{name}_bucket{{le=\"+Inf\"}} {cumulative}");
        let sum = self.sum_micros.load(Ordering::Relaxed) as f64 / 1e6;
        let _ = writeln!(out, "{name}_sum {sum}\n{name}_count {cumulative}");
    }
}

/// What the HTTP layer counts itself.
#[derive(Debug, Default)]
pub struct ServerMetrics {
    /// Chat requests answered in full (streams that reached `[DONE]` included).
    pub chat_ok: AtomicU64,
    /// Chat requests refused with a 4xx.
    pub chat_rejected: AtomicU64,
    /// Chat requests that failed with a 5xx, or whose stream ended with an error.
    pub chat_failed: AtomicU64,
    /// Streams whose client went away before the end.
    pub client_gone: AtomicU64,
    /// From a request's arrival to its first token.
    pub time_to_first_token: Histogram,
}

fn counter(out: &mut String, name: &str, help: &str, value: u64) {
    let _ = writeln!(
        out,
        "# HELP {name} {help}\n# TYPE {name} counter\n{name} {value}"
    );
}

fn gauge(out: &mut String, name: &str, help: &str, value: u64) {
    let _ = writeln!(
        out,
        "# HELP {name} {help}\n# TYPE {name} gauge\n{name} {value}"
    );
}

/// The whole `/metrics` page.
pub fn render(engine: &EngineMetrics, server: &ServerMetrics, running: bool) -> String {
    let mut out = String::with_capacity(8192);
    let (s, kv, usage) = (&engine.scheduler, &engine.kv, &engine.usage);
    gauge(
        &mut out,
        "vortex_up",
        "1 while the engine takes requests.",
        u64::from(running),
    );

    let _ = writeln!(
        out,
        "# HELP vortex_chat_requests_total Chat requests by outcome.\n\
         # TYPE vortex_chat_requests_total counter"
    );
    for (outcome, value) in [
        ("ok", &server.chat_ok),
        ("rejected", &server.chat_rejected),
        ("failed", &server.chat_failed),
        ("client_gone", &server.client_gone),
    ] {
        let _ = writeln!(
            out,
            "vortex_chat_requests_total{{outcome=\"{outcome}\"}} {}",
            value.load(Ordering::Relaxed)
        );
    }
    server.time_to_first_token.write(
        &mut out,
        "vortex_time_to_first_token_seconds",
        "From a chat request's arrival to its first token.",
    );

    let _ = writeln!(
        out,
        "# HELP vortex_requests_total Requests the engine finished, by how they ended.\n\
         # TYPE vortex_requests_total counter"
    );
    for (end, value) in [
        ("completed", s.completed),
        ("cancelled", s.cancelled),
        ("failed", s.failed),
    ] {
        let _ = writeln!(out, "vortex_requests_total{{end=\"{end}\"}} {value}");
    }
    counter(
        &mut out,
        "vortex_requests_submitted_total",
        "Requests the engine took.",
        s.submitted,
    );
    gauge(
        &mut out,
        "vortex_requests_live",
        "Requests not yet finished.",
        engine.live.into(),
    );
    gauge(
        &mut out,
        "vortex_requests_queued",
        "Requests waiting to be begun.",
        engine.queued.into(),
    );
    counter(
        &mut out,
        "vortex_batches_total",
        "Batches computed.",
        s.batches,
    );
    counter(
        &mut out,
        "vortex_failed_batches_total",
        "Batches that failed.",
        s.failed_batches,
    );
    let _ = writeln!(
        out,
        "# HELP vortex_execute_seconds_total Time the backend spent computing batches.\n\
         # TYPE vortex_execute_seconds_total counter\n\
         vortex_execute_seconds_total {}",
        engine.execute_us as f64 / 1e6
    );
    counter(
        &mut out,
        "vortex_prefill_tokens_total",
        "Prompt tokens computed.",
        s.prefill_tokens,
    );
    counter(
        &mut out,
        "vortex_cached_prompt_tokens_total",
        "Prompt tokens not computed because their KV blocks were cached.",
        s.cached_prompt_tokens,
    );
    counter(
        &mut out,
        "vortex_decode_tokens_total",
        "Decode rows that counted.",
        s.decode_tokens,
    );
    counter(
        &mut out,
        "vortex_generated_tokens_total",
        "Tokens delivered to requests.",
        s.generated_tokens,
    );
    counter(
        &mut out,
        "vortex_drafted_tokens_total",
        "Speculative draft tokens computed.",
        s.drafted_tokens,
    );
    counter(
        &mut out,
        "vortex_accepted_draft_tokens_total",
        "Speculative draft tokens the model agreed with.",
        s.accepted_draft_tokens,
    );
    counter(
        &mut out,
        "vortex_prefix_waits_total",
        "Requests held back until another had computed a prefix they share.",
        s.waited_for_prefix,
    );
    counter(
        &mut out,
        "vortex_preemptions_total",
        "Sequences released to free KV memory and begun again later.",
        s.preemptions,
    );

    counter(
        &mut out,
        "vortex_kv_prefix_hit_blocks_total",
        "KV blocks a new sequence found already cached.",
        kv.prefix_hit_blocks,
    );
    counter(
        &mut out,
        "vortex_kv_sealed_blocks_total",
        "KV blocks sealed.",
        kv.blocks_sealed,
    );
    counter(
        &mut out,
        "vortex_kv_spilled_blocks_total",
        "KV blocks written to the cache file.",
        kv.spilled,
    );
    counter(
        &mut out,
        "vortex_kv_restored_blocks_total",
        "KV blocks read back from the cache file.",
        kv.restored,
    );
    counter(
        &mut out,
        "vortex_kv_dropped_blocks_total",
        "Cached KV blocks deleted.",
        kv.dropped,
    );
    counter(
        &mut out,
        "vortex_kv_rolled_back_tokens_total",
        "Draft tokens taken back out of the cache.",
        kv.rolled_back,
    );
    counter(
        &mut out,
        "vortex_kv_io_errors_total",
        "Failed transfers to or from the cache file.",
        kv.io_errors + s.io_errors,
    );
    let _ = writeln!(
        out,
        "# HELP vortex_kv_slots KV block slots per tier (0 compute memory, 1 host memory, 2 \
         file).\n# TYPE vortex_kv_slots gauge"
    );
    for (tier, slots) in [usage.tier0_slots, usage.tier1_slots, usage.nvme_slots]
        .into_iter()
        .enumerate()
    {
        let _ = writeln!(out, "vortex_kv_slots{{tier=\"{tier}\"}} {slots}");
    }
    let _ = writeln!(
        out,
        "# HELP vortex_kv_used_slots KV block slots in use per tier.\n\
         # TYPE vortex_kv_used_slots gauge"
    );
    for (tier, used) in [usage.tier0_used, usage.tier1_used, usage.nvme_used]
        .into_iter()
        .enumerate()
    {
        let _ = writeln!(out, "vortex_kv_used_slots{{tier=\"{tier}\"}} {used}");
    }
    gauge(
        &mut out,
        "vortex_kv_sequences",
        "Sequences holding KV blocks.",
        usage.sequences.into(),
    );
    gauge(
        &mut out,
        "vortex_state_slots",
        "Recurrent-state slots of the backend (0 for a model without recurrent state).",
        s.state_slots.into(),
    );
    gauge(
        &mut out,
        "vortex_state_slots_used",
        "Recurrent-state slots held by running sequences.",
        s.state_slots_used.into(),
    );
    let _ = writeln!(
        out,
        "# HELP vortex_feature_off Features switched off for this model (1), with the reason \
         in the log.\n# TYPE vortex_feature_off gauge"
    );
    for (feature, off) in [
        ("prefix_sharing", s.prefix_sharing_off),
        ("speculation", s.speculation_off),
    ] {
        let _ = writeln!(
            out,
            "vortex_feature_off{{feature=\"{feature}\"}} {}",
            u8::from(off)
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_histogram_counts_into_cumulative_buckets() {
        let h = Histogram::default();
        for millis in [1, 4, 5, 30, 300, 20_000] {
            h.observe(Duration::from_millis(millis));
        }
        assert_eq!(h.count(), 6);
        let mut out = String::new();
        h.write(&mut out, "t", "help");
        assert!(out.contains("# TYPE t histogram"));
        assert!(out.contains("t_bucket{le=\"0.005\"} 3\n"), "{out}");
        assert!(out.contains("t_bucket{le=\"0.05\"} 4\n"), "{out}");
        assert!(out.contains("t_bucket{le=\"0.5\"} 5\n"), "{out}");
        assert!(out.contains("t_bucket{le=\"10\"} 5\n"), "{out}");
        assert!(out.contains("t_bucket{le=\"+Inf\"} 6\n"), "{out}");
        assert!(out.contains("t_sum 20.34\n"), "{out}");
        assert!(out.contains("t_count 6\n"), "{out}");
    }

    /// Every line is a comment or `name{labels} value`, every sample has a HELP and a TYPE
    /// before it, and the numbers are the ones given.
    #[test]
    fn the_page_is_well_formed_prometheus_text() {
        let mut engine = EngineMetrics::default();
        engine.scheduler.completed = 7;
        engine.scheduler.generated_tokens = 321;
        engine.kv.prefix_hit_blocks = 55;
        engine.usage.tier0_slots = 100;
        engine.usage.tier0_used = 40;
        engine.live = 2;
        engine.execute_us = 1_500_000;
        engine.scheduler.state_slots = 4;
        engine.scheduler.state_slots_used = 3;
        engine.scheduler.prefix_sharing_off = true;
        let server = ServerMetrics::default();
        server.chat_ok.store(5, Ordering::Relaxed);
        server
            .time_to_first_token
            .observe(Duration::from_millis(20));
        let page = render(&engine, &server, true);

        let mut typed = std::collections::BTreeSet::new();
        let mut helped = std::collections::BTreeSet::new();
        for line in page.lines() {
            if let Some(rest) = line.strip_prefix("# TYPE ") {
                let (name, kind) = rest.split_once(' ').unwrap();
                assert!(["counter", "gauge", "histogram"].contains(&kind), "{line}");
                assert!(typed.insert(name.to_owned()), "TYPE twice: {line}");
                continue;
            }
            if let Some(rest) = line.strip_prefix("# HELP ") {
                helped.insert(rest.split_once(' ').unwrap().0.to_owned());
                continue;
            }
            let (series, value) = line.rsplit_once(' ').unwrap_or_else(|| panic!("{line}"));
            assert!(value.parse::<f64>().is_ok(), "{line}");
            let name = series.split('{').next().unwrap();
            assert!(name.starts_with("vortex_"), "{line}");
            assert!(
                name.chars()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_'),
                "{line}"
            );
            let family = ["_bucket", "_sum", "_count"]
                .iter()
                .find_map(|suffix| name.strip_suffix(suffix))
                .filter(|base| typed.contains(*base))
                .unwrap_or(name);
            assert!(typed.contains(family) && helped.contains(family), "{line}");
        }
        for sample in [
            "vortex_up 1",
            "vortex_chat_requests_total{outcome=\"ok\"} 5",
            "vortex_requests_total{end=\"completed\"} 7",
            "vortex_generated_tokens_total 321",
            "vortex_kv_prefix_hit_blocks_total 55",
            "vortex_kv_slots{tier=\"0\"} 100",
            "vortex_kv_used_slots{tier=\"0\"} 40",
            "vortex_requests_live 2",
            "vortex_execute_seconds_total 1.5",
            "vortex_time_to_first_token_seconds_count 1",
            "vortex_state_slots 4",
            "vortex_state_slots_used 3",
            "vortex_feature_off{feature=\"prefix_sharing\"} 1",
            "vortex_feature_off{feature=\"speculation\"} 0",
        ] {
            assert!(
                page.lines().any(|line| line == sample),
                "missing `{sample}`"
            );
        }
        assert!(render(&engine, &server, false).contains("vortex_up 0\n"));
    }
}
