//! Log lines on standard error.
//!
//! The engine reports through `tracing`. Something has to listen, or a warning (a GPU backend
//! that could not be used, direct I/O turned off) would be lost. This is the least that
//! does: one line per event, no spans.

use std::fmt::Write as _;
use std::io::Write as _;
use std::time::Instant;
use tracing::field::{Field, Visit};
use tracing::span;
use tracing::{Event, Level, Metadata, Subscriber};

struct StderrLog {
    max: Level,
    start: Instant,
}

struct Line(String);

impl Visit for Line {
    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        if field.name() == "message" {
            let _ = write!(self.0, "{value:?}");
        } else {
            let _ = write!(self.0, " {}={value:?}", field.name());
        }
    }
}

impl Subscriber for StderrLog {
    fn enabled(&self, metadata: &Metadata<'_>) -> bool {
        metadata.is_event() && *metadata.level() <= self.max
    }

    fn max_level_hint(&self) -> Option<tracing::level_filters::LevelFilter> {
        Some(self.max.into())
    }

    fn new_span(&self, _: &span::Attributes<'_>) -> span::Id {
        // Spans are not recorded; every one gets the same id.
        span::Id::from_u64(1)
    }

    fn record(&self, _: &span::Id, _: &span::Record<'_>) {}

    fn record_follows_from(&self, _: &span::Id, _: &span::Id) {}

    fn event(&self, event: &Event<'_>) {
        let metadata = event.metadata();
        let mut line = Line(String::with_capacity(160));
        let _ = write!(
            line.0,
            "[{:9.3} {:5} {}] ",
            self.start.elapsed().as_secs_f64(),
            metadata.level(),
            metadata.target()
        );
        event.record(&mut line);
        line.0.push('\n');
        // One write per line, so lines of different threads do not mix.
        let _ = std::io::stderr().lock().write_all(line.0.as_bytes());
    }

    fn enter(&self, _: &span::Id) {}

    fn exit(&self, _: &span::Id) {}
}

/// The level named `name`.
pub fn level(name: &str) -> Option<Level> {
    match name {
        "error" => Some(Level::ERROR),
        "warn" => Some(Level::WARN),
        "info" => Some(Level::INFO),
        "debug" => Some(Level::DEBUG),
        "trace" => Some(Level::TRACE),
        _ => None,
    }
}

/// Sends every event at `max` or above to standard error, for the rest of the process.
pub fn install(max: Level) {
    let log = StderrLog {
        max,
        start: Instant::now(),
    };
    // An error means a subscriber is already set: then that one listens.
    let _ = tracing::subscriber::set_global_default(log);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn level_names() {
        assert_eq!(level("warn"), Some(Level::WARN));
        assert_eq!(level("debug"), Some(Level::DEBUG));
        assert_eq!(level("loud"), None);
        // More severe is "less" in tracing's order.
        assert!(Level::ERROR <= Level::WARN && Level::DEBUG > Level::INFO);
    }
}
