//! Stop strings: text at which a reply ends, searched for in text that arrives in pieces.

/// Finds the first occurrence of any stop string in a stream of text pieces, holding back the
/// end of the text while it could still turn out to be the start of one.
#[derive(Debug)]
pub struct StopMatcher {
    stops: Vec<String>,
    /// Text received and not yet released.
    held: String,
    stopped: bool,
}

/// What [`StopMatcher::push`] releases.
#[derive(Debug, PartialEq, Eq)]
pub enum Released {
    /// Text that is certainly part of the reply (possibly empty).
    Text(String),
    /// A stop string was found: the text before it. The reply ends here.
    Stopped(String),
}

impl StopMatcher {
    /// Empty stop strings are ignored.
    pub fn new(stops: Vec<String>) -> StopMatcher {
        StopMatcher {
            stops: stops.into_iter().filter(|s| !s.is_empty()).collect(),
            held: String::new(),
            stopped: false,
        }
    }

    pub fn stopped(&self) -> bool {
        self.stopped
    }

    /// Adds a piece of text. After [`Released::Stopped`] everything further is discarded.
    pub fn push(&mut self, piece: &str) -> Released {
        if self.stopped {
            return Released::Text(String::new());
        }
        if self.stops.is_empty() {
            return Released::Text(piece.to_owned());
        }
        self.held.push_str(piece);
        let first = self
            .stops
            .iter()
            .filter_map(|stop| self.held.find(stop.as_str()))
            .min();
        if let Some(at) = first {
            self.stopped = true;
            self.held.truncate(at);
            return Released::Stopped(std::mem::take(&mut self.held));
        }
        // Keep the longest end of the text that begins a stop string.
        let mut keep = 0;
        for stop in &self.stops {
            let longest = stop.len().saturating_sub(1).min(self.held.len());
            for n in (keep + 1..=longest).rev() {
                let start = self.held.len() - n;
                if self.held.is_char_boundary(start) && stop.starts_with(&self.held[start..]) {
                    keep = n;
                    break;
                }
            }
        }
        let release = self.held.len() - keep;
        let rest = self.held.split_off(release);
        Released::Text(std::mem::replace(&mut self.held, rest))
    }

    /// The reply has ended by itself: whatever was held back is part of it.
    pub fn finish(&mut self) -> String {
        if self.stopped {
            return String::new();
        }
        std::mem::take(&mut self.held)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(s: &str) -> Released {
        Released::Text(s.to_owned())
    }

    #[test]
    fn without_stop_strings_text_passes_straight_through() {
        let mut m = StopMatcher::new(vec![String::new()]);
        assert_eq!(m.push("hello"), text("hello"));
        assert_eq!(m.finish(), "");
        assert!(!m.stopped());
    }

    #[test]
    fn a_stop_string_inside_one_piece() {
        let mut m = StopMatcher::new(vec!["END".into()]);
        assert_eq!(
            m.push("one two END three"),
            Released::Stopped("one two ".into())
        );
        assert!(m.stopped());
        assert_eq!(m.push("more"), text(""));
        assert_eq!(m.finish(), "");
    }

    #[test]
    fn a_stop_string_split_across_pieces_is_held_back_and_found() {
        let mut m = StopMatcher::new(vec!["\n\nUser:".into()]);
        assert_eq!(m.push("Sure.\n"), text("Sure."));
        assert_eq!(m.push("\nUs"), text(""));
        assert_eq!(m.push("er"), text(""));
        assert_eq!(m.push(": hi"), Released::Stopped(String::new()));
    }

    #[test]
    fn held_text_is_released_when_it_turns_out_not_to_be_a_stop() {
        let mut m = StopMatcher::new(vec!["STOP".into()]);
        assert_eq!(m.push("a ST"), text("a "));
        assert_eq!(m.push("AR"), text("STAR"));
        assert_eq!(m.push(" and S"), text(" and "));
        // The reply ends with the start of a stop string: it is text after all.
        assert_eq!(m.finish(), "S");
    }

    #[test]
    fn the_earliest_of_several_stop_strings_wins() {
        let mut m = StopMatcher::new(vec!["zz".into(), "b".into()]);
        assert_eq!(m.push("aabzz"), Released::Stopped("aa".into()));
        let mut m = StopMatcher::new(vec!["abc".into(), "bcd".into()]);
        assert_eq!(m.push("xab"), text("x"));
        assert_eq!(m.push("cd"), Released::Stopped(String::new()));
    }

    #[test]
    fn multi_byte_text_is_never_cut_inside_a_character() {
        let mut m = StopMatcher::new(vec!["é!".into()]);
        assert_eq!(m.push("caf"), text("caf"));
        assert_eq!(m.push("é"), text(""));
        assert_eq!(m.push("s"), text("és"));
        assert_eq!(m.push("é"), text(""));
        assert_eq!(m.push("!"), Released::Stopped(String::new()));
        // A stop string that starts with the second byte of nothing: plain ASCII after a
        // multi-byte character.
        let mut m = StopMatcher::new(vec!["##".into()]);
        assert_eq!(m.push("日本#"), text("日本"));
        assert_eq!(m.push("語"), text("#語"));
    }

    /// Whatever the piece boundaries, the released text is the text up to the first stop.
    #[test]
    fn piece_boundaries_do_not_matter() {
        let full = "alpha beta\n\ngamma STOP delta";
        for stops in [
            vec!["STOP"],
            vec!["\n\n", "STOP"],
            vec!["a STOP", "elta"],
            vec!["nope"],
        ] {
            let want = stops
                .iter()
                .filter_map(|s| full.find(s))
                .min()
                .map_or(full, |at| &full[..at]);
            for size in 1..=full.len() {
                let mut m = StopMatcher::new(stops.iter().map(|s| s.to_string()).collect());
                let mut out = String::new();
                for chunk in full.as_bytes().chunks(size) {
                    match m.push(std::str::from_utf8(chunk).unwrap()) {
                        Released::Text(t) => out.push_str(&t),
                        Released::Stopped(t) => {
                            out.push_str(&t);
                            break;
                        }
                    }
                }
                out.push_str(&m.finish());
                assert_eq!(out, want, "stops {stops:?}, pieces of {size}");
            }
        }
    }
}
