//! Command-line arguments, parsed by hand: `--name value`, `--name=value` and `--flag`.

use std::collections::BTreeMap;
use std::fmt::Write;
use std::str::FromStr;

/// One option a command takes.
#[derive(Debug, Clone, Copy)]
pub struct Opt {
    /// Without the dashes.
    pub name: &'static str,
    /// What the value is called in the help text. `None`: a flag, which takes no value.
    pub value: Option<&'static str>,
    pub help: &'static str,
}

pub const fn opt(name: &'static str, value: &'static str, help: &'static str) -> Opt {
    Opt {
        name,
        value: Some(value),
        help,
    }
}

pub const fn flag(name: &'static str, help: &'static str) -> Opt {
    Opt {
        name,
        value: None,
        help,
    }
}

/// The options given on a command line.
#[derive(Debug, Default)]
pub struct Parsed {
    values: BTreeMap<&'static str, String>,
}

/// Parses `args` (without the program and command names) against `opts`. Anything that is not
/// one of `opts` is an error: nothing is ignored.
pub fn parse(opts: &[Opt], args: impl IntoIterator<Item = String>) -> Result<Parsed, String> {
    let mut parsed = Parsed::default();
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        let Some(body) = arg.strip_prefix("--") else {
            return Err(format!(
                "unexpected argument `{arg}`: options start with `--`"
            ));
        };
        let (name, inline) = match body.split_once('=') {
            Some((name, value)) => (name, Some(value.to_owned())),
            None => (body, None),
        };
        let Some(opt) = opts.iter().find(|opt| opt.name == name) else {
            return Err(format!("unknown option `--{name}`"));
        };
        let value = match (opt.value, inline) {
            (Some(_), Some(value)) => value,
            (Some(what), None) => args
                .next()
                .ok_or_else(|| format!("`--{name}` needs a value ({what})"))?,
            (None, Some(_)) => return Err(format!("`--{name}` takes no value")),
            (None, None) => String::new(),
        };
        if parsed.values.insert(opt.name, value).is_some() {
            return Err(format!("`--{name}` is given twice"));
        }
    }
    Ok(parsed)
}

impl Parsed {
    pub fn has(&self, name: &str) -> bool {
        self.values.contains_key(name)
    }

    pub fn text(&self, name: &str) -> Option<&str> {
        self.values.get(name).map(String::as_str)
    }

    pub fn required(&self, name: &str) -> Result<&str, String> {
        self.text(name)
            .ok_or_else(|| format!("`--{name}` is required"))
    }

    /// The option's value as a number, if it was given.
    pub fn number<T: FromStr>(&self, name: &str) -> Result<Option<T>, String> {
        match self.text(name) {
            None => Ok(None),
            Some(text) => text
                .parse()
                .map(Some)
                .map_err(|_| format!("`--{name} {text}`: not a number this option takes")),
        }
    }

    pub fn number_or<T: FromStr>(&self, name: &str, default: T) -> Result<T, String> {
        Ok(self.number(name)?.unwrap_or(default))
    }
}

/// The help text for a list of options.
pub fn describe(opts: &[Opt]) -> String {
    let left: Vec<String> = opts
        .iter()
        .map(|opt| match opt.value {
            Some(what) => format!("--{} <{what}>", opt.name),
            None => format!("--{}", opt.name),
        })
        .collect();
    let width = left.iter().map(String::len).max().unwrap_or(0);
    let mut out = String::new();
    for (left, opt) in left.iter().zip(opts) {
        let _ = writeln!(out, "  {left:width$}  {}", opt.help);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const OPTS: &[Opt] = &[
        opt("model", "FILE", "the model"),
        opt("port", "N", "the port"),
        flag("speculate", "draft tokens"),
    ];

    fn parse_line(line: &str) -> Result<Parsed, String> {
        parse(OPTS, line.split_whitespace().map(str::to_owned))
    }

    #[test]
    fn values_and_flags() {
        let p = parse_line("--model m.gguf --port=8081 --speculate").unwrap();
        assert_eq!(p.text("model"), Some("m.gguf"));
        assert_eq!(p.required("model"), Ok("m.gguf"));
        assert_eq!(p.number::<u16>("port"), Ok(Some(8081)));
        assert!(p.has("speculate"));
        let p = parse_line("").unwrap();
        assert!(!p.has("speculate"));
        assert_eq!(p.number_or("port", 8080u16), Ok(8080));
        assert_eq!(p.required("model"), Err("`--model` is required".to_owned()));
        // A value may be empty or contain `=`.
        let p = parse(OPTS, ["--model=a=b".to_owned()]).unwrap();
        assert_eq!(p.text("model"), Some("a=b"));
    }

    #[test]
    fn nothing_is_ignored() {
        for (line, what) in [
            ("--modle m.gguf", "unknown option `--modle`"),
            ("m.gguf", "unexpected argument `m.gguf`"),
            ("-m m.gguf", "unexpected argument `-m`"),
            ("--model", "`--model` needs a value (FILE)"),
            ("--speculate=yes", "`--speculate` takes no value"),
            ("--port 1 --port 2", "`--port` is given twice"),
        ] {
            let err = parse_line(line).unwrap_err();
            assert!(err.contains(what), "`{line}`: {err}");
        }
        let p = parse_line("--port 70000").unwrap();
        let err = p.number::<u16>("port").unwrap_err();
        assert!(err.contains("--port 70000"), "{err}");
        assert!(
            parse_line("--port x")
                .unwrap()
                .number::<u16>("port")
                .is_err()
        );
    }

    #[test]
    fn the_help_lists_every_option() {
        let help = describe(OPTS);
        assert_eq!(help.lines().count(), 3);
        assert!(help.contains("--model <FILE>  the model"));
        assert!(help.contains("--speculate     draft tokens"));
    }
}
