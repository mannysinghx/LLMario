//! The `vortex` command line: `vortex serve`, `vortex bench` and `vortex inspect`.

mod args;
mod bench;
mod inspect;
mod log;
mod serve;
mod setup;

use args::Opt;
use std::process::ExitCode;

const USAGE: &str = "\
usage: vortex serve --model <FILE> [options]    serve an OpenAI-compatible chat API over HTTP
       vortex bench --model <FILE> [options]    time concurrent requests in this process
       vortex inspect --model <FILE> [--tensors]
                                                what a .gguf file holds, and whether it runs
       vortex help [serve|bench|inspect]
       vortex --version";

fn options(command: &str) -> Option<Vec<Opt>> {
    let own = match command {
        "serve" => serve::SERVE_OPTS,
        "bench" => bench::BENCH_OPTS,
        // Reads a header and starts no engine, so it takes none of the engine options.
        "inspect" => return Some(inspect::INSPECT_OPTS.to_vec()),
        _ => return None,
    };
    Some([own, setup::ENGINE_OPTS].concat())
}

fn help(command: Option<&str>) -> String {
    match command.and_then(|c| options(c).map(|opts| (c, opts))) {
        Some((command, opts)) => format!(
            "usage: vortex {command} --model <FILE> [options]\n\n{}",
            args::describe(&opts)
        ),
        None => format!(
            "{USAGE}\n\nvortex help serve, vortex help bench and vortex help inspect list the \
             options."
        ),
    }
}

fn run(mut argv: impl Iterator<Item = String>) -> Result<ExitCode, String> {
    let Some(command) = argv.next() else {
        return Err("no command given".to_owned());
    };
    match command.as_str() {
        "--version" | "-V" | "version" => {
            println!("vortex {}", env!("CARGO_PKG_VERSION"));
            return Ok(ExitCode::SUCCESS);
        }
        "--help" | "-h" | "help" => {
            println!("{}", help(argv.next().as_deref()));
            return Ok(ExitCode::SUCCESS);
        }
        _ => {}
    }
    let Some(opts) = options(&command) else {
        return Err(format!("no command `{command}`"));
    };
    let rest: Vec<String> = argv.collect();
    if rest.iter().any(|arg| arg == "--help" || arg == "-h") {
        println!("{}", help(Some(&command)));
        return Ok(ExitCode::SUCCESS);
    }
    let parsed = args::parse(&opts, rest)
        .map_err(|e| format!("{e}\n(`vortex help {command}` lists the options)"))?;
    log::install(setup::log_level(&parsed)?);
    match command.as_str() {
        "serve" => serve::run(&parsed),
        "inspect" => inspect::run(&parsed),
        _ => bench::run(&parsed),
    }
}

fn main() -> ExitCode {
    match run(std::env::args().skip(1)) {
        Ok(code) => code,
        Err(message) => {
            eprintln!("vortex: {message}");
            // 2: the command could not be run as given.
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn help_lists_both_commands_and_their_options() {
        assert!(help(None).contains("vortex serve") && help(None).contains("vortex bench"));
        let serve = help(Some("serve"));
        assert!(serve.contains("--port <N>") && serve.contains("--model <FILE>"));
        assert!(!serve.contains("--requests"));
        let bench = help(Some("bench"));
        assert!(bench.contains("--requests <N>") && bench.contains("--kv-dir <DIR>"));
        let inspect = help(Some("inspect"));
        assert!(inspect.contains("--tensors") && !inspect.contains("--backend"));
        assert!(help(None).contains("vortex inspect"));
        assert_eq!(help(Some("dance")), help(None));
        // No option is declared twice.
        for command in ["serve", "bench", "inspect"] {
            let mut names: Vec<_> = options(command).unwrap().iter().map(|o| o.name).collect();
            let all = names.len();
            names.sort_unstable();
            names.dedup();
            assert_eq!(names.len(), all, "{command}");
        }
    }

    #[test]
    fn what_cannot_be_run_is_an_error() {
        let line = |text: &str| run(text.split_whitespace().map(str::to_owned));
        assert!(line("").unwrap_err().contains("no command"));
        assert!(line("dance").unwrap_err().contains("no command `dance`"));
        assert!(
            line("serve --prot 1")
                .unwrap_err()
                .contains("unknown option `--prot`")
        );
        assert!(line("bench").unwrap_err().contains("`--model` is required"));
        assert!(
            line("inspect")
                .unwrap_err()
                .contains("`--model` is required")
        );
        assert!(
            line("inspect --model m --backend cpu")
                .unwrap_err()
                .contains("unknown option `--backend`")
        );
        assert!(
            line("inspect --model m.bin")
                .unwrap_err()
                .contains("reads .gguf files")
        );
        assert!(
            line("serve --model m --log-level loud")
                .unwrap_err()
                .contains("no log level")
        );
    }
}
