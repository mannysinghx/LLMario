//! The `vortex` command line (`vortex serve`, `vortex bench`).
//!
//! Skeleton only. The commands are built in Phase 4 (see `CLAUDE.md` §7); until then the binary
//! says so and exits with a failure status instead of pretending to do anything.

use std::process::ExitCode;

fn main() -> ExitCode {
    eprintln!(
        "vortex {}: `serve` and `bench` are not implemented yet (Phase 4)",
        env!("CARGO_PKG_VERSION")
    );
    ExitCode::from(2)
}
