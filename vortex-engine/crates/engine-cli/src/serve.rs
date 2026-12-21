//! `vortex serve`: the HTTP server.

use crate::args::{Opt, Parsed, flag, opt};
use crate::setup::{EngineSetup, describe};
use std::future::Future;
use std::io::Write;
use std::net::IpAddr;
use std::pin::pin;
use std::process::ExitCode;
use std::sync::Arc;
use std::task::Poll;
use std::time::Duration;
use tokio::sync::Notify;

pub const SERVE_OPTS: &[Opt] = &[
    flag(
        "require-api-key",
        "require the bearer token set in VORTEX_API_KEY on all routes",
    ),
    opt(
        "host",
        "ADDRESS",
        "the address to listen on (default: 127.0.0.1)",
    ),
    opt("port", "N", "the port; 0 takes a free one (default: 8080)"),
    opt(
        "model-id",
        "NAME",
        "the name to list the model under (default: its file name)",
    ),
];

/// How long open connections get to finish after the engine has stopped.
const CLOSE_GRACE: Duration = Duration::from_secs(10);

/// Completes on Ctrl-C, or on SIGTERM where there is one.
async fn stop_signal() {
    let mut interrupt = pin!(tokio::signal::ctrl_c());
    #[cfg(unix)]
    let mut terminate =
        tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).ok();
    std::future::poll_fn(|cx| {
        if interrupt.as_mut().poll(cx).is_ready() {
            return Poll::Ready(());
        }
        #[cfg(unix)]
        if let Some(terminate) = terminate.as_mut() {
            if terminate.poll_recv(cx).is_ready() {
                return Poll::Ready(());
            }
        }
        Poll::Pending
    })
    .await;
}

pub fn run(parsed: &Parsed) -> Result<ExitCode, String> {
    let mut setup = EngineSetup::from_args(parsed)?;
    setup.model.model_id = parsed.text("model-id").map(str::to_owned);
    let host: IpAddr = match parsed.text("host") {
        None => IpAddr::from([127, 0, 0, 1]),
        Some(text) => text
            .parse()
            .map_err(|_| format!("`--host {text}`: not an IP address"))?,
    };
    let port: u16 = parsed.number_or("port", 8080)?;

    let key = if parsed.text("require-api-key").is_some() {
        let token = std::env::var("VORTEX_API_KEY").map_err(|_| "missing VORTEX_API_KEY")?;
        if token.is_empty() || !token.bytes().all(|b| b.is_ascii_graphic()) {
            return Err("invalid VORTEX_API_KEY".into());
        }
        Some(token)
    } else {
        None
    };
    let (state, info) =
        engine_server::open(&setup.model, &setup.cfg, setup.launch).map_err(|e| e.to_string())?;
    eprintln!("{}", describe(&info, &setup.cfg, state.template().name()));
    eprintln!("tokenizer: {}", state.tokenizer_source());
    if !host.is_loopback() {
        tracing::warn!(
            "listening on {host}, which other machines can reach: use TLS and authentication"
        );
    }

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .thread_name("vortex-http")
        .build()
        .map_err(|e| format!("cannot start the HTTP runtime: {e}"))?;
    let report = runtime.block_on(async {
        let listener = tokio::net::TcpListener::bind((host, port))
            .await
            .map_err(|e| format!("cannot listen on {host}:{port}: {e}"))?;
        let address = listener
            .local_addr()
            .map_err(|e| format!("no local address: {e}"))?;
        // On standard output, so a script that started the server can read where it is.
        println!("listening on http://{address}");
        let _ = std::io::stdout().flush();

        let stopping = Arc::new(Notify::new());
        let signalled = stopping.clone();
        let shutdown = async move {
            stop_signal().await;
            eprintln!("stopping: ending the requests in flight");
            signalled.notify_one();
        };
        let mut serving = pin!(engine_server::run_with_key(
            listener,
            state.clone(),
            shutdown,
            key
        ));
        let mut overdue = pin!(async {
            stopping.notified().await;
            tokio::time::sleep(CLOSE_GRACE).await;
        });
        let served = std::future::poll_fn(|cx| {
            if let Poll::Ready(result) = serving.as_mut().poll(cx) {
                return Poll::Ready(Some(result));
            }
            overdue.as_mut().poll(cx).map(|()| None)
        })
        .await;
        match served {
            Some(result) => result.map_err(|e| format!("the server failed: {e}")),
            None => {
                tracing::warn!(
                    "connections were still open {} s after the engine stopped; closing them",
                    CLOSE_GRACE.as_secs()
                );
                Ok(state.shutdown_report())
            }
        }
    })?;
    // Tasks still holding a connection are dropped with the runtime.
    runtime.shutdown_timeout(Duration::from_secs(1));

    match report {
        Some(report) if report.is_clean() => {
            let s = &report.metrics.scheduler;
            eprintln!(
                "stopped cleanly: {} requests completed, {} cancelled, {} failed, {} tokens \
                 generated",
                s.completed, s.cancelled, s.failed, s.generated_tokens
            );
            Ok(ExitCode::SUCCESS)
        }
        Some(report) => {
            eprintln!(
                "stopped, not cleanly: fault {:?}, leak {:?}, I/O error {:?}, execution thread \
                 joined: {}",
                report.fault, report.leak, report.io_error, report.execution_thread_joined
            );
            Ok(ExitCode::FAILURE)
        }
        None => {
            eprintln!("stopped; the engine gave no shutdown report");
            Ok(ExitCode::FAILURE)
        }
    }
}
