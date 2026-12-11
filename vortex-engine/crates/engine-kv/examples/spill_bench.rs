//! Times the KV spill file with Direct I/O against ordinary (buffered) I/O.
//!
//! ```text
//! cargo run --release -p engine-kv --example spill_bench -- --dir <directory> [options]
//!
//!   --dir <path>        where the scratch file is created (it is deleted afterwards); this is
//!                       the drive being measured
//!   --block-mib <n>     size of one KV block in MiB (default 2: 16 tokens of a 32-layer model
//!                       with 8 KV heads of 128 dimensions in FP16)
//!   --blocks <n>        blocks written and read back per run (default 128)
//!   --rounds <n>        runs per mode; the modes alternate (default 3)
//!   --depth <n>         transfers in flight (default 8)
//!   --threads <n>       threads of the thread-pool engine (default 4)
//!   --engine <name>     platform (default) | threadpool | uring
//! ```
//!
//! Each run writes every block, forces the data to the device, and reads every block back,
//! checking the contents. It reports throughput and how much the kernel's file cache grew.
//!
//! How to read the numbers:
//! - A buffered write returns when the data is in the kernel's cache, not on the drive, so its
//!   "write" figure is the speed of a memory copy. "write+sync" is the comparable figure; the
//!   sync is `File::sync_all`, which on macOS also empties the drive's own write cache
//!   (`F_FULLFSYNC`), in both modes.
//! - A buffered read straight after a write is served from that cache. It is fast because the
//!   blocks are still in RAM, which is exactly what spilling them was meant to stop.
//! - "cache growth" is that cost: memory the spilled blocks still occupy. The counter is
//!   system-wide, so other programs' file activity adds noise to it.

use engine_kv::HostPool;
use engine_kv::io::{IoEngine, IoEngineKind, IoRequest, NvmeFile, open_engine};
use std::error::Error;
use std::path::PathBuf;
use std::time::{Duration, Instant};

const PAGE: usize = 4096;
const MIB: f64 = 1024.0 * 1024.0;

struct Args {
    dir: PathBuf,
    block_bytes: usize,
    blocks: u32,
    rounds: u32,
    depth: u32,
    threads: u32,
    engine: IoEngineKind,
}

fn parse_args() -> Result<Args, String> {
    let mut args = Args {
        dir: PathBuf::new(),
        block_bytes: 2 << 20,
        blocks: 128,
        rounds: 3,
        depth: 8,
        threads: 4,
        engine: IoEngineKind::Platform,
    };
    let mut words = std::env::args().skip(1);
    while let Some(flag) = words.next() {
        let value = words
            .next()
            .ok_or_else(|| format!("{flag} needs a value"))?;
        let number = || {
            value
                .parse::<u32>()
                .ok()
                .filter(|&n| n > 0)
                .ok_or_else(|| format!("{flag} takes a positive number, not '{value}'"))
        };
        match flag.as_str() {
            "--dir" => args.dir = PathBuf::from(&value),
            "--block-mib" => args.block_bytes = (number()? as usize) << 20,
            "--blocks" => args.blocks = number()?,
            "--rounds" => args.rounds = number()?,
            "--depth" => args.depth = number()?,
            "--threads" => args.threads = number()?,
            "--engine" => {
                args.engine = match value.as_str() {
                    "platform" => IoEngineKind::Platform,
                    "threadpool" => IoEngineKind::ThreadPool,
                    "uring" => IoEngineKind::Uring,
                    other => return Err(format!("unknown engine '{other}'")),
                }
            }
            other => return Err(format!("unknown option '{other}'")),
        }
    }
    if args.dir.as_os_str().is_empty() {
        return Err("--dir <directory> is required: it selects the drive to measure".to_owned());
    }
    Ok(args)
}

/// Incompressible filler, different for every seed.
fn fill(seed: u64, out: &mut [u8]) {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    for chunk in out.chunks_mut(8) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        chunk.copy_from_slice(&x.to_le_bytes()[..chunk.len()]);
    }
}

/// Marks every 4 KiB page of a buffer with the block and page it belongs to.
fn stamp(buffer: &mut [u8], block: u32) {
    for (page, bytes) in buffer.chunks_mut(PAGE).enumerate() {
        bytes[..4].copy_from_slice(&block.to_le_bytes());
        bytes[4..8].copy_from_slice(&(page as u32).to_le_bytes());
    }
}

/// Whether `buffer` is block `block` as written: the right stamps, and the filler in between.
fn intact(buffer: &[u8], filler: &[u8], block: u32) -> bool {
    buffer
        .chunks(PAGE)
        .zip(filler.chunks(PAGE))
        .enumerate()
        .all(|(page, (bytes, filler))| {
            bytes[..4] == block.to_le_bytes()
                && bytes[4..8] == (page as u32).to_le_bytes()
                && bytes[8..] == filler[8..]
        })
}

/// Bytes of file data the kernel holds in memory, system-wide.
fn file_cache_bytes() -> Option<u64> {
    if cfg!(target_os = "macos") {
        let output = std::process::Command::new("vm_stat").output().ok()?;
        let text = String::from_utf8(output.stdout).ok()?;
        let number = |line: &str| {
            line.split(|c: char| !c.is_ascii_digit())
                .find(|word| !word.is_empty())
                .and_then(|word| word.parse::<u64>().ok())
        };
        let page_size = number(text.lines().next()?)?;
        let pages = number(text.lines().find(|l| l.starts_with("File-backed pages"))?)?;
        Some(pages * page_size)
    } else {
        let text = std::fs::read_to_string("/proc/meminfo").ok()?;
        let line = text.lines().find(|l| l.starts_with("Cached:"))?;
        let kib = line.split_whitespace().nth(1)?.parse::<u64>().ok()?;
        Some(kib * 1024)
    }
}

/// Writes or reads every block, `depth` at a time, and returns the time spent in the transfers
/// (stamping and checking the buffers is not counted).
fn transfer(
    engine: &mut dyn IoEngine,
    file: &NvmeFile,
    args: &Args,
    buffers: &mut HostPool,
    filler: &HostPool,
    write: bool,
) -> Result<Duration, Box<dyn Error>> {
    let mut elapsed = Duration::ZERO;
    let mut done = Vec::with_capacity(args.depth as usize);
    let mut first = 0;
    while first < args.blocks {
        let count = args.depth.min(args.blocks - first);
        for j in 0..count {
            if write {
                stamp(buffers.slot_mut(j), first + j);
            } else {
                // So that a read that transfers nothing cannot pass the check below.
                buffers.slot_mut(j)[..8].fill(0xFF);
            }
        }
        let started = Instant::now();
        for j in 0..count {
            let request = IoRequest {
                id: j,
                write,
                offset: file.lba(first + j),
                buf: buffers.slot_ptr(j).as_ptr(),
                len: args.block_bytes,
            };
            // SAFETY: each request names a different slot of `buffers`, which is not touched
            // again until every request of this batch has completed, below.
            unsafe { engine.submit(request) }?;
        }
        done.clear();
        while done.len() < count as usize {
            engine.reap(true, &mut done)?;
        }
        elapsed += started.elapsed();
        for completion in done.drain(..) {
            completion.result?;
        }
        if !write {
            for j in 0..count {
                if !intact(buffers.slot(j), filler.slot(j), first + j) {
                    return Err(format!("block {} was read back changed", first + j).into());
                }
            }
        }
        first += count;
    }
    Ok(elapsed)
}

struct Timing {
    write: Duration,
    sync: Duration,
    read: Duration,
    cache_growth: Option<i64>,
}

fn run_once(
    args: &Args,
    direct: bool,
    buffers: &mut HostPool,
    filler: &HostPool,
) -> Result<Timing, Box<dyn Error>> {
    let path = args
        .dir
        .join(format!("vortex-spill-bench-{}.bin", std::process::id()));
    // Dropping `file` deletes the scratch file, also when a step below fails.
    let file = NvmeFile::create(&path, args.blocks, args.block_bytes, direct)?;
    let mut engine = open_engine(args.engine, &file, args.depth, args.threads)?;
    let before = file_cache_bytes();
    let write = transfer(engine.as_mut(), &file, args, buffers, filler, true)?;
    let started = Instant::now();
    file.file().sync_all()?;
    let sync = started.elapsed();
    let read = transfer(engine.as_mut(), &file, args, buffers, filler, false)?;
    let after = file_cache_bytes();
    Ok(Timing {
        write,
        sync,
        read,
        cache_growth: before.zip(after).map(|(b, a)| a as i64 - b as i64),
    })
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = parse_args().map_err(|message| {
        format!(
            "{message}\nusage: spill_bench --dir <directory> [--block-mib N] [--blocks N] \
                 [--rounds N] [--depth N] [--threads N] [--engine platform|threadpool|uring]"
        )
    })?;
    let total_mib = f64::from(args.blocks) * args.block_bytes as f64 / MIB;
    let mut buffers = HostPool::new(args.depth, args.block_bytes, false)?;
    let mut filler = HostPool::new(args.depth, args.block_bytes, false)?;
    for j in 0..args.depth {
        fill(u64::from(j) + 1, filler.slot_mut(j));
        let pattern = filler.slot(j);
        buffers.slot_mut(j).copy_from_slice(pattern);
    }
    println!(
        "{} blocks of {:.0} MiB = {total_mib:.0} MiB per run in {}, depth {}, {} rounds",
        args.blocks,
        args.block_bytes as f64 / MIB,
        args.dir.display(),
        args.depth,
        args.rounds
    );
    println!(
        "{:<10} {:>5}  {:>11} {:>15} {:>11} {:>14}",
        "mode", "round", "write MiB/s", "write+sync MiB/s", "read MiB/s", "cache growth"
    );
    // [direct, buffered] x [write, write+sync, read, cache growth in MiB]
    let mut results = [
        [vec![], vec![], vec![], vec![]],
        [vec![], vec![], vec![], vec![]],
    ];
    for round in 1..=args.rounds {
        // Alternate which mode goes first, so that neither always runs on a warmer drive.
        let order = if round % 2 == 1 {
            [true, false]
        } else {
            [false, true]
        };
        for direct in order {
            let timing = run_once(&args, direct, &mut buffers, &filler)?;
            let rate = |d: Duration| total_mib / d.as_secs_f64();
            let row = [
                rate(timing.write),
                rate(timing.write + timing.sync),
                rate(timing.read),
                timing.cache_growth.map_or(f64::NAN, |b| b as f64 / MIB),
            ];
            let name = if direct { "direct" } else { "buffered" };
            println!(
                "{name:<10} {round:>5}  {:>11.0} {:>15.0} {:>11.0} {:>10.0} MiB",
                row[0], row[1], row[2], row[3]
            );
            for (column, value) in results[usize::from(!direct)].iter_mut().zip(row) {
                column.push(value);
            }
        }
    }
    for (name, columns) in ["direct", "buffered"].into_iter().zip(results.iter_mut()) {
        println!(
            "{name:<10} {:>5}  {:>11.0} {:>15.0} {:>11.0} {:>10.0} MiB",
            "median",
            median(&mut columns[0]),
            median(&mut columns[1]),
            median(&mut columns[2]),
            median(&mut columns[3])
        );
    }
    Ok(())
}
