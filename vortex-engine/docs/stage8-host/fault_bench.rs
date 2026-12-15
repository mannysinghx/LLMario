//! How fast can the host read scattered rows of a large mapped table when they are not resident?
//! Stage 8 (docs/STAGE8_STEP_MEASUREMENTS.md): Qwen4's n-gram table, 160,003,584 rows of 72
//! bytes, read 16 rows a token. Each variant reads its own fresh random rows, so every read is
//! as cold as the page cache allows.
//!
//! rustc -O --edition 2021 fault_bench.rs -o /tmp/fault_bench
//! fault_bench <file> <table offset> <rows> <row bytes> <batches> <rows a batch>
//!
//! macOS only (F_RDADVISE). Reads only; maps the file read-only.

use std::fs::File;
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;
use std::sync::{Arc, Barrier};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

unsafe extern "C" {
    fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
    fn madvise(addr: *mut u8, len: usize, advice: i32) -> i32;
    fn fcntl(fd: i32, cmd: i32, ...) -> i32;
}
const PROT_READ: i32 = 1;
const MAP_SHARED: i32 = 1;
const MADV_WILLNEED: i32 = 3;
const F_RDADVISE: i32 = 44;
const PAGE: usize = 16384;

#[repr(C)]
struct Radvisory {
    ra_offset: i64,
    ra_count: i32,
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

fn touch(p: *const u8, len: usize) -> u64 {
    let mut s = 0u64;
    for i in 0..len {
        s = s.wrapping_add(unsafe { std::ptr::read_volatile(p.add(i)) } as u64);
    }
    s
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let file = File::open(&a[1]).unwrap();
    let table: usize = a[2].parse().unwrap();
    let rows: usize = a[3].parse().unwrap();
    let row_bytes: usize = a[4].parse().unwrap();
    let batches: usize = a[5].parse().unwrap();
    let per: usize = a[6].parse().unwrap();
    let len = file.metadata().unwrap().len() as usize;
    let fd = file.as_raw_fd();
    let base = unsafe { mmap(std::ptr::null_mut(), len, PROT_READ, MAP_SHARED, fd, 0) };
    assert!(base as isize != -1, "mmap failed");
    let base_addr = base as usize;
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ (Instant::now().elapsed().as_nanos() as u64 | 1));
    for _ in 0..(Instant::now().elapsed().subsec_nanos() % 97) {
        rng.next();
    }
    let mut pick = |n: usize| -> Vec<usize> {
        (0..n)
            .map(|_| table + (rng.next() as usize % rows) * row_bytes)
            .collect()
    };
    let check = AtomicU64::new(0);

    // A persistent pool of `per` threads, each reading one row a batch.
    let pool_rows: Arc<Vec<AtomicU64>> = Arc::new((0..per).map(|_| AtomicU64::new(0)).collect());
    let start = Arc::new(Barrier::new(per + 1));
    let done = Arc::new(Barrier::new(per + 1));
    for i in 0..per {
        let (pool_rows, start, done) = (pool_rows.clone(), start.clone(), done.clone());
        std::thread::spawn(move || loop {
            start.wait();
            let off = pool_rows[i].load(Ordering::Relaxed) as usize;
            std::hint::black_box(touch((base_addr + off) as *const u8, row_bytes));
            done.wait();
        });
    }

    let variants = [
        "serial touch",
        "madvise WILLNEED all, then touch",
        "F_RDADVISE all, then touch",
        "scoped threads, one row each",
        "persistent pool, one row each",
        "pread, scoped threads",
    ];
    let mut times = vec![Vec::new(); variants.len()];
    for b in 0..batches {
        for (v, t) in times.iter_mut().enumerate() {
            let offs = pick(per);
            let began = Instant::now();
            match v {
                0 => {
                    for &o in &offs {
                        check.fetch_add(touch(unsafe { base.add(o) }, row_bytes), Ordering::Relaxed);
                    }
                }
                1 => {
                    for &o in &offs {
                        let p = o / PAGE * PAGE;
                        let end = (o + row_bytes).div_ceil(PAGE) * PAGE;
                        unsafe { madvise(base.add(p), end - p, MADV_WILLNEED) };
                    }
                    for &o in &offs {
                        check.fetch_add(touch(unsafe { base.add(o) }, row_bytes), Ordering::Relaxed);
                    }
                }
                2 => {
                    for &o in &offs {
                        let ra = Radvisory { ra_offset: o as i64, ra_count: row_bytes as i32 };
                        unsafe { fcntl(fd, F_RDADVISE, &ra as *const Radvisory) };
                    }
                    for &o in &offs {
                        check.fetch_add(touch(unsafe { base.add(o) }, row_bytes), Ordering::Relaxed);
                    }
                }
                3 => {
                    std::thread::scope(|s| {
                        for &o in &offs {
                            let check = &check;
                            s.spawn(move || {
                                check.fetch_add(
                                    touch((base_addr + o) as *const u8, row_bytes),
                                    Ordering::Relaxed,
                                )
                            });
                        }
                    });
                }
                4 => {
                    for (i, &o) in offs.iter().enumerate() {
                        pool_rows[i].store(o as u64, Ordering::Relaxed);
                    }
                    start.wait();
                    done.wait();
                }
                _ => {
                    std::thread::scope(|s| {
                        for &o in &offs {
                            let (file, check) = (&file, &check);
                            s.spawn(move || {
                                let mut buf = vec![0u8; row_bytes];
                                file.read_exact_at(&mut buf, o as u64).unwrap();
                                check.fetch_add(buf.iter().map(|&x| x as u64).sum(), Ordering::Relaxed);
                            });
                        }
                    });
                }
            }
            t.push(began.elapsed().as_secs_f64() * 1e6);
        }
        if b == 0 {
            // The first batch also pays for code and thread start-up; it is reported apart.
            for t in times.iter_mut() {
                t.clear();
            }
        }
    }
    println!("batches {batches} (the first dropped), {per} rows a batch, {row_bytes} bytes a row");
    for (name, t) in variants.iter().zip(&mut times) {
        t.sort_by(f64::total_cmp);
        let n = t.len();
        println!(
            "{name:36} median {:9.1} us  p10 {:9.1}  p90 {:9.1}  per row {:7.1} us",
            t[n / 2],
            t[n / 10],
            t[n * 9 / 10],
            t[n / 2] / per as f64
        );
    }
    eprintln!("check {}", check.load(Ordering::Relaxed));
}
