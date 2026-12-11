//! The cache file and the asynchronous I/O engines, tested without the cache on top.

use engine_core::EngineError;
use engine_kv::HostPool;
use engine_kv::io::{
    HEADER_BYTES, IoCompletion, IoEngine, IoEngineKind, IoRequest, NvmeFile, open_engine,
};
use std::os::unix::fs::FileExt;

const SLOT: usize = 8192;

fn pattern(seed: u32, out: &mut [u8]) {
    let mut x = seed.wrapping_mul(2_654_435_761) | 1;
    for byte in out {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        *byte = x as u8;
    }
}

/// Submits `requests` (at most the engine's capacity at a time) and waits for all of them.
fn run_all(engine: &mut dyn IoEngine, requests: &[IoRequest]) -> Vec<IoCompletion> {
    let mut done = Vec::new();
    for batch in requests.chunks(engine.capacity()) {
        for request in batch {
            // SAFETY: every buffer is a slot of a pool that outlives this function, and no two
            // requests of a batch name the same slot.
            unsafe { engine.submit(*request) }.unwrap();
        }
        let target = done.len() + batch.len();
        while done.len() < target {
            engine.reap(true, &mut done).unwrap();
        }
        assert_eq!(engine.in_flight(), 0);
    }
    done
}

fn write_then_read_back(kind: IoEngineKind, direct: bool, depth: u32) {
    const SLOTS: u32 = 24;
    let dir = tempfile::tempdir().unwrap();
    let file = NvmeFile::create(&dir.path().join("kv_cache.bin"), SLOTS, SLOT, direct).unwrap();
    assert_eq!(file.is_direct(), direct);
    let mut engine = open_engine(kind, &file, depth, 3).unwrap();
    assert_eq!(engine.capacity(), depth as usize);

    let mut source = HostPool::new(SLOTS, SLOT, false).unwrap();
    let readback = HostPool::new(SLOTS, SLOT, false).unwrap();
    for slot in 0..SLOTS {
        pattern(slot + 1, source.slot_mut(slot));
    }
    // Written in a scrambled order, ids reused batch after batch.
    let order: Vec<u32> = (0..SLOTS).map(|i| (i * 7 + 3) % SLOTS).collect();
    let request = |n: usize, slot: u32, write: bool, pool: &HostPool| IoRequest {
        id: (n % depth as usize) as u32,
        write,
        offset: file.lba(slot),
        buf: pool.slot_ptr(slot).as_ptr(),
        len: SLOT,
    };
    let writes: Vec<IoRequest> = order
        .iter()
        .enumerate()
        .map(|(n, &slot)| request(n, slot, true, &source))
        .collect();
    for completion in run_all(engine.as_mut(), &writes) {
        completion.result.unwrap();
    }

    // The file holds each slot at its offset, seen through an unrelated descriptor.
    let plain = std::fs::File::open(file.path()).unwrap();
    let mut on_disk = vec![0u8; SLOT];
    for slot in 0..SLOTS {
        plain.read_exact_at(&mut on_disk, file.lba(slot)).unwrap();
        assert!(on_disk == source.slot(slot), "slot {slot} differs on disk");
    }

    let reads: Vec<IoRequest> = order
        .iter()
        .rev()
        .enumerate()
        .map(|(n, &slot)| request(n, slot, false, &readback))
        .collect();
    for completion in run_all(engine.as_mut(), &reads) {
        completion.result.unwrap();
    }
    for slot in 0..SLOTS {
        assert!(
            readback.slot(slot) == source.slot(slot),
            "slot {slot} read back differently"
        );
    }

    // A read past the end of the file is an error on that request only.
    // SAFETY: as in `run_all`.
    unsafe {
        engine.submit(IoRequest {
            offset: file.lba(SLOTS - 1) + SLOT as u64,
            ..request(0, 0, false, &readback)
        })
    }
    .unwrap();
    let mut done = Vec::new();
    while done.is_empty() {
        engine.reap(true, &mut done).unwrap();
    }
    assert!(done[0].result.is_err(), "a read past the end must fail");
    // SAFETY: as in `run_all`.
    unsafe { engine.submit(request(0, 5, false, &readback)) }.unwrap();
    done.clear();
    while done.is_empty() {
        engine.reap(true, &mut done).unwrap();
    }
    done[0].result.as_ref().unwrap();

    // More than `depth` at once is refused, not queued without bound.
    for n in 0..depth as usize {
        // SAFETY: as in `run_all`.
        unsafe { engine.submit(request(n, n as u32, false, &readback)) }.unwrap();
    }
    // SAFETY: as in `run_all`.
    let refused = unsafe { engine.submit(request(0, 20, false, &readback)) };
    assert_eq!(refused.unwrap_err().kind(), std::io::ErrorKind::WouldBlock);
    // Dropping the engine with requests in flight waits for them: the pools are freed after.
    drop(engine);
}

#[test]
fn thread_pool_direct_io() {
    write_then_read_back(IoEngineKind::ThreadPool, true, 5);
    write_then_read_back(IoEngineKind::ThreadPool, true, 1);
}

#[test]
fn thread_pool_buffered_io() {
    write_then_read_back(IoEngineKind::ThreadPool, false, 8);
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "needs io_uring, which Docker's default seccomp profile forbids"]
fn io_uring_direct_and_buffered_io() {
    write_then_read_back(IoEngineKind::Uring, true, 4);
    write_then_read_back(IoEngineKind::Uring, true, 1);
    write_then_read_back(IoEngineKind::Uring, false, 8);
    write_then_read_back(IoEngineKind::Platform, true, 8);
}

/// Where io_uring is forbidden, asking for it (or for the platform default, which on Linux is
/// io_uring) is an error that says so. It is never replaced by the thread pool behind the
/// caller's back.
#[cfg(target_os = "linux")]
#[test]
fn io_uring_is_never_silently_replaced() {
    let dir = tempfile::tempdir().unwrap();
    let file = NvmeFile::create(&dir.path().join("kv_cache.bin"), 2, SLOT, true).unwrap();
    for kind in [IoEngineKind::Uring, IoEngineKind::Platform] {
        match open_engine(kind, &file, 4, 2) {
            Ok(engine) => assert_eq!(engine.name(), "io_uring"),
            Err(EngineError::Backend {
                backend: "io_uring",
                reason,
            }) => {
                assert!(reason.contains("thread-pool engine has to be selected explicitly"));
            }
            Err(other) => panic!("{other}"),
        }
    }
}

#[cfg(not(target_os = "linux"))]
#[test]
fn io_uring_is_unsupported_off_linux() {
    let dir = tempfile::tempdir().unwrap();
    let file = NvmeFile::create(&dir.path().join("kv_cache.bin"), 2, SLOT, true).unwrap();
    let result = open_engine(IoEngineKind::Uring, &file, 4, 2);
    assert!(matches!(result, Err(EngineError::Unsupported(_))));
    let platform = open_engine(IoEngineKind::Platform, &file, 4, 2).unwrap();
    assert_eq!(platform.name(), "thread pool (pread/pwrite)");
}

#[test]
fn the_file_has_a_header_and_4k_aligned_slots() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("kv_cache.bin");
    let file = NvmeFile::create(&path, 10, 3 * 4096, true).unwrap();
    assert_eq!(
        std::fs::metadata(&path).unwrap().len(),
        4096 + 10 * 3 * 4096
    );
    assert_eq!(HEADER_BYTES, 4096);
    for slot in 0..10 {
        let lba = file.lba(slot);
        assert_eq!(lba % 4096, 0);
        assert_eq!(lba, 4096 + u64::from(slot) * 3 * 4096);
        assert_eq!(file.slot_at(lba), slot);
    }
    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(&bytes[..16], b"vortex-kv-cache\n");
    assert_eq!(bytes[16..20], 1u32.to_le_bytes());
    assert_eq!(bytes[20..24], 10u32.to_le_bytes());
    assert_eq!(bytes[24..32], (3u64 * 4096).to_le_bytes());

    // Slot sizes that are not a multiple of 4 KiB are an alignment error, not rounded.
    let unaligned = NvmeFile::create(&dir.path().join("other.bin"), 4, 6000, true);
    assert!(
        matches!(unaligned, Err(EngineError::Alignment { .. })),
        "{:?}",
        unaligned.err()
    );
    assert!(!dir.path().join("other.bin").exists());
    let empty = NvmeFile::create(&dir.path().join("other.bin"), 0, 4096, true);
    assert!(matches!(empty, Err(EngineError::Config(_))));

    drop(file);
    assert!(!path.exists(), "the scratch file is removed with its owner");
}

#[test]
fn the_file_is_locked_and_foreign_files_are_never_overwritten() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("kv_cache.bin");
    let first = NvmeFile::create(&path, 4, SLOT, true).unwrap();
    let size = std::fs::metadata(&path).unwrap().len();

    // A second engine on the same file is refused, and the first one's file is left alone.
    let second = NvmeFile::create(&path, 9, SLOT, true);
    match second {
        Err(EngineError::Io { op, .. }) => assert!(op.starts_with("lock"), "{op}"),
        other => panic!("expected a lock error, got {:?}", other.err()),
    }
    assert_eq!(std::fs::metadata(&path).unwrap().len(), size);
    assert!(path.exists());
    drop(first);

    // A cache file left behind by a crashed engine is taken over.
    let mut stale = vec![0u8; 3 * 4096];
    stale[..16].copy_from_slice(b"vortex-kv-cache\n");
    std::fs::write(&path, &stale).unwrap();
    let reused = NvmeFile::create(&path, 4, SLOT, true).unwrap();
    assert_eq!(std::fs::metadata(&path).unwrap().len(), size);
    drop(reused);

    // Anything else at that path is refused and not touched: not truncated, not deleted.
    for (name, contents) in [
        ("notes.txt", &b"the only copy of something important"[..]),
        (
            "model.gguf",
            &b"GGUF\x03\x00\x00\x00 and then a very large model"[..],
        ),
        ("short", &b"vortex"[..]),
    ] {
        let foreign = dir.path().join(name);
        std::fs::write(&foreign, contents).unwrap();
        let refused = NvmeFile::create(&foreign, 4, SLOT, true);
        assert!(matches!(refused, Err(EngineError::Config(_))), "{name}");
        assert_eq!(
            std::fs::read(&foreign).unwrap(),
            contents,
            "{name} was modified"
        );
    }
    let directory = NvmeFile::create(dir.path(), 4, SLOT, true);
    assert!(matches!(directory, Err(EngineError::Config(_))));
}
