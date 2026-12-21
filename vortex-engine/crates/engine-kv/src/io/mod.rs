//! The NVMe tier: `kv_cache.bin` and the engines that move blocks to and from it.
//!
//! # The file
//!
//! [`NvmeFile`] is a scratch file of equally sized slots, one KV block each. Slot `i` is at byte
//! offset `4096 + i * slot_bytes`: the first 4 KiB hold a header, and every offset and length is
//! a multiple of 4 KiB (invariant 3). The file is opened for Direct I/O, `O_DIRECT` on Linux and
//! `F_NOCACHE` on macOS, so a spilled block does not also occupy the page cache; spilling exists
//! to free memory, and a kernel copy of the block would undo it. If Direct I/O cannot be had the
//! open fails (invariant 5); buffered I/O is used only when asked for, and says so in the log.
//!
//! The file is not a persistent cache. The index that gives its blocks meaning lives in memory,
//! so the file is emptied when opened and deleted when dropped.
//!
//! # The engines
//!
//! An [`IoEngine`] takes read and write requests on raw buffers and reports completions later;
//! nothing in the control plane waits for the disk. Linux uses `io_uring`; macOS (and Linux when
//! asked) uses a pool of threads calling `pread`/`pwrite`.

mod threadpool;
#[cfg(target_os = "linux")]
mod uring;

pub use threadpool::ThreadPoolEngine;
#[cfg(target_os = "linux")]
pub use uring::UringEngine;

use crate::pool::HostPool;
use engine_core::{DIRECT_IO_ALIGN, EngineError, Result, ensure_direct_io_aligned};
use std::fs::{File, OpenOptions};
use std::io::Read;
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Bytes at the start of the file that hold the header; the first slot starts here.
pub const HEADER_BYTES: u64 = DIRECT_IO_ALIGN;

const MAGIC: &[u8; 16] = b"vortex-kv-cache\n";
const FORMAT_VERSION: u32 = 1;

/// Which [`IoEngine`] to use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IoEngineKind {
    /// `io_uring` on Linux, the thread pool elsewhere.
    #[default]
    Platform,
    /// Linux only. Fails if the kernel or the sandbox does not allow `io_uring`; it never falls
    /// back to the thread pool by itself.
    Uring,
    /// `pread`/`pwrite` on worker threads. Works on every unix.
    ThreadPool,
}

/// One transfer between a memory buffer and the file.
#[derive(Debug, Clone, Copy)]
pub struct IoRequest {
    /// Chosen by the caller and returned in the completion. Must be below the engine's
    /// [`capacity`](IoEngine::capacity) and not in flight already.
    pub id: u32,
    /// `true` writes the buffer to the file; `false` fills the buffer from the file.
    pub write: bool,
    /// Byte offset in the file.
    pub offset: u64,
    pub buf: *mut u8,
    pub len: usize,
}

// SAFETY: a request is plain data. The pointer is only dereferenced by an engine, under the
// contract of `IoEngine::submit`, which gives the engine the buffer until the request completes.
unsafe impl Send for IoRequest {}

#[derive(Debug)]
pub struct IoCompletion {
    pub id: u32,
    /// `Ok` only if the whole buffer was transferred.
    pub result: std::io::Result<()>,
}

/// Asynchronous reads and writes on one file.
pub trait IoEngine: Send {
    fn name(&self) -> &'static str;

    /// Most requests that may be in flight at once.
    fn capacity(&self) -> usize;

    fn in_flight(&self) -> usize;

    /// Starts a transfer. Returns `WouldBlock` if [`capacity`](Self::capacity) requests are
    /// already in flight.
    ///
    /// # Safety
    /// `req.buf` must be valid for `req.len` bytes until the request's completion has been
    /// returned by [`reap`](Self::reap) (or the engine has been dropped). For a read, nothing
    /// else may access the buffer during that time; for a write, nothing may modify it.
    unsafe fn submit(&mut self, req: IoRequest) -> std::io::Result<()>;

    /// Appends finished requests to `out`. With `wait`, blocks until at least one has finished,
    /// unless none is in flight. Pushes at most [`capacity`](Self::capacity) completions, so an
    /// `out` with that much spare capacity is never grown.
    fn reap(&mut self, wait: bool, out: &mut Vec<IoCompletion>) -> std::io::Result<()>;
}

/// `kv_cache.bin`: see the module documentation.
pub struct NvmeFile {
    file: Arc<File>,
    path: PathBuf,
    slot_bytes: u64,
    slots: u32,
    direct: bool,
}

impl NvmeFile {
    /// Creates the file with room for `slots` blocks of `slot_bytes` bytes (a multiple of 4 KiB).
    ///
    /// An existing file at `path` is reused only if it is empty or is a vortex KV cache file;
    /// anything else is refused rather than overwritten. The file is locked, so two caches
    /// cannot share it.
    pub fn create(path: &Path, slots: u32, slot_bytes: usize, direct: bool) -> Result<Self> {
        ensure_direct_io_aligned("KV slot size", slot_bytes as u64)?;
        if slots == 0 || slot_bytes == 0 {
            return Err(EngineError::Config(
                "the NVMe tier needs at least one slot of at least 4096 bytes".to_owned(),
            ));
        }
        let total = (slots as u64)
            .checked_mul(slot_bytes as u64)
            .and_then(|bytes| bytes.checked_add(HEADER_BYTES))
            .filter(|&bytes| bytes <= i64::MAX as u64)
            .ok_or_else(|| {
                EngineError::Config(format!(
                    "{slots} NVMe slots of {slot_bytes} bytes overflow a file offset"
                ))
            })?;
        refuse_foreign_file(path)?;

        let mut options = OpenOptions::new();
        options.read(true).write(true).create(true);
        apply_direct_open_flags(&mut options, direct)?;
        let file = options
            .open(path)
            .map_err(|e| EngineError::io(open_verb(direct), path, e))?;
        // SAFETY: `flock` is called on a descriptor this function owns.
        if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
            return Err(EngineError::io(
                "lock (is another engine using it?)",
                path,
                std::io::Error::last_os_error(),
            ));
        }
        apply_direct_fd_flags(&file, direct)
            .map_err(|e| EngineError::io("turn off caching (F_NOCACHE) on", path, e))?;
        if !direct {
            tracing::warn!(
                path = %path.display(),
                "KV cache file opened with buffered I/O because direct_io is off; spilled blocks \
                 will also occupy the page cache"
            );
        }
        file.set_len(0)
            .and_then(|()| file.set_len(total))
            .map_err(|e| EngineError::io("size", path, e))?;

        // The header goes through the same descriptor, so it needs an aligned buffer too.
        let mut header = HostPool::new(1, HEADER_BYTES as usize, false)?;
        let bytes = header.slot_mut(0);
        bytes[..16].copy_from_slice(MAGIC);
        bytes[16..20].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
        bytes[20..24].copy_from_slice(&slots.to_le_bytes());
        bytes[24..32].copy_from_slice(&(slot_bytes as u64).to_le_bytes());
        file.write_all_at(header.slot(0), 0)
            .map_err(|e| EngineError::io("write the header of", path, e))?;

        Ok(NvmeFile {
            file: Arc::new(file),
            path: path.to_path_buf(),
            slot_bytes: slot_bytes as u64,
            slots,
            direct,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn slots(&self) -> u32 {
        self.slots
    }

    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes as usize
    }

    pub fn is_direct(&self) -> bool {
        self.direct
    }

    pub fn file(&self) -> &Arc<File> {
        &self.file
    }

    /// Byte offset of a slot: what `BlockMeta::nvme_lba` holds. Always a multiple of 4 KiB and
    /// never 0.
    pub fn lba(&self, slot: u32) -> u64 {
        debug_assert!(slot < self.slots);
        HEADER_BYTES + u64::from(slot) * self.slot_bytes
    }

    /// The slot at a byte offset returned by [`lba`](Self::lba).
    pub fn slot_at(&self, lba: u64) -> u32 {
        debug_assert!(lba >= HEADER_BYTES && (lba - HEADER_BYTES) % self.slot_bytes == 0);
        ((lba - HEADER_BYTES) / self.slot_bytes) as u32
    }
}

impl Drop for NvmeFile {
    fn drop(&mut self) {
        // Scratch data: nothing can read it without the in-memory index.
        let _ = std::fs::remove_file(&self.path);
    }
}

/// Refuses a path that holds something other than a KV cache file.
fn refuse_foreign_file(path: &Path) -> Result<()> {
    let metadata = match std::fs::metadata(path) {
        Ok(metadata) => metadata,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(EngineError::io("inspect", path, e)),
    };
    let ours = metadata.is_file() && {
        let mut start = [0u8; 16];
        metadata.len() == 0
            || File::open(path)
                .and_then(|mut f| f.read_exact(&mut start))
                .is_ok_and(|()| &start == MAGIC)
    };
    if ours {
        Ok(())
    } else {
        Err(EngineError::Config(format!(
            "{} exists and is not a vortex KV cache file; refusing to overwrite it",
            path.display()
        )))
    }
}

fn open_verb(direct: bool) -> &'static str {
    if direct {
        "open for Direct I/O"
    } else {
        "open"
    }
}

#[cfg(target_os = "linux")]
fn apply_direct_open_flags(options: &mut OpenOptions, direct: bool) -> Result<()> {
    use std::os::unix::fs::OpenOptionsExt;
    if direct {
        options.custom_flags(libc::O_DIRECT);
    }
    Ok(())
}

#[cfg(target_os = "macos")]
fn apply_direct_open_flags(_options: &mut OpenOptions, _direct: bool) -> Result<()> {
    Ok(())
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn apply_direct_open_flags(_options: &mut OpenOptions, direct: bool) -> Result<()> {
    if direct {
        return Err(EngineError::Unsupported(
            "Direct I/O for the KV cache file is implemented for Linux and macOS only".to_owned(),
        ));
    }
    Ok(())
}

#[cfg(target_os = "macos")]
fn apply_direct_fd_flags(file: &File, direct: bool) -> std::io::Result<()> {
    if direct {
        // SAFETY: `fcntl` is called on a descriptor the caller owns.
        if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1) } == -1 {
            return Err(std::io::Error::last_os_error());
        }
    }
    Ok(())
}

#[cfg(not(target_os = "macos"))]
fn apply_direct_fd_flags(_file: &File, _direct: bool) -> std::io::Result<()> {
    Ok(())
}

/// Opens the engine `kind` names for `file`, allowing `depth` requests in flight. `threads` is
/// the size of the thread pool, when that engine is used.
pub fn open_engine(
    kind: IoEngineKind,
    file: &NvmeFile,
    depth: u32,
    threads: u32,
) -> Result<Box<dyn IoEngine>> {
    if depth == 0 {
        return Err(EngineError::Config("I/O depth is zero".to_owned()));
    }
    let uring = match kind {
        IoEngineKind::Uring => true,
        IoEngineKind::ThreadPool => false,
        IoEngineKind::Platform => cfg!(target_os = "linux"),
    };
    if uring {
        open_uring(file, depth)
    } else {
        if threads == 0 {
            return Err(EngineError::Config(
                "the I/O thread pool needs at least one thread".to_owned(),
            ));
        }
        let engine = ThreadPoolEngine::new(Arc::clone(file.file()), threads, depth)
            .map_err(|e| EngineError::io("start I/O threads for", file.path(), e))?;
        Ok(Box::new(engine))
    }
}

#[cfg(target_os = "linux")]
fn open_uring(file: &NvmeFile, depth: u32) -> Result<Box<dyn IoEngine>> {
    match UringEngine::new(Arc::clone(file.file()), depth) {
        Ok(engine) => Ok(Box::new(engine)),
        Err(e) => Err(EngineError::Backend {
            backend: "io_uring",
            reason: format!(
                "cannot set up a ring of {depth} entries: {e}. The kernel or the sandbox (a \
                 container's seccomp profile, for example) may forbid io_uring; the thread-pool \
                 engine has to be selected explicitly to run without it"
            ),
        }),
    }
}

#[cfg(not(target_os = "linux"))]
fn open_uring(_file: &NvmeFile, _depth: u32) -> Result<Box<dyn IoEngine>> {
    Err(EngineError::Unsupported(
        "the io_uring engine exists on Linux only".to_owned(),
    ))
}
