//! Model weight files: zero-copy readers for safetensors and GGUF, the block layout of
//! quantised tensor types, and an index of Mixture-of-Experts expert slices.
//!
//! "Zero-copy" means a file is memory-mapped once and every tensor is handed out as a slice of
//! that mapping ([`TensorView::data`]). Opening a model reads only its header; weight pages are
//! faulted in by the kernel when something touches them.
//!
//! Both readers describe tensors the same way ([`TensorEntry`]): a name, a [`Dtype`], a shape
//! with the outermost dimension first, and an absolute byte range in the file. The
//! [`MoeSliceIndex`] is built from those entries and so works for either format.

pub mod dtype;
pub mod gguf;
pub mod moe;
pub mod safetensors;

pub use dtype::{Dtype, QuantLayout};
pub use gguf::{GgufFile, MetaValue};
pub use moe::{ExpertProj, ExpertSlice, MoeSliceIndex};
pub use safetensors::SafetensorsFile;

use engine_core::{EngineError, Result};
use memmap2::Mmap;
use std::fs::File;
use std::path::Path;

/// Where a tensor lives in its file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorEntry {
    pub name: String,
    pub dtype: Dtype,
    /// Dimensions, outermost first (the safetensors and NumPy order). GGUF stores them innermost
    /// first; the GGUF reader reverses them.
    pub shape: Vec<u64>,
    /// Which file of a split set holds the tensor: 0 for a model in one file.
    pub part: u32,
    /// Absolute offset of the first byte in that file.
    pub offset: u64,
    /// Length in bytes.
    pub len: u64,
}

impl TensorEntry {
    /// Number of elements (1 for a scalar).
    pub fn num_elements(&self) -> u64 {
        self.shape.iter().product()
    }
}

/// A tensor's description together with its bytes, borrowed from the file's mapping.
#[derive(Debug, Clone, Copy)]
pub struct TensorView<'a> {
    pub name: &'a str,
    pub dtype: Dtype,
    pub shape: &'a [u64],
    /// Little-endian tensor bytes: a slice of the memory-mapped file, not a copy.
    pub data: &'a [u8],
    /// Which file of a split set `data` is in: 0 for a model in one file.
    pub part: u32,
    /// Absolute offset of `data` in that file.
    pub file_offset: u64,
}

/// Builds the view for `entry` over `mapping`, the mapping of the file (or part) that holds it.
/// Readers validate every entry against its mapping's length when they open a file, so the slice
/// is always in range.
fn view<'a>(entry: &'a TensorEntry, mapping: &'a [u8]) -> TensorView<'a> {
    let start = entry.offset as usize;
    TensorView {
        name: &entry.name,
        dtype: entry.dtype,
        shape: &entry.shape,
        data: &mapping[start..start + entry.len as usize],
        part: entry.part,
        file_offset: entry.offset,
    }
}

/// Maps `path` read-only. `format` names the file type in errors.
fn map_file(path: &Path, format: &'static str) -> Result<Mmap> {
    let file = File::open(path).map_err(|e| EngineError::io("open", path, e))?;
    let len = file
        .metadata()
        .map_err(|e| EngineError::io("stat", path, e))?
        .len();
    if len == 0 {
        return Err(EngineError::format(format, "the file is empty"));
    }
    // SAFETY: the mapping is read-only and private, and it is only ever read through `&[u8]`.
    // The one hazard of mapping a file is another process truncating or rewriting it while it is
    // mapped: a rewrite yields changed tensor bytes (never undefined behaviour, since every byte
    // pattern is a valid `u8`), and a truncation raises SIGBUS on access, which ends the process
    // rather than corrupting it. Model files are not modified while a model is loaded.
    unsafe { Mmap::map(&file) }.map_err(|e| EngineError::io("map", path, e))
}

/// Tells the OS that bytes `offset..offset + len` of `map` will be read soon
/// (`MADV_WILLNEED`), so it starts reading any that are not resident now rather than at the
/// first touch. A hint: the bytes read afterwards are the same either way.
///
/// Checks the whole range itself: memmap2 checks the offset and the length only separately.
/// A range not inside the mapping is `InvalidInput`; on a target without `madvise` the hint
/// is `Unsupported`. Allocates nothing.
pub(crate) fn will_need(map: &Mmap, offset: usize, len: usize) -> std::io::Result<()> {
    if offset.checked_add(len).is_none_or(|end| end > map.len()) {
        return Err(std::io::ErrorKind::InvalidInput.into());
    }
    #[cfg(unix)]
    return map.advise_range(memmap2::Advice::WillNeed, offset, len);
    #[cfg(not(unix))]
    Err(std::io::ErrorKind::Unsupported.into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::ErrorKind;

    /// A temporary file of `len` bytes, mapped.
    fn mapped(len: usize) -> (tempfile::TempDir, Mmap) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("hint.bin");
        std::fs::write(&path, vec![7u8; len]).unwrap();
        let map = map_file(&path, "test").unwrap();
        (dir, map)
    }

    #[test]
    fn will_need_accepts_ranges_inside_the_mapping() {
        let (_dir, map) = mapped(100_000);
        for (offset, len) in [
            (0, 1),
            (0, 100_000),
            (12_345, 72),
            (99_999, 1),
            (40_000, 30_000),
        ] {
            let r = will_need(&map, offset, len);
            if cfg!(unix) {
                r.unwrap_or_else(|e| panic!("{offset}+{len}: {e}"));
            } else {
                assert_eq!(r.unwrap_err().kind(), ErrorKind::Unsupported);
            }
        }
    }

    #[test]
    fn will_need_refuses_a_range_past_the_mapping() {
        let (_dir, map) = mapped(100_000);
        // The second straddles the end, which memmap2 alone accepts: it checks the offset and
        // the length each against the mapping, not their sum.
        for (offset, len) in [(0, 100_001), (99_990, 72), (100_001, 1), (usize::MAX, 2)] {
            let e = will_need(&map, offset, len).unwrap_err();
            assert_eq!(e.kind(), ErrorKind::InvalidInput, "{offset}+{len}");
        }
    }

    /// The hint reaches the kernel: a page of a file that is not in memory comes into memory
    /// without being touched. If the page is in memory before the hint (the file's pages were
    /// cached after all), the test cannot tell and says so rather than passing on nothing.
    #[cfg(unix)]
    #[test]
    fn will_need_reads_cold_pages_in() {
        use std::io::Write;
        use std::os::fd::AsRawFd;
        const LEN: usize = 8 << 20;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("cold.bin");
        {
            let mut file = std::fs::File::create(&path).unwrap();
            // macOS: write around the cache. Linux: write, then drop the cached pages.
            #[cfg(target_os = "macos")]
            {
                // SAFETY: a valid descriptor; F_NOCACHE takes an int.
                let rc = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1) };
                assert_eq!(rc, 0);
            }
            let chunk: Vec<u8> = (0..1usize << 20).map(|i| (i % 251) as u8 | 1).collect();
            for _ in 0..LEN / chunk.len() {
                file.write_all(&chunk).unwrap();
            }
            file.sync_all().unwrap();
            #[cfg(target_os = "linux")]
            {
                // SAFETY: a valid descriptor and a range of the file.
                let rc = unsafe {
                    libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED)
                };
                assert_eq!(rc, 0);
            }
        }
        let map = map_file(&path, "test").unwrap();
        // SAFETY: sysconf has no preconditions.
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
        // A page in the middle: away from any read-ahead of the file's start.
        let at = LEN / 2 / page * page;
        let resident = || {
            let mut flag: libc::c_char = 0;
            // SAFETY: `at` is a page of the live mapping, and `flag` holds one page's byte.
            let rc = unsafe { libc::mincore(map.as_ptr().add(at) as _, page, &mut flag) };
            assert_eq!(rc, 0, "mincore failed");
            flag & 1 != 0
        };
        if resident() {
            eprintln!("inconclusive: the page was in memory before the hint");
            return;
        }
        will_need(&map, at + 100, 72).unwrap();
        let start = std::time::Instant::now();
        while !resident() {
            assert!(
                start.elapsed() < std::time::Duration::from_secs(2),
                "the hinted page did not come into memory"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
}
