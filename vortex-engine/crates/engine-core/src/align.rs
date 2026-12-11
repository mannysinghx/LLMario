//! Alignment arithmetic for Direct I/O (invariant 3 of `CLAUDE.md`).
//!
//! `O_DIRECT` on Linux and `F_NOCACHE` on macOS need file offsets, lengths and buffer addresses
//! that are multiples of the device's logical block size. The engine uses 4 KiB everywhere, which
//! satisfies both 512-byte and 4 KiB-sector drives.

use crate::error::{EngineError, Result};

/// Alignment of every Direct-I/O offset, length and buffer, in bytes.
pub const DIRECT_IO_ALIGN: u64 = 4096;

/// `value` rounded down to a multiple of `align`, which must be a power of two.
pub const fn align_down(value: u64, align: u64) -> u64 {
    assert!(align.is_power_of_two());
    value & !(align - 1)
}

/// `value` rounded up to a multiple of `align`, which must be a power of two. `None` if the
/// result does not fit in a `u64`.
pub const fn align_up(value: u64, align: u64) -> Option<u64> {
    assert!(align.is_power_of_two());
    match value.checked_add(align - 1) {
        Some(v) => Some(v & !(align - 1)),
        None => None,
    }
}

/// Whether `value` is a multiple of `align`, which must be a power of two.
pub const fn is_aligned(value: u64, align: u64) -> bool {
    assert!(align.is_power_of_two());
    value & (align - 1) == 0
}

/// Returns [`EngineError::Alignment`] unless `value` is a multiple of [`DIRECT_IO_ALIGN`].
/// `what` names the quantity in the error ("nvme_lba", "read length").
pub fn ensure_direct_io_aligned(what: &'static str, value: u64) -> Result<()> {
    if is_aligned(value, DIRECT_IO_ALIGN) {
        Ok(())
    } else {
        Err(EngineError::Alignment {
            what,
            value,
            required: DIRECT_IO_ALIGN,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounding() {
        assert_eq!(align_down(0, 4096), 0);
        assert_eq!(align_down(4095, 4096), 0);
        assert_eq!(align_down(4096, 4096), 4096);
        assert_eq!(align_down(8191, 4096), 4096);
        assert_eq!(align_up(0, 4096), Some(0));
        assert_eq!(align_up(1, 4096), Some(4096));
        assert_eq!(align_up(4096, 4096), Some(4096));
        assert_eq!(align_up(4097, 4096), Some(8192));
        assert_eq!(align_up(u64::MAX, 4096), None);
        assert_eq!(align_up(u64::MAX - 4095, 4096), Some(u64::MAX - 4095));
        assert!(is_aligned(0, 4096));
        assert!(is_aligned(12288, 4096));
        assert!(!is_aligned(12289, 4096));
    }

    #[test]
    fn direct_io_check_reports_the_value() {
        assert!(ensure_direct_io_aligned("nvme_lba", 0).is_ok());
        assert!(ensure_direct_io_aligned("nvme_lba", 1 << 30).is_ok());
        match ensure_direct_io_aligned("nvme_lba", 4608) {
            Err(EngineError::Alignment {
                what,
                value,
                required,
            }) => {
                assert_eq!((what, value, required), ("nvme_lba", 4608, 4096));
            }
            other => panic!("expected an alignment error, got {other:?}"),
        }
    }
}
