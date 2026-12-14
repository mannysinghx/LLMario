//! The rotary-embedding table every backend uses.
//!
//! Angles are computed once, in `f64`, and stored as `f32` cosine and sine per position and
//! frequency. The CPU backend reads the table directly and the GPU backends upload it, so all
//! of them rotate by bit-identical factors: differences between backends then come only from
//! the order of their additions, not from each one's own `sin` and `cos`.

use engine_core::{EngineError, Result};

/// `cos` and `sin` for positions `0..positions` of a head of `head_dim` elements: entry
/// `[position * head_dim + 2 * i]` is `cos(position * theta^(-2i / head_dim))` and the entry
/// after it the sine, for `i` in `0..head_dim / 2`.
pub fn rope_table(theta: f32, head_dim: usize, positions: usize) -> Vec<f32> {
    let half = head_dim / 2;
    let mut table = vec![0.0f32; positions * head_dim];
    let freqs: Vec<f64> = (0..half)
        .map(|i| f64::from(theta).powf(-2.0 * i as f64 / head_dim as f64))
        .collect();
    for (p, row) in table.chunks_exact_mut(head_dim.max(1)).enumerate() {
        for (i, freq) in freqs.iter().enumerate() {
            let angle = p as f64 * freq;
            row[2 * i] = angle.cos() as f32;
            row[2 * i + 1] = angle.sin() as f32;
        }
    }
    table
}

/// Which position axis pair `pair` of an interleaved multi-axis rotation (IMRoPE) turns by:
/// 0 is time, 1 height, 2 width and 3 the extra axis. This is ggml's `ggml_mrope_cache_init`
/// with `is_imrope`: the pairs take the first three axes in turn, each for as long as its
/// section lasts, and every other pair takes the extra axis.
pub fn imrope_axis(pair: usize, sections: [u32; 4]) -> usize {
    let s = sections.map(|v| v as usize);
    let sector = pair % s.iter().sum::<usize>();
    if sector % 3 == 1 && sector < 3 * s[1] {
        1
    } else if sector % 3 == 2 && sector < 3 * s[2] {
        2
    } else if sector % 3 == 0 && sector < 3 * s[0] {
        0
    } else {
        3
    }
}

/// The rotation table of IMRoPE for text, in the layout of [`rope_table`] with rows of
/// `rope_dims` (the dimensions of a head that turn; the rest of the head is left as it is).
///
/// llama.cpp gives a text token at position `p` the positions `[p, p, p, 0]` (`llama-batch.cpp`),
/// so a pair on one of the first three axes turns by `p` times its frequency and a pair on the
/// extra axis does not turn at all. The frequencies are `theta^(-2i / rope_dims)`.
pub fn imrope_text_table(
    theta: f32,
    rope_dims: usize,
    sections: [u32; 4],
    positions: usize,
) -> Result<Vec<f32>> {
    if rope_dims == 0 || rope_dims % 2 != 0 {
        return Err(EngineError::Config(format!(
            "IMRoPE turns pairs of dimensions, but {rope_dims} dimensions were given"
        )));
    }
    let sect_dims: u64 = sections.iter().map(|&v| u64::from(v)).sum();
    if sect_dims == 0 || sect_dims > rope_dims as u64 {
        return Err(EngineError::Config(format!(
            "IMRoPE sections {sections:?} must add up to between 1 and {rope_dims}"
        )));
    }
    let mut table = rope_table(theta, rope_dims, positions);
    for row in table.chunks_exact_mut(rope_dims) {
        for pair in 0..rope_dims / 2 {
            if imrope_axis(pair, sections) == 3 {
                row[2 * pair] = 1.0;
                row[2 * pair + 1] = 0.0;
            }
        }
    }
    Ok(table)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ggml's loop, in `f64`: each axis's angle starts at its position and is multiplied by
    /// `theta^(-2 / rope_dims)` at every pair.
    fn ggml_imrope(theta: f64, rope_dims: usize, sections: [u32; 4], p: f64) -> Vec<(f64, f64)> {
        let scale = theta.powf(-2.0 / rope_dims as f64);
        let s = sections.map(|v| v as usize);
        let sect_dims: usize = s.iter().sum();
        let mut th = [p, p, p, 0.0];
        let mut out = Vec::new();
        for i0 in (0..rope_dims).step_by(2) {
            let sector = (i0 / 2) % sect_dims;
            let angle = if sector % 3 == 1 && sector < 3 * s[1] {
                th[1]
            } else if sector % 3 == 2 && sector < 3 * s[2] {
                th[2]
            } else if sector % 3 == 0 && sector < 3 * s[0] {
                th[0]
            } else {
                th[3]
            };
            out.push((angle.cos(), angle.sin()));
            for t in &mut th {
                *t *= scale;
            }
        }
        out
    }

    #[test]
    fn imrope_table_matches_ggml_for_text() {
        for sections in [[11, 11, 10, 0], [1, 1, 1, 1], [3, 2, 2, 1], [2, 0, 1, 0]] {
            let dims = 64;
            let t = imrope_text_table(1_000_000.0, dims, sections, 40).unwrap();
            for p in 0..40 {
                for (i, (c, s)) in ggml_imrope(1e6, dims, sections, p as f64)
                    .iter()
                    .enumerate()
                {
                    let row = &t[p * dims..];
                    assert!(
                        (f64::from(row[2 * i]) - c).abs() < 2e-6,
                        "{sections:?} {p} {i}"
                    );
                    assert!(
                        (f64::from(row[2 * i + 1]) - s).abs() < 2e-6,
                        "{sections:?} {p} {i}"
                    );
                }
            }
        }
    }

    #[test]
    fn qwen4_sections_are_plain_rotation_for_text() {
        // Qwen4-35B-A3B: 64 turning dimensions, sections [11, 11, 10, 0], so every pair is on
        // one of the first three axes.
        let t = imrope_text_table(10_000_000.0, 64, [11, 11, 10, 0], 300).unwrap();
        assert_eq!(t, rope_table(10_000_000.0, 64, 300));
    }

    #[test]
    fn pairs_on_the_extra_axis_do_not_turn() {
        // [1, 1, 1, 1]: sectors 0, 1, 2 take time, height and width; sector 3 the extra axis.
        let t = imrope_text_table(10_000.0, 16, [1, 1, 1, 1], 9).unwrap();
        let plain = rope_table(10_000.0, 16, 9);
        for p in 0..9 {
            for pair in 0..8 {
                let at = p * 16 + 2 * pair;
                if pair % 4 == 3 {
                    assert_eq!((t[at], t[at + 1]), (1.0, 0.0));
                } else {
                    assert_eq!((t[at], t[at + 1]), (plain[at], plain[at + 1]));
                }
            }
        }
    }

    #[test]
    fn bad_imrope_settings_are_refused() {
        assert!(imrope_text_table(1e4, 0, [1, 0, 0, 0], 1).is_err());
        assert!(imrope_text_table(1e4, 7, [1, 0, 0, 0], 1).is_err());
        assert!(imrope_text_table(1e4, 8, [0, 0, 0, 0], 1).is_err());
        assert!(imrope_text_table(1e4, 8, [5, 2, 2, 0], 1).is_err());
    }

    #[test]
    fn table_holds_the_angles_of_the_definition() {
        let t = rope_table(10_000.0, 8, 5);
        assert_eq!(t.len(), 40);
        // Position 0 does not rotate.
        assert_eq!(&t[0..8], &[1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0]);
        // The first frequency is 1: position p rotates by p radians.
        assert!((t[3 * 8] - 3f32.cos()).abs() < 1e-7);
        assert!((t[3 * 8 + 1] - 3f32.sin()).abs() < 1e-7);
        // Frequency i = theta^(-2i/d): for i = 2, d = 8 that is 10000^-0.5 = 0.01.
        assert!((t[4 * 8 + 4] - 0.04f32.cos()).abs() < 1e-7);
        assert!((t[4 * 8 + 5] - 0.04f32.sin()).abs() < 1e-7);
    }
}
