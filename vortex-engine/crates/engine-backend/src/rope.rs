//! The rotary-embedding table every backend uses.
//!
//! Angles are computed once, in `f64`, and stored as `f32` cosine and sine per position and
//! frequency. The CPU backend reads the table directly and the GPU backends upload it, so all
//! of them rotate by bit-identical factors: differences between backends then come only from
//! the order of their additions, not from each one's own `sin` and `cos`.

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

#[cfg(test)]
mod tests {
    use super::*;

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
