//! A token's context in segments: the bookkeeping the GPU backends' attention kernels share.
//!
//! Both backends cut a token's context into segments of [`SEGMENT`] positions, compute each
//! segment's part of the attention on its own, into a buffer of partial results, and combine
//! the parts afterwards (`paged_attention_v2` and `paged_attention_combine` in their shaders).

/// Positions in one segment of a token's context (`SEGMENT` in the shaders).
pub(crate) const SEGMENT: u32 = 64;

/// Segments the partial buffer has room for, for every token of the largest batch. (It always
/// has room for the segments of one token at the longest context.)
pub(crate) const PARTIAL_SLOTS_PER_TOKEN: usize = 8;

/// The tokens of one call of the attention kernels: as many of `positions`, from the first,
/// as a partial buffer of `slots` (token, segment) pairs holds, every token being given the
/// segments of the longest context among them. Returns how many tokens, and those segments.
pub(crate) fn attention_call(positions: &[u32], slots: usize) -> (usize, u32) {
    let (mut tokens, mut segs) = (0usize, 0u32);
    for &position in positions {
        let most = segs.max(position / SEGMENT + 1);
        if (tokens + 1).saturating_mul(most as usize) > slots {
            break;
        }
        tokens += 1;
        segs = most;
    }
    (tokens, segs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_call_takes_the_tokens_whose_segments_fit() {
        // One decode token over 4,040 positions: 64 segments.
        assert_eq!(attention_call(&[4039], 4608), (1, 64));
        // A context of one segment or less, and the first position past it.
        assert_eq!(attention_call(&[0], 64), (1, 1));
        assert_eq!(attention_call(&[63], 64), (1, 1));
        assert_eq!(attention_call(&[64], 64), (1, 2));
        // A prefill chunk at positions 3,500 to 4,011 and 4,608 slots. Positions up to 3,583
        // have 56 segments, and 82 tokens of 56 fit (83 do not). The next call starts at
        // 3,582: up to 3,647 is 57 segments, past it 58, of which 79 tokens fit.
        let chunk: Vec<u32> = (3500..4012).collect();
        assert_eq!(attention_call(&chunk, 4608), (82, 56));
        assert_eq!(attention_call(&chunk[82..], 4608), (79, 58));
        // Short rows all fit; a long one after them ends the call where it would not.
        assert_eq!(attention_call(&[0, 1, 2, 3], 8), (4, 1));
        assert_eq!(attention_call(&[0, 1, 2, 200], 8), (3, 1));
        assert_eq!(attention_call(&[200, 0, 1, 2], 8), (2, 4));
        // No room for even one token is the caller's error to report.
        assert_eq!(attention_call(&[640], 8), (0, 0));
        assert_eq!(attention_call(&[], 8), (0, 0));
    }

    #[test]
    fn calls_cover_every_token_within_the_buffer() {
        for slots in [64usize, 100, 1152, 4608] {
            for (start, len) in [(0u32, 1usize), (0, 576), (3000, 512), (4000, 96)] {
                // A prefill row, then decode rows of other sequences, short and long.
                let mut positions: Vec<u32> = (start..start + len as u32).collect();
                positions.extend([5, 4095, 0, 2047]);
                let mut first = 0;
                while first < positions.len() {
                    let (count, segs) = attention_call(&positions[first..], slots);
                    let what = format!("{slots} slots, from {first}: {count} of {segs}");
                    assert!(count >= 1, "{what}");
                    assert!(count * segs as usize <= slots, "{what}");
                    let longest = positions[first..first + count].iter().max().unwrap();
                    assert_eq!(segs, longest / SEGMENT + 1, "{what}");
                    first += count;
                }
                assert_eq!(first, positions.len());
            }
        }
    }
}
