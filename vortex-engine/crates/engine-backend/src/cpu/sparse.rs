//! Qwen4's sparse attention (QSA), as llama.cpp b13132 computes it (`src/models/qwen4exp.cpp`
//! `build_qsa_sel`, `src/llama-memory-hybrid-idx.cpp` `set_input_kpool`).
//!
//! Each indexed attention layer has an indexer ([`IndexerBlock`]). For the token at position `p`
//! of its sequence:
//!
//! 1. **Raw key.** `k = index_k · x`, with no norm and no rotation, stored in the KV block
//!    (`KvLayout::index_raw_offset`) in the cache's element type.
//! 2. **Pooled keys.** Positions are grouped by `pool` (0..pool, pool..2*pool, ...). When the
//!    token completes a group, the group's pooled key is the mean of its raw keys as stored,
//!    summed in order and multiplied by `1 / pool`, then RMS-normed with `k_norm` and rotated to
//!    the group's first position. It is stored once (`KvLayout::index_pool_offset`).
//! 3. **Query.** `index_q · x`: `heads` heads, each RMS-normed with `q_norm` and rotated to `p`.
//! 4. **Scores.** A group is visible when all its positions are at or before `p`: the first
//!    `(p + 1) / pool` groups. Its score is `sum over heads of max(q_h . key, 0) / sqrt(dim)`.
//! 5. **Selection.** The token attends to the positions of its `min(visible, top_k / pool)`
//!    best groups, then to its incomplete group: the last `(p + 1) % pool` positions, itself
//!    included. A token that completes a group has no such tail, so its own position is chosen
//!    only if its group is. Equal scores go to the earlier group; llama.cpp's choice between
//!    them is not defined (`std::partial_sort`), so [`choose`] reports a tie that decides the
//!    selection. All heads of the token share the selection.
//!
//! Positions are listed in increasing order. When every group is visible and chosen the list
//! is `0..=p`, so attention sums exactly as the dense path does.
//!
//! [`IndexerBlock`]: crate::IndexerBlock

use super::ops::{self, Ops};
use super::{Parted, Pass, decode_kv, encode_kv, fault, matmul, rotate_partial};
use crate::{AttentionBlock, IndexerBlock};
use engine_core::Result;
use std::sync::atomic::Ordering;

impl Pass<'_> {
    /// Steps 1 to 5 above for the batch: writes its raw keys and the pooled keys of the groups
    /// it completes, then each token's chosen positions into `s.index` (`cells` and `lens`).
    /// Groups completed earlier in the batch are visible to its later tokens, as in llama.cpp.
    pub(super) fn index_select(&mut self, a: &AttentionBlock, x: &IndexerBlock) -> Result<()> {
        let (weights, ops, layout, pool, batch, rope) = (
            self.weights,
            self.ops,
            self.layout,
            self.pool,
            self.batch,
            self.rope,
        );
        let workers = &mut *self.workers;
        let s = &mut *self.s;
        let cfg = weights.config();
        let (hidden, t, b) = (
            cfg.hidden_size as usize,
            batch.num_tokens(),
            layout.block_tokens as usize,
        );
        let (dim, heads, group) = (x.head_dim, x.heads, x.pool);
        let (il, rope_dims, eps) = (x.index_layer as usize, a.rope_dims, cfg.rms_norm_eps);
        let row_len = s.row_len;
        let ix = s
            .index
            .as_mut()
            .ok_or_else(|| fault("an indexer without its buffers".to_owned()))?;
        let n = &s.n[..t * hidden];
        matmul(
            workers,
            ops,
            weights,
            &x.k,
            n,
            &mut ix.k[..t * dim],
            &mut s.row,
            row_len,
        )?;
        matmul(
            workers,
            ops,
            weights,
            &x.q,
            n,
            &mut ix.q[..t * heads * dim],
            &mut s.row,
            row_len,
        )?;
        let cs = |pos: usize| &rope[pos * rope_dims..(pos + 1) * rope_dims];
        let table = |i: usize| {
            let (from, to) = s.tables[i];
            &batch.block_tables[from as usize..to as usize]
        };

        // 1. Raw keys, as they are; 3. queries, normed and turned.
        for i in 0..t {
            let pos = batch.positions[i] as usize;
            encode_kv(layout.dtype, &ix.k[i * dim..(i + 1) * dim], &mut ix.bytes);
            let target = batch.slot_mapping[i] as usize;
            pool.write(
                (target / b) as u32,
                layout.index_raw_offset(il, target % b),
                &ix.bytes,
            );
            for head in ix.q[i * heads * dim..(i + 1) * heads * dim].chunks_exact_mut(dim) {
                ix.sum.copy_from_slice(head);
                ops::rms_norm(ops, &ix.sum, &x.q_norm, eps, head);
                rotate_partial(head, cs(pos));
            }
        }

        // 2. The pooled key of every group a token of the batch completes.
        for (i, &pos) in batch.positions[..t].iter().enumerate() {
            let pos = pos as usize;
            if (pos + 1) % group != 0 {
                continue;
            }
            let first = pos + 1 - group;
            let slot = table(i)[pos / b];
            for m in 0..group {
                pool.read(
                    slot,
                    layout.index_raw_offset(il, first % b + m),
                    &mut ix.bytes,
                );
                decode_kv(
                    layout.dtype,
                    &ix.bytes,
                    &mut ix.raws[m * dim..(m + 1) * dim],
                );
            }
            pool_key(
                ops,
                &ix.raws,
                &x.k_norm,
                eps,
                cs(first),
                &mut ix.sum,
                &mut ix.key,
            );
            encode_kv(layout.dtype, &ix.key, &mut ix.bytes);
            pool.write(
                slot,
                layout.index_pool_offset(il, (pos % b) / group),
                &ix.bytes,
            );
        }

        // 4 and 5. Each token's scores and choice: one part per token.
        let best = x.top_k / group;
        let scale = 1.0 / (dim as f32).sqrt();
        let (cap, max_groups, key_bytes) = (ix.cap, ix.max_groups, layout.index_key_bytes());
        let q = &ix.q[..t * heads * dim];
        let cells = Parted::new(&mut ix.cells[..t * cap]);
        let lens = Parted::new(&mut ix.lens[..t]);
        let keys = Parted::new(&mut ix.thread_key[..]);
        let bytes = Parted::new(&mut ix.thread_bytes[..]);
        let scores = Parted::new(&mut ix.scores[..]);
        let orders = Parted::new(&mut ix.order[..]);
        let (selections, ties) = (&ix.selections, &ix.ties);
        workers.run(t, &|thread, i| {
            let pos = batch.positions[i] as usize;
            // SAFETY: token `i`'s cells and length are written by this part alone, and the
            // buffers of thread number `thread` are used by this part alone while it runs.
            let (out, len) = unsafe { (cells.slice(i * cap, cap), lens.slice(i, 1)) };
            let visible = visible_groups(pos, group);
            if visible <= best {
                len[0] = all_cells(pos, out);
                return;
            }
            // SAFETY: as above, thread number `thread`'s buffers are this part's alone.
            let (key, key_as_stored, scores, order) = unsafe {
                (
                    keys.slice(thread * dim, dim),
                    bytes.slice(thread * key_bytes, key_bytes),
                    scores.slice(thread * max_groups, visible),
                    orders.slice(thread * max_groups, visible),
                )
            };
            let block_table = table(i);
            let query = &q[i * heads * dim..(i + 1) * heads * dim];
            for (g, sc) in scores.iter_mut().enumerate() {
                let first = g * group;
                pool.read(
                    block_table[first / b],
                    layout.index_pool_offset(il, (first % b) / group),
                    key_as_stored,
                );
                decode_kv(layout.dtype, key_as_stored, key);
                *sc = score(ops, query, key, scale);
            }
            let (n, tie) = choose(scores, best, pos, group, order, out);
            len[0] = n;
            selections.fetch_add(1, Ordering::Relaxed);
            if tie {
                ties.fetch_add(1, Ordering::Relaxed);
            }
        });
        Ok(())
    }
}

/// The score of one pooled key for a token's query heads (`heads` heads of `key.len()`).
pub(crate) fn score(ops: &Ops, query: &[f32], key: &[f32], scale: f32) -> f32 {
    let mut total = 0.0f32;
    for head in query.chunks_exact(key.len()) {
        total += (ops.dot)(head, key).max(0.0) * scale;
    }
    total
}

/// Groups of `pool` positions that the token at `position` can see: the complete ones.
pub(crate) const fn visible_groups(position: usize, pool: usize) -> usize {
    (position + 1) / pool
}

/// Writes every position from 0 to `position` into `cells`; returns how many.
pub(crate) fn all_cells(position: usize, cells: &mut [u32]) -> usize {
    for (c, out) in cells[..=position].iter_mut().enumerate() {
        *out = c as u32;
    }
    position + 1
}

/// The positions the token at `position` attends to, in increasing order, written into
/// `cells`, given `scores` of its visible groups (more than `best`): the positions of the
/// `best` highest-scoring groups (ties to the earlier group), then the token's incomplete
/// group. `order` is scratch of at least `scores.len()`. Returns how many positions, and whether
/// the lowest chosen score equals the highest one left out (a tie that decided the selection).
pub(crate) fn choose(
    scores: &[f32],
    best: usize,
    position: usize,
    pool: usize,
    order: &mut [u32],
    cells: &mut [u32],
) -> (usize, bool) {
    let visible = scores.len();
    debug_assert!(best >= 1 && best < visible);
    let order = &mut order[..visible];
    for (g, o) in order.iter_mut().enumerate() {
        *o = g as u32;
    }
    order.select_nth_unstable_by(best - 1, |&a, &b| {
        scores[b as usize]
            .total_cmp(&scores[a as usize])
            .then(a.cmp(&b))
    });
    let lowest_in = order[..best]
        .iter()
        .map(|&g| scores[g as usize])
        .fold(f32::INFINITY, f32::min);
    let highest_out = order[best..]
        .iter()
        .map(|&g| scores[g as usize])
        .fold(f32::NEG_INFINITY, f32::max);
    let tie = lowest_in == highest_out;
    order[..best].sort_unstable();
    let mut n = 0;
    for &g in &order[..best] {
        for c in 0..pool {
            cells[n] = (g as usize * pool + c) as u32;
            n += 1;
        }
    }
    let tail = (position + 1) % pool;
    for c in position + 1 - tail..=position {
        cells[n] = c as u32;
        n += 1;
    }
    (n, tie)
}

/// The pooled key of a group from its raw keys (`raws`: `pool` keys one after another, as
/// stored and decoded): their sum in order times `1 / pool`, RMS-normed with `norm`, then
/// rotated by `cs` (the row of the group's first position). `sum` receives the key.
pub(crate) fn pool_key(
    ops: &Ops,
    raws: &[f32],
    norm: &[f32],
    eps: f32,
    cs: &[f32],
    sum: &mut [f32],
    key: &mut [f32],
) {
    let dim = key.len();
    sum.copy_from_slice(&raws[..dim]);
    for raw in raws[dim..].chunks_exact(dim) {
        for (s, r) in sum.iter_mut().zip(raw) {
            *s += r;
        }
    }
    let inv = 1.0 / (raws.len() / dim) as f32;
    sum.iter_mut().for_each(|s| *s *= inv);
    ops::rms_norm(ops, sum, norm, eps, key);
    super::rotate_partial(key, cs);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alloc_count::allocations;
    use crate::cpu::SimdLevel;

    fn ops() -> Ops {
        Ops::for_level(SimdLevel::Scalar).unwrap()
    }

    #[test]
    fn a_score_sums_the_positive_head_scores_only() {
        let ops = ops();
        let key = [1.0, 2.0];
        // Heads: 1*1 + 1*2 = 3; -1*1 + 0*2 = -1 (dropped); 0.5*1 + 0.5*2 = 1.5.
        let query = [1.0, 1.0, -1.0, 0.0, 0.5, 0.5];
        assert_eq!(score(&ops, &query, &key, 0.5), (3.0 + 1.5) * 0.5);
        assert_eq!(score(&ops, &[-1.0, -1.0], &key, 0.5), 0.0);
    }

    #[test]
    fn the_visible_groups_and_the_tail_follow_the_position() {
        // Pools of 4: position 2 sees none and has a tail of 3; position 3 completes group 0.
        assert_eq!(visible_groups(2, 4), 0);
        assert_eq!(visible_groups(3, 4), 1);
        assert_eq!(visible_groups(10, 4), 2);
        let mut cells = [0u32; 8];
        assert_eq!(all_cells(5, &mut cells), 6);
        assert_eq!(cells[..6], [0, 1, 2, 3, 4, 5]);
    }

    #[test]
    fn the_best_groups_then_the_tail_in_position_order() {
        let mut order = [0u32; 8];
        let mut cells = [0u32; 16];
        // Position 13: groups 0, 1, 2 visible (positions 0..12), tail 12, 13.
        let scores = [0.5, 2.0, 1.0];
        let (n, tie) = choose(&scores, 2, 13, 4, &mut order, &mut cells);
        assert!(!tie);
        assert_eq!(cells[..n], [4, 5, 6, 7, 8, 9, 10, 11, 12, 13]);
        // Position 11 completes group 2: no tail, and its own group can lose.
        let scores = [3.0, 2.0, 1.0];
        let (n, tie) = choose(&scores, 2, 11, 4, &mut order, &mut cells);
        assert!(!tie);
        assert_eq!(cells[..n], [0, 1, 2, 3, 4, 5, 6, 7]);
    }

    #[test]
    fn equal_scores_go_to_the_earlier_group_and_are_reported() {
        let mut order = [0u32; 8];
        let mut cells = [0u32; 16];
        let scores = [0.0, 1.0, 0.0, 0.0];
        let (n, tie) = choose(&scores, 2, 15, 4, &mut order, &mut cells);
        assert!(tie);
        assert_eq!(cells[..n], [0, 1, 2, 3, 4, 5, 6, 7]);
        // A tie inside the chosen groups does not decide anything.
        let scores = [1.0, 1.0, 0.0, 0.5];
        let (_, tie) = choose(&scores, 2, 15, 4, &mut order, &mut cells);
        assert!(!tie);
    }

    #[test]
    fn a_pooled_key_is_the_mean_normed_then_turned() {
        let ops = ops();
        let raws = [1.0, 2.0, 3.0, 4.0, 3.0, 2.0, 1.0, 0.0];
        let (mut sum, mut key) = ([0.0f32; 4], [0.0f32; 4]);
        let norm = [1.0, 2.0, 1.0, 1.0];
        // No rotation: cos 1, sin 0 for the first two dimensions.
        let cs = [1.0, 0.0];
        pool_key(&ops, &raws, &norm, 0.0, &cs, &mut sum, &mut key);
        let mean = [2.0f32, 2.0, 2.0, 2.0];
        assert_eq!(sum, mean);
        let rms = (mean.iter().map(|m| m * m).sum::<f32>() / 4.0).sqrt();
        let want: Vec<f32> = mean.iter().zip(norm).map(|(m, w)| m / rms * w).collect();
        for (k, w) in key.iter().zip(want) {
            assert!((k - w).abs() < 1e-6, "{key:?}");
        }
        // A quarter turn of the first pair: (a, b) -> (-b, a).
        let cs = [0.0, 1.0];
        let mut turned = [0.0f32; 4];
        pool_key(&ops, &raws, &norm, 0.0, &cs, &mut sum, &mut turned);
        assert!((turned[0] + key[1]).abs() < 1e-6 && (turned[1] - key[0]).abs() < 1e-6);
        assert_eq!(turned[2..], key[2..]);
    }

    #[test]
    fn nothing_is_allocated() {
        let ops = ops();
        let scores = [0.5, 2.0, 1.0, 0.25, 3.0];
        let (mut order, mut cells) = ([0u32; 8], [0u32; 32]);
        let raws = [1.0f32; 8];
        let (mut sum, mut key) = ([0.0f32; 4], [0.0f32; 4]);
        let n = allocations(|| {
            choose(&scores, 2, 21, 4, &mut order, &mut cells);
            all_cells(20, &mut cells);
            score(&ops, &[1.0; 8], &[1.0; 4], 0.5);
            pool_key(
                &ops,
                &raws,
                &[1.0; 4],
                1e-6,
                &[1.0, 0.0],
                &mut sum,
                &mut key,
            );
        });
        assert_eq!(n, 0);
    }
}
