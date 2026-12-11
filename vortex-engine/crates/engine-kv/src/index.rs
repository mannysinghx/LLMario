//! The prefix index: block hash → slab id.
//!
//! A fixed-size open-addressing table with linear probing. It is sized once, for the largest
//! number of blocks the cache can hold, and never grows or rehashes, so a lookup, an insert or a
//! removal in the decode loop cannot allocate (`std::collections::HashMap` can: after enough
//! removals an insert reallocates even below its reserved capacity).
//!
//! A bucket holds only a slab id; the key is the `hash` field of that block's `BlockMeta`.
//! Removal shifts later entries back instead of leaving tombstones, so probe sequences do not
//! lengthen as blocks come and go. XXH3 output is uniformly distributed, so the low bits of the
//! hash are used as the bucket number directly.

use crate::meta::BlockMeta;

const EMPTY: u32 = u32::MAX;

pub(crate) struct PrefixIndex {
    buckets: Box<[u32]>,
    mask: usize,
    len: u32,
}

impl PrefixIndex {
    /// A table for up to `max_entries` blocks, at most half full.
    pub fn new(max_entries: usize) -> Self {
        let buckets = (max_entries.max(4) * 2).next_power_of_two();
        PrefixIndex {
            buckets: vec![EMPTY; buckets].into_boxed_slice(),
            mask: buckets - 1,
            len: 0,
        }
    }

    pub fn len(&self) -> u32 {
        self.len
    }

    fn home(&self, hash: u128) -> usize {
        hash as usize & self.mask
    }

    pub fn get(&self, hash: u128, metas: &[BlockMeta]) -> Option<u32> {
        let mut at = self.home(hash);
        loop {
            let id = self.buckets[at];
            if id == EMPTY {
                return None;
            }
            if metas[id as usize].hash == hash {
                return Some(id);
            }
            at = (at + 1) & self.mask;
        }
    }

    /// Adds `id` under `metas[id].hash`. The hash must not be in the table.
    pub fn insert(&mut self, id: u32, metas: &[BlockMeta]) {
        let hash = metas[id as usize].hash;
        debug_assert!(self.get(hash, metas).is_none(), "hash already indexed");
        debug_assert!(
            (self.len as usize) < self.buckets.len() / 2,
            "index overfull"
        );
        let mut at = self.home(hash);
        while self.buckets[at] != EMPTY {
            at = (at + 1) & self.mask;
        }
        self.buckets[at] = id;
        self.len += 1;
    }

    /// Removes `id`. Must be called while `metas[id].hash` still holds the indexed hash.
    /// Returns whether it was present.
    pub fn remove(&mut self, id: u32, metas: &[BlockMeta]) -> bool {
        let mut hole = self.home(metas[id as usize].hash);
        loop {
            match self.buckets[hole] {
                EMPTY => return false,
                found if found == id => break,
                _ => hole = (hole + 1) & self.mask,
            }
        }
        // Close the hole: an entry further along the run may move back into it unless its home
        // bucket lies cyclically after the hole (then the hole is before its probe sequence).
        let mut at = hole;
        loop {
            at = (at + 1) & self.mask;
            let moving = self.buckets[at];
            if moving == EMPTY {
                break;
            }
            let home = self.home(metas[moving as usize].hash);
            let home_is_after_hole = if hole <= at {
                hole < home && home <= at
            } else {
                hole < home || home <= at
            };
            if !home_is_after_hole {
                self.buckets[hole] = moving;
                hole = at;
            }
        }
        self.buckets[hole] = EMPTY;
        self.len -= 1;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn metas(count: usize) -> Vec<BlockMeta> {
        (0..count).map(|_| BlockMeta::default()).collect()
    }

    #[test]
    fn insert_get_remove() {
        let mut metas = metas(8);
        let mut index = PrefixIndex::new(8);
        for (id, meta) in metas.iter_mut().enumerate() {
            meta.hash = 0x1000 + id as u128 * 0x77;
        }
        for id in 0..8 {
            index.insert(id, &metas);
        }
        assert_eq!(index.len(), 8);
        for id in 0..8u32 {
            assert_eq!(index.get(metas[id as usize].hash, &metas), Some(id));
        }
        assert_eq!(index.get(0xdead, &metas), None);
        assert!(index.remove(3, &metas));
        assert!(!index.remove(3, &metas), "already gone");
        assert_eq!(index.get(metas[3].hash, &metas), None);
        assert_eq!(index.len(), 7);
    }

    /// Every hash lands in the same bucket, or in a run that wraps past the end of the table:
    /// the two cases where backward-shift deletion is easy to get wrong.
    #[test]
    fn colliding_and_wrapping_runs_survive_removal() {
        for home in [0usize, 5, 15] {
            let mut metas = metas(8);
            let mut index = PrefixIndex::new(8); // 16 buckets
            for (id, meta) in metas.iter_mut().enumerate() {
                // Ids 0..5 share one home bucket; 5..8 start one, two and three buckets later.
                let bucket = if id < 5 { home } else { home + id - 4 };
                meta.hash = ((id as u128 + 1) << 64) | (bucket & 15) as u128;
            }
            for order in [[0, 1, 2, 3, 4, 5, 6, 7], [7, 3, 0, 5, 1, 6, 2, 4]] {
                for id in order {
                    index.insert(id, &metas);
                }
                // Remove in a different order, checking every survivor after each removal.
                let removal = [2u32, 0, 6, 4, 1, 7, 3, 5];
                for (n, &gone) in removal.iter().enumerate() {
                    assert!(index.remove(gone, &metas));
                    for &kept in &removal[n + 1..] {
                        assert_eq!(
                            index.get(metas[kept as usize].hash, &metas),
                            Some(kept),
                            "home {home}: lost {kept} after removing {gone}"
                        );
                    }
                    assert_eq!(index.get(metas[gone as usize].hash, &metas), None);
                }
                assert_eq!(index.len(), 0);
                assert!(index.buckets.iter().all(|&b| b == EMPTY));
            }
        }
    }

    #[test]
    fn agrees_with_a_hash_map_under_random_churn() {
        const N: usize = 300;
        let mut metas = metas(N);
        let mut index = PrefixIndex::new(N);
        let mut model: HashMap<u128, u32> = HashMap::new();
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for step in 0..40_000 {
            let id = (next() % N as u64) as u32;
            let hash = metas[id as usize].hash;
            if hash == 0 {
                // Few distinct low bits, so that runs are long and collide often.
                let fresh = (u128::from(next()) << 64) | u128::from(next() % 97 + 1);
                if model.contains_key(&fresh) {
                    continue;
                }
                metas[id as usize].hash = fresh;
                index.insert(id, &metas);
                model.insert(fresh, id);
            } else {
                assert!(index.remove(id, &metas));
                model.remove(&hash);
                metas[id as usize].hash = 0;
            }
            assert_eq!(index.len() as usize, model.len());
            if step % 500 == 0 {
                for (&hash, &id) in &model {
                    assert_eq!(index.get(hash, &metas), Some(id));
                }
            }
        }
        for (&hash, &id) in &model {
            assert_eq!(index.get(hash, &metas), Some(id));
        }
    }
}
