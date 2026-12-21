//! Eviction order for one tier: an indexed binary heap of that tier's `Cached` blocks.
//!
//! The specification's order is "highest `tree_depth` first, ties by lowest `last_access_tick`"
//! (leaf-first LRU): a block is never evicted before a deeper one, so a cached chain is always
//! cut from its end and what remains is still a usable prefix.
//!
//! The heap keeps its own copy of each block's depth and tick, and a position table so that a
//! block can be taken out from the middle when a sequence pins it. All storage is sized once;
//! push, pop and remove are O(log n) and never allocate.

const ABSENT: u32 = u32::MAX;

#[derive(Debug, Clone, Copy)]
struct Entry {
    depth: u16,
    tick: u64,
    id: u32,
}

impl Entry {
    /// Whether `self` is evicted before `other`.
    fn before(&self, other: &Entry) -> bool {
        use std::cmp::Reverse;
        (self.depth, Reverse(self.tick), Reverse(self.id))
            > (other.depth, Reverse(other.tick), Reverse(other.id))
    }
}

pub(crate) struct EvictHeap {
    entries: Vec<Entry>,
    /// Position of each block id in `entries`, or `ABSENT`.
    position: Box<[u32]>,
}

impl EvictHeap {
    /// A heap for block ids below `num_ids`, holding at most `max_len` of them at once.
    pub fn new(num_ids: usize, max_len: usize) -> Self {
        EvictHeap {
            entries: Vec::with_capacity(max_len),
            position: vec![ABSENT; num_ids].into_boxed_slice(),
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn contains(&self, id: u32) -> bool {
        self.position[id as usize] != ABSENT
    }

    /// The block that would be evicted next.
    pub fn peek(&self) -> Option<u32> {
        self.entries.first().map(|e| e.id)
    }

    pub fn push(&mut self, id: u32, depth: u16, tick: u64) {
        debug_assert!(!self.contains(id), "block {id} is already in the heap");
        debug_assert!(
            self.entries.len() < self.entries.capacity(),
            "eviction heap overfull"
        );
        let at = self.entries.len();
        self.entries.push(Entry { depth, tick, id });
        self.position[id as usize] = at as u32;
        self.sift_up(at);
    }

    pub fn pop(&mut self) -> Option<u32> {
        let id = self.peek()?;
        self.remove(id);
        Some(id)
    }

    /// Takes `id` out wherever it is. Returns whether it was present.
    pub fn remove(&mut self, id: u32) -> bool {
        let at = self.position[id as usize];
        if at == ABSENT {
            return false;
        }
        let at = at as usize;
        self.position[id as usize] = ABSENT;
        let last = self.entries.pop().expect("a present id implies an entry");
        if at < self.entries.len() {
            self.entries[at] = last;
            self.position[last.id as usize] = at as u32;
            self.sift_down(at);
            self.sift_up(at);
        }
        true
    }

    /// Among the blocks `wanted` accepts, the one that would be evicted first. Linear in the
    /// heap's size.
    pub fn first_where(&self, mut wanted: impl FnMut(u32) -> bool) -> Option<u32> {
        let mut best: Option<&Entry> = None;
        for entry in &self.entries {
            if best.is_none_or(|b| entry.before(b)) && wanted(entry.id) {
                best = Some(entry);
            }
        }
        best.map(|e| e.id)
    }

    /// Every block id in the heap, in no particular order.
    #[cfg(test)]
    pub fn ids(&self) -> impl Iterator<Item = u32> + '_ {
        self.entries.iter().map(|e| e.id)
    }

    fn swap(&mut self, a: usize, b: usize) {
        self.entries.swap(a, b);
        self.position[self.entries[a].id as usize] = a as u32;
        self.position[self.entries[b].id as usize] = b as u32;
    }

    fn sift_up(&mut self, mut at: usize) {
        while at > 0 {
            let parent = (at - 1) / 2;
            if !self.entries[at].before(&self.entries[parent]) {
                break;
            }
            self.swap(at, parent);
            at = parent;
        }
    }

    fn sift_down(&mut self, mut at: usize) {
        loop {
            let left = 2 * at + 1;
            if left >= self.entries.len() {
                break;
            }
            let right = left + 1;
            let mut first = left;
            if right < self.entries.len() && self.entries[right].before(&self.entries[left]) {
                first = right;
            }
            if !self.entries[first].before(&self.entries[at]) {
                break;
            }
            self.swap(at, first);
            at = first;
        }
    }

    /// Checks the heap property and the position table. Used by the cache's audit.
    pub fn check(&self) -> Result<(), String> {
        for (at, entry) in self.entries.iter().enumerate() {
            if self.position[entry.id as usize] != at as u32 {
                return Err(format!("heap position of block {} is stale", entry.id));
            }
            if at > 0 && entry.before(&self.entries[(at - 1) / 2]) {
                return Err(format!("heap order broken at block {}", entry.id));
            }
        }
        let present = self.position.iter().filter(|&&p| p != ABSENT).count();
        if present != self.entries.len() {
            return Err(format!(
                "{present} ids are marked present, the heap holds {}",
                self.entries.len()
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deepest_first_then_least_recently_used() {
        let mut heap = EvictHeap::new(16, 16);
        // (id, depth, tick)
        for (id, depth, tick) in [
            (0, 3, 50),
            (1, 9, 70),
            (2, 9, 20),
            (3, 1, 1),
            (4, 9, 20),
            (5, 4, 99),
        ] {
            heap.push(id, depth, tick);
        }
        heap.check().unwrap();
        assert_eq!(heap.len(), 6);
        // Depth 9 first: among those, tick 20 before tick 70; among equals, the lower id.
        let order: Vec<u32> = std::iter::from_fn(|| heap.pop()).collect();
        assert_eq!(order, [2, 4, 1, 5, 0, 3]);
        assert_eq!(heap.peek(), None);
    }

    #[test]
    fn remove_from_the_middle_and_first_where() {
        let mut heap = EvictHeap::new(8, 8);
        for id in 0..8u32 {
            heap.push(id, id as u16, 0);
        }
        assert!(heap.remove(7));
        assert!(heap.remove(3));
        assert!(!heap.remove(3));
        assert!(!heap.contains(3) && heap.contains(4));
        heap.check().unwrap();
        assert_eq!(heap.peek(), Some(6));
        assert_eq!(heap.first_where(|id| id % 2 == 1), Some(5));
        assert_eq!(heap.first_where(|id| id > 100), None);
        let mut ids: Vec<u32> = heap.ids().collect();
        ids.sort();
        assert_eq!(ids, [0, 1, 2, 4, 5, 6]);
    }

    #[test]
    fn agrees_with_a_sorted_list_under_random_churn() {
        const N: usize = 200;
        let mut heap = EvictHeap::new(N, N);
        let mut model: Vec<Entry> = Vec::new();
        let mut state = 0xDEAD_BEEF_CAFE_F00Du64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let first = |model: &[Entry]| {
            model
                .iter()
                .copied()
                .reduce(|a, b| if a.before(&b) { a } else { b })
                .map(|e| e.id)
        };
        for step in 0..30_000 {
            let id = (next() % N as u64) as u32;
            match next() % 4 {
                0 => {
                    assert_eq!(heap.pop(), first(&model));
                    if let Some(top) = first(&model) {
                        model.retain(|e| e.id != top);
                    }
                }
                1 => {
                    let was = model.iter().any(|e| e.id == id);
                    assert_eq!(heap.remove(id), was);
                    model.retain(|e| e.id != id);
                }
                _ => {
                    if !heap.contains(id) {
                        let entry = Entry {
                            depth: (next() % 6) as u16,
                            tick: next() % 10,
                            id,
                        };
                        heap.push(id, entry.depth, entry.tick);
                        model.push(entry);
                    }
                }
            }
            assert_eq!(heap.len(), model.len());
            assert_eq!(heap.peek(), first(&model));
            if step % 1000 == 0 {
                heap.check().unwrap();
            }
        }
    }
}
