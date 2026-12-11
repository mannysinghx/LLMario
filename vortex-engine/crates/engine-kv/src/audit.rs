//! A full audit of the cache's bookkeeping.
//!
//! [`KvCache::audit`] recomputes from scratch everything the cache tracks incrementally and
//! compares: who owns every slot of every tier, every pin, the contents of the index and of the
//! eviction heaps. It allocates and is linear in the size of the cache, so it is for tests and
//! debugging, not for the decode loop. The stress tests call it after every operation; a leaked
//! block, a slot owned twice or a pinned block left evictable fails it at the step that caused
//! it.

use crate::cache::{KvCache, NO_SLOT, OpKind, T0, T1, T2};
use crate::meta::{BlockState, flags};
use crate::pool::Tier0Store;

/// Records that `owner` holds `slot`; an error if someone already does.
fn claim(
    owners: &mut [Option<String>],
    slot: u32,
    owner: String,
    tier: &str,
) -> Result<(), String> {
    let Some(entry) = owners.get_mut(slot as usize) else {
        return Err(format!(
            "{owner} names {tier} slot {slot}, which does not exist"
        ));
    };
    if let Some(other) = entry {
        return Err(format!(
            "{tier} slot {slot} is owned by both {other} and {owner}"
        ));
    }
    *entry = Some(owner);
    Ok(())
}

impl<T: Tier0Store> KvCache<T> {
    /// Checks every invariant of the cache. `Err` describes the first violation found.
    pub fn audit(&self) -> Result<(), String> {
        let nvme = self.nvme.as_ref();
        let nvme_slots = nvme.map_or(0, |n| n.file.slots());
        let mut owners = [
            vec![None; self.tier0.num_slots() as usize],
            vec![None; self.tier1.slots() as usize],
            vec![None; nvme_slots as usize],
        ];
        let tier_names = ["tier 0", "tier 1", "NVMe"];
        let free_lists = [
            &self.free_t0[..],
            &self.free_t1[..],
            nvme.map_or(&[][..], |n| &n.free_slots[..]),
        ];
        for (tier, free) in free_lists.iter().enumerate() {
            for &slot in free.iter() {
                claim(
                    &mut owners[tier],
                    slot,
                    "the free list".to_owned(),
                    tier_names[tier],
                )?;
            }
        }

        // Transfers in flight, by block.
        let mut writes = vec![None; self.metas.len()];
        let mut reads = vec![false; self.metas.len()];
        let mut staging_owned = vec![false; nvme.map_or(0, |n| n.staging.slots() as usize)];
        let mut evicting = [0u32; 2];
        if let Some(n) = nvme {
            let mut free_ops = vec![false; n.ops.len()];
            for &op in &n.free_ops {
                if std::mem::replace(&mut free_ops[op as usize], true) {
                    return Err(format!("transfer {op} is on the free list twice"));
                }
            }
            for (i, op) in n.ops.iter().enumerate() {
                match op {
                    None if !free_ops[i] => return Err(format!("transfer {i} is lost")),
                    Some(_) if free_ops[i] => {
                        return Err(format!("transfer {i} is both free and in use"));
                    }
                    None => {}
                    Some(op) => match op.kind {
                        OpKind::Write { src_tier, src_slot } => {
                            if writes[op.block as usize]
                                .replace((src_tier, src_slot))
                                .is_some()
                            {
                                return Err(format!("block {} has two writes", op.block));
                            }
                            evicting[src_tier as usize] += 1;
                        }
                        OpKind::Read { staging } => {
                            if std::mem::replace(&mut reads[op.block as usize], true) {
                                return Err(format!("block {} has two reads", op.block));
                            }
                            if staging != NO_SLOT
                                && std::mem::replace(&mut staging_owned[staging as usize], true)
                            {
                                return Err(format!("staging buffer {staging} is used twice"));
                            }
                        }
                    },
                }
            }
            for &staging in &n.free_staging {
                if std::mem::replace(&mut staging_owned[staging as usize], true) {
                    return Err(format!("staging buffer {staging} is free and in use"));
                }
            }
            if staging_owned.iter().any(|&owned| !owned) {
                return Err("a staging buffer is lost".to_owned());
            }
            if n.engine.in_flight() != n.ops.iter().flatten().count() {
                return Err(format!(
                    "the engine has {} transfers in flight, the cache tracks {}",
                    n.engine.in_flight(),
                    n.ops.iter().flatten().count()
                ));
            }
            for &id in &n.pending_restores {
                if std::mem::replace(&mut reads[id as usize], true) {
                    return Err(format!("block {id} is queued for a restore twice"));
                }
            }
        }
        if evicting != self.evicting {
            return Err(format!(
                "writes in flight per tier are {evicting:?}, the cache counts {:?}",
                self.evicting
            ));
        }

        // Pins, counted from the sequences.
        let mut pins = vec![0u32; self.metas.len()];
        let b = u64::from(self.block_tokens);
        let mut live = 0;
        for (s, seq) in self.seqs.iter().enumerate() {
            if !seq.live {
                if !(seq.blocks.is_empty() && seq.table.is_empty() && seq.unsealed.is_empty()) {
                    return Err(format!("free sequence {s} still holds data"));
                }
                continue;
            }
            live += 1;
            let sealed_tokens = u64::from(seq.sealed) * b;
            if !(sealed_tokens <= seq.committed && seq.committed <= seq.appended)
                || seq.committed - sealed_tokens >= b
                || seq.unsealed.len() as u64 != seq.appended - sealed_tokens
                || seq.blocks.len() as u64 != seq.appended.div_ceil(b)
                || seq.table.len() != seq.blocks.len()
                || seq.ready_cursor as usize > seq.blocks.len()
            {
                return Err(format!(
                    "sequence {s} has inconsistent lengths: {} blocks, {} sealed, {} committed, \
                     {} appended, {} unsealed tokens",
                    seq.blocks.len(),
                    seq.sealed,
                    seq.committed,
                    seq.appended,
                    seq.unsealed.len()
                ));
            }
            let mut parent = self.root;
            for (i, &id) in seq.blocks.iter().enumerate() {
                let meta = &self.metas[id as usize];
                pins[id as usize] += 1;
                if meta.state() == BlockState::Free {
                    return Err(format!("sequence {s} holds free block {id}"));
                }
                if meta.tree_depth as usize != i + 1 {
                    return Err(format!(
                        "block {id} is block {i} of sequence {s} but has depth {}",
                        meta.tree_depth
                    ));
                }
                if i < seq.sealed as usize {
                    if !meta.is_sealed() || meta.parent_hash != parent {
                        return Err(format!("sequence {s}: block {id} breaks the hash chain"));
                    }
                    parent = meta.hash;
                } else if meta.is_sealed() {
                    return Err(format!(
                        "sequence {s}: block {id} is sealed past the seal point"
                    ));
                }
                let slot = seq.table[i];
                let in_tier0 = meta.tier_id() == T0;
                if (i < seq.ready_cursor as usize && slot == NO_SLOT)
                    || (slot != NO_SLOT && (!in_tier0 || slot != meta.physical_slot))
                {
                    return Err(format!(
                        "sequence {s}: table entry {i} is {slot}, block {id} is in tier {} slot {}",
                        meta.tier_id(),
                        meta.physical_slot
                    ));
                }
            }
            if seq.sealed as usize == seq.blocks.len() && seq.chain != parent
                || seq.blocks.is_empty() && seq.chain != self.root
            {
                return Err(format!("sequence {s} has the wrong chain hash"));
            }
        }
        if live + self.free_seqs.len() != self.seqs.len() {
            return Err(format!(
                "{live} live sequences and {} free do not add up to {}",
                self.free_seqs.len(),
                self.seqs.len()
            ));
        }

        // Every block record.
        let mut free_metas = vec![false; self.metas.len()];
        for &id in &self.free_metas {
            if std::mem::replace(&mut free_metas[id as usize], true) {
                return Err(format!("block record {id} is on the free list twice"));
            }
        }
        let mut indexed = 0u32;
        let mut mirrored_resident = 0u32;
        for (id, meta) in self.metas.iter().enumerate() {
            let state = meta.state();
            let name = || format!("block {id}");
            if (state == BlockState::Free) != free_metas[id] {
                return Err(format!(
                    "{} is {state:?} but its free-list entry disagrees",
                    name()
                ));
            }
            let in_heap: Vec<usize> = (0..3)
                .filter(|&t| self.heaps[t].contains(id as u32))
                .collect();
            if state == BlockState::Free {
                if !in_heap.is_empty() || pins[id] != 0 || self.reserved_t0[id] != NO_SLOT {
                    return Err(format!("free {} is still referenced", name()));
                }
                continue;
            }
            let (tier, refs) = (meta.tier_id(), meta.refs());
            if tier > T2 {
                return Err(format!("{} is in tier {tier}", name()));
            }
            if refs != pins[id] {
                return Err(format!(
                    "{} has ref_count {refs} but {} sequences hold it",
                    name(),
                    pins[id]
                ));
            }
            let failed = meta.has(flags::FAILED);
            let private = !meta.is_sealed() || meta.has(flags::UNINDEXED);
            let found = self.index.get(meta.hash, &self.metas) == Some(id as u32);
            if meta.is_sealed() && private == found {
                return Err(format!(
                    "{}: unindexed flag {} but the index {} it",
                    name(),
                    private,
                    if found { "has" } else { "lacks" }
                ));
            }
            indexed += u32::from(!private);
            let mirrored = meta.has(flags::MIRRORED_ON_NVME);
            let writing = writes[id];
            let expected_heap: Vec<usize> = if state == BlockState::Cached {
                vec![tier as usize]
            } else {
                vec![]
            };
            if in_heap != expected_heap {
                return Err(format!(
                    "{} is {state:?} in tier {tier} with ref_count {refs} but sits in eviction \
                     heaps {in_heap:?}",
                    name()
                ));
            }
            let consistent = match state {
                BlockState::Free => unreachable!(),
                // A failed restore is the one pinned block outside tier 0.
                BlockState::Active if failed => tier == T2 && refs > 0 && private,
                BlockState::Active => tier == T0 && refs > 0,
                BlockState::Cached => refs == 0 && !private,
                BlockState::Prefetching => {
                    tier == T2 && !private && reads[id] && self.reserved_t0[id] != NO_SLOT
                }
                // A block being written is in RAM; in tier 1 it cannot be pinned, because a pin
                // would have copied it up to tier 0.
                BlockState::Evicting => {
                    tier != T2 && !private && writing.is_some() && (tier == T0 || refs == 0)
                }
            };
            if !consistent || (private && !failed && tier != T0) {
                return Err(format!(
                    "{} is {state:?} in tier {tier} with ref_count {refs}, flags {:#06b}",
                    name(),
                    meta.flag_bits()
                ));
            }
            if (writing.is_some() != (state == BlockState::Evicting))
                || (reads[id] != (state == BlockState::Prefetching))
                || ((self.reserved_t0[id] != NO_SLOT) != (state == BlockState::Prefetching))
            {
                return Err(format!(
                    "{} is {state:?} but its transfers disagree",
                    name()
                ));
            }
            if meta.has(flags::DIRTY) == mirrored && !failed {
                return Err(format!("{}: dirty and mirrored must be opposites", name()));
            }
            if (tier == T2 && !mirrored) || (mirrored && meta.nvme_lba == 0) {
                return Err(format!(
                    "{} is on NVMe without a valid mirror flag or lba",
                    name()
                ));
            }
            mirrored_resident += u32::from(mirrored && tier != T2);

            // What it owns.
            if tier != T2 {
                claim(
                    &mut owners[tier as usize],
                    meta.physical_slot,
                    name(),
                    tier_names[tier as usize],
                )?;
            }
            if meta.nvme_lba != 0 {
                let n =
                    nvme.ok_or_else(|| format!("{} has an lba without an NVMe tier", name()))?;
                if !(mirrored || state == BlockState::Evicting) {
                    return Err(format!("{} has an lba but no copy on NVMe", name()));
                }
                engine_core::ensure_direct_io_aligned("nvme_lba", meta.nvme_lba)
                    .map_err(|e| format!("{}: {e}", name()))?;
                let slot = n.file.slot_at(meta.nvme_lba);
                if n.file.lba(slot) != meta.nvme_lba || (tier == T2 && slot != meta.physical_slot) {
                    return Err(format!("{} has an lba that is not its NVMe slot", name()));
                }
                claim(&mut owners[2], slot, name(), tier_names[2])?;
            }
            if self.reserved_t0[id] != NO_SLOT {
                claim(
                    &mut owners[0],
                    self.reserved_t0[id],
                    format!("the restore of {}", name()),
                    tier_names[0],
                )?;
            }
            if let Some((src_tier, src_slot)) = writing {
                if src_tier != tier || src_slot != meta.physical_slot {
                    // Copied up to tier 0 during the write: the write still reads the old slot.
                    claim(
                        &mut owners[src_tier as usize],
                        src_slot,
                        format!("the write of {}", name()),
                        tier_names[src_tier as usize],
                    )?;
                    if !(src_tier == T1 && tier == T0) {
                        return Err(format!(
                            "{} moved in an impossible way during a write",
                            name()
                        ));
                    }
                }
            }
        }
        if indexed != self.index.len() {
            return Err(format!(
                "{indexed} blocks should be indexed, the index holds {}",
                self.index.len()
            ));
        }
        if mirrored_resident != self.mirrored_resident {
            return Err(format!(
                "{mirrored_resident} blocks in RAM are mirrored, the cache counts {}",
                self.mirrored_resident
            ));
        }
        for (tier, owners) in owners.iter().enumerate() {
            if let Some(slot) = owners.iter().position(Option::is_none) {
                return Err(format!(
                    "{} slot {slot} is leaked: nothing owns it",
                    tier_names[tier]
                ));
            }
        }
        for (tier, heap) in self.heaps.iter().enumerate() {
            heap.check()
                .map_err(|e| format!("{}: {e}", tier_names[tier]))?;
        }
        Ok(())
    }

    /// Checks that nothing is held: no sequence, no block, no transfer, every slot of every
    /// tier free. This is the "0 leaked blocks" condition after everything has been released
    /// and the cached blocks cleared.
    pub fn audit_empty(&self) -> Result<(), String> {
        self.audit()?;
        let usage = self.usage();
        let nothing_held = usage.tier0_used == 0
            && usage.tier1_used == 0
            && usage.nvme_used == 0
            && usage.blocks == 0
            && usage.sequences == 0
            && usage.io_pending == 0
            && self.index.len() == 0
            && self.mirrored_resident == 0;
        if nothing_held {
            Ok(())
        } else {
            Err(format!("the cache is not empty: {usage:?}"))
        }
    }
}
