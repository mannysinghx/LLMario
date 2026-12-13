//! An index of where each Mixture-of-Experts expert lives in a model file.
//!
//! A MoE layer routes every token to a few of its experts, so most expert weights are idle at
//! any moment. To page experts in and out individually the engine has to know the byte range of
//! each one, and to read a range with Direct I/O (`O_DIRECT`, `F_NOCACHE`) the request has to
//! start and end on 4 KiB boundaries (invariant 3 of `CLAUDE.md`). Model files do not align
//! tensors that coarsely (GGUF aligns to 32 bytes), so every [`ExpertSlice`] carries two ranges:
//! the exact one, and the smallest 4 KiB-aligned one that covers it.
//!
//! Two tensor layouts are recognised:
//!
//! - **Stacked** (llama.cpp GGUF): one tensor per layer and projection,
//!   `blk.<layer>.ffn_{gate,up,down}_exps.weight`, whose outermost dimension is the expert. The
//!   expert's bytes are an equal share of the tensor.
//! - **Per expert** (Hugging Face safetensors): one tensor per expert,
//!   `…layers.<layer>.mlp.experts.<expert>.{gate,up,down}_proj.weight`.
//!
//! The index is dense: every layer from 0 to the last must have the same number of experts and
//! all three projections. A model that mixes dense and MoE layers is refused, not half-indexed.

use crate::TensorEntry;
use engine_core::{DIRECT_IO_ALIGN, EngineError, Result, align_down, align_up};
use std::collections::BTreeMap;

/// The three weight matrices of a SwiGLU expert.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ExpertProj {
    Gate = 0,
    Up = 1,
    Down = 2,
}

impl ExpertProj {
    pub const ALL: [ExpertProj; 3] = [ExpertProj::Gate, ExpertProj::Up, ExpertProj::Down];
}

/// The byte range of one projection matrix of one expert.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertSlice {
    /// Which file of a split set holds the expert ([`TensorEntry::part`]): 0 for one file.
    pub part: u32,
    /// Absolute offset of the first weight byte in that file.
    pub offset: u64,
    /// Length of the weights in bytes.
    pub len: u64,
    /// `offset` rounded down to a multiple of 4 KiB.
    pub aligned_offset: u64,
    /// A multiple of 4 KiB such that `aligned_offset + aligned_len` covers the weights. For the
    /// last tensors of a file this can reach past the end of the file; a Direct-I/O read of the
    /// range then returns fewer bytes, all of the weights included.
    pub aligned_len: u64,
}

impl ExpertSlice {
    fn new(offset: u64, len: u64) -> Result<ExpertSlice> {
        let aligned_offset = align_down(offset, DIRECT_IO_ALIGN);
        let aligned_end = offset
            .checked_add(len)
            .and_then(|end| align_up(end, DIRECT_IO_ALIGN))
            .ok_or_else(|| EngineError::Config("expert slice range overflows".into()))?;
        Ok(ExpertSlice {
            part: 0,
            offset,
            len,
            aligned_offset,
            aligned_len: aligned_end - aligned_offset,
        })
    }

    fn in_part(self, part: u32) -> ExpertSlice {
        ExpertSlice { part, ..self }
    }

    /// Where the weights start inside a buffer read from `aligned_offset`.
    pub fn lead(&self) -> u64 {
        self.offset - self.aligned_offset
    }
}

/// Per-expert byte ranges for every MoE layer of a model file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MoeSliceIndex {
    num_layers: u32,
    num_experts: u32,
    /// Indexed by `(layer * num_experts + expert) * 3 + proj`.
    slices: Vec<ExpertSlice>,
}

/// What a tensor name says about MoE.
enum Parsed {
    Stacked {
        layer: u32,
        proj: ExpertProj,
    },
    Single {
        layer: u32,
        expert: u32,
        proj: ExpertProj,
    },
}

fn parse_name(name: &str) -> Option<Parsed> {
    if let Some(rest) = name.strip_prefix("blk.") {
        let (layer, tensor) = rest.split_once('.')?;
        let proj = match tensor {
            "ffn_gate_exps.weight" => ExpertProj::Gate,
            "ffn_up_exps.weight" => ExpertProj::Up,
            "ffn_down_exps.weight" => ExpertProj::Down,
            _ => return None,
        };
        return Some(Parsed::Stacked {
            layer: layer.parse().ok()?,
            proj,
        });
    }
    // `[prefix.]layers.<layer>.mlp.experts.<expert>.<proj>.weight`
    let parts: Vec<&str> = name.split('.').collect();
    let n = parts.len();
    if n < 7 || parts[n - 7] != "layers" || parts[n - 5] != "mlp" || parts[n - 4] != "experts" {
        return None;
    }
    if parts[n - 1] != "weight" {
        return None;
    }
    let proj = match parts[n - 2] {
        "gate_proj" => ExpertProj::Gate,
        "up_proj" => ExpertProj::Up,
        "down_proj" => ExpertProj::Down,
        _ => return None,
    };
    Some(Parsed::Single {
        layer: parts[n - 6].parse().ok()?,
        expert: parts[n - 3].parse().ok()?,
        proj,
    })
}

fn bad(reason: String) -> EngineError {
    EngineError::format("model", reason)
}

impl MoeSliceIndex {
    /// Builds the index from a file's tensor list. Returns `None` for a model with no expert
    /// tensors.
    pub fn build(entries: &[TensorEntry]) -> Result<Option<MoeSliceIndex>> {
        let mut found: BTreeMap<(u32, u32, ExpertProj), ExpertSlice> = BTreeMap::new();
        let mut insert = |layer, expert, proj, slice, name: &str| {
            if found.insert((layer, expert, proj), slice).is_some() {
                return Err(bad(format!(
                    "`{name}` repeats layer {layer}, expert {expert}, {proj:?}"
                )));
            }
            Ok(())
        };
        for entry in entries {
            match parse_name(&entry.name) {
                None => {}
                Some(Parsed::Single {
                    layer,
                    expert,
                    proj,
                }) => {
                    let slice = ExpertSlice::new(entry.offset, entry.len)?.in_part(entry.part);
                    insert(layer, expert, proj, slice, &entry.name)?;
                }
                Some(Parsed::Stacked { layer, proj }) => {
                    let n = match entry.shape.as_slice() {
                        [n, _, _] if *n > 0 => *n,
                        shape => {
                            return Err(bad(format!(
                                "`{}` has shape {shape:?}; a stacked expert tensor is \
                                 [experts, rows, columns]",
                                entry.name
                            )));
                        }
                    };
                    let n32 = u32::try_from(n)
                        .map_err(|_| bad(format!("`{}` has {n} experts", entry.name)))?;
                    // Blocks of a quantised type never span rows, so the tensor divides evenly.
                    if entry.len % n != 0 {
                        return Err(bad(format!(
                            "`{}`: {} bytes do not divide into {n} experts",
                            entry.name, entry.len
                        )));
                    }
                    let per_expert = entry.len / n;
                    for expert in 0..n32 {
                        let offset = entry.offset + u64::from(expert) * per_expert;
                        let slice = ExpertSlice::new(offset, per_expert)?.in_part(entry.part);
                        insert(layer, expert, proj, slice, &entry.name)?;
                    }
                }
            }
        }
        let Some(&(last_layer, _, _)) = found.keys().next_back() else {
            return Ok(None);
        };
        let num_layers = last_layer + 1;
        let num_experts = found
            .keys()
            .map(|&(_, expert, _)| expert)
            .max()
            .unwrap_or(0)
            + 1;
        let expected = u64::from(num_layers) * u64::from(num_experts) * 3;
        if found.len() as u64 != expected {
            // Name the first hole so the message is actionable.
            for layer in 0..num_layers {
                for expert in 0..num_experts {
                    for proj in ExpertProj::ALL {
                        if !found.contains_key(&(layer, expert, proj)) {
                            return Err(EngineError::Unsupported(format!(
                                "the expert index needs every layer 0..{num_layers} to have \
                                 {num_experts} experts with gate, up and down weights; layer \
                                 {layer}, expert {expert} has no {proj:?} weights"
                            )));
                        }
                    }
                }
            }
        }
        // The map iterates in (layer, expert, proj) order, which is the index order.
        Ok(Some(MoeSliceIndex {
            num_layers,
            num_experts,
            slices: found.into_values().collect(),
        }))
    }

    pub fn num_layers(&self) -> u32 {
        self.num_layers
    }

    /// Experts per layer.
    pub fn num_experts(&self) -> u32 {
        self.num_experts
    }

    /// The gate, up and down slices of one expert, in that order. `None` if out of range.
    /// Does not allocate.
    pub fn expert(&self, layer: u32, expert: u32) -> Option<&[ExpertSlice; 3]> {
        if layer >= self.num_layers || expert >= self.num_experts {
            return None;
        }
        let start = (layer as usize * self.num_experts as usize + expert as usize) * 3;
        self.slices[start..start + 3].try_into().ok()
    }

    pub fn slice(&self, layer: u32, expert: u32, proj: ExpertProj) -> Option<&ExpertSlice> {
        Some(&self.expert(layer, expert)?[proj as usize])
    }

    /// Weight bytes of one expert (all three projections).
    pub fn expert_bytes(&self, layer: u32, expert: u32) -> Option<u64> {
        Some(self.expert(layer, expert)?.iter().map(|s| s.len).sum())
    }

    /// Every slice, ordered by layer, then expert, then projection.
    pub fn slices(&self) -> &[ExpertSlice] {
        &self.slices
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Dtype;

    fn entry(name: &str, shape: &[u64], offset: u64, len: u64) -> TensorEntry {
        TensorEntry {
            name: name.into(),
            dtype: Dtype::F32,
            shape: shape.to_vec(),
            part: 0,
            offset,
            len,
        }
    }

    #[test]
    fn slice_alignment() {
        let s = ExpertSlice::new(0, 1).unwrap();
        assert_eq!((s.aligned_offset, s.aligned_len, s.lead()), (0, 4096, 0));
        let s = ExpertSlice::new(4096, 4096).unwrap();
        assert_eq!((s.aligned_offset, s.aligned_len, s.lead()), (4096, 4096, 0));
        let s = ExpertSlice::new(4095, 2).unwrap();
        assert_eq!((s.aligned_offset, s.aligned_len, s.lead()), (0, 8192, 4095));
        let s = ExpertSlice::new(10_000, 100_000).unwrap();
        assert_eq!(s.aligned_offset, 8192);
        assert_eq!(s.aligned_offset + s.aligned_len, 110_592);
        assert_eq!(s.lead(), 1808);
        let s = ExpertSlice::new(8192, 0).unwrap();
        assert_eq!((s.aligned_offset, s.aligned_len), (8192, 0));
        assert!(ExpertSlice::new(u64::MAX - 10, 100).is_err());
        assert!(ExpertSlice::new(u64::MAX - 10, 5).is_err());
    }

    #[test]
    fn names() {
        assert!(matches!(
            parse_name("blk.17.ffn_up_exps.weight"),
            Some(Parsed::Stacked {
                layer: 17,
                proj: ExpertProj::Up
            })
        ));
        assert!(matches!(
            parse_name("model.layers.3.mlp.experts.127.down_proj.weight"),
            Some(Parsed::Single {
                layer: 3,
                expert: 127,
                proj: ExpertProj::Down
            })
        ));
        assert!(matches!(
            parse_name("layers.0.mlp.experts.0.gate_proj.weight"),
            Some(Parsed::Single {
                layer: 0,
                expert: 0,
                proj: ExpertProj::Gate
            })
        ));
        for name in [
            "blk.0.ffn_gate.weight",
            "blk.0.ffn_gate_inp.weight",
            "blk.x.ffn_gate_exps.weight",
            "blk.0.ffn_gate_exps.bias",
            "model.layers.3.mlp.gate_proj.weight",
            "model.layers.3.mlp.experts.1.gate_proj.bias",
            "model.layers.3.mlp.experts.x.gate_proj.weight",
            "model.layers.3.mlp.gate.weight",
            "token_embd.weight",
            "",
        ] {
            assert!(parse_name(name).is_none(), "{name}");
        }
    }

    #[test]
    fn no_experts_means_no_index() {
        let entries = [entry("token_embd.weight", &[8, 4], 64, 128)];
        assert_eq!(MoeSliceIndex::build(&entries).unwrap(), None);
        assert_eq!(MoeSliceIndex::build(&[]).unwrap(), None);
    }

    #[test]
    fn stacked_tensors_are_divided_evenly() {
        let per = 3 * 5 * 4;
        let entries = [
            entry("blk.0.ffn_gate_exps.weight", &[4, 3, 5], 1000, 4 * per),
            entry("blk.0.ffn_up_exps.weight", &[4, 3, 5], 2000, 4 * per),
            entry("blk.0.ffn_down_exps.weight", &[4, 5, 3], 3000, 4 * per),
        ];
        let index = MoeSliceIndex::build(&entries).unwrap().unwrap();
        assert_eq!((index.num_layers(), index.num_experts()), (1, 4));
        assert_eq!(index.slices().len(), 12);
        for expert in 0..4 {
            let [gate, up, down] = index.expert(0, expert).unwrap();
            assert_eq!(
                (gate.offset, gate.len),
                (1000 + u64::from(expert) * per, per)
            );
            assert_eq!((up.offset, up.len), (2000 + u64::from(expert) * per, per));
            assert_eq!(
                (down.offset, down.len),
                (3000 + u64::from(expert) * per, per)
            );
            assert_eq!(index.expert_bytes(0, expert), Some(3 * per));
            assert_eq!(index.slice(0, expert, ExpertProj::Up), Some(up));
        }
        assert!(index.expert(0, 4).is_none());
        assert!(index.expert(1, 0).is_none());
        assert!(index.slice(1, 0, ExpertProj::Gate).is_none());
    }

    #[test]
    fn malformed_expert_sets_are_refused() {
        // Wrong rank.
        let entries = [entry("blk.0.ffn_gate_exps.weight", &[4, 15], 0, 240)];
        assert!(matches!(
            MoeSliceIndex::build(&entries),
            Err(EngineError::Format { .. })
        ));
        // Bytes that do not divide by the expert count.
        let entries = [entry("blk.0.ffn_gate_exps.weight", &[4, 3, 5], 0, 241)];
        assert!(matches!(
            MoeSliceIndex::build(&entries),
            Err(EngineError::Format { .. })
        ));
        // A projection is missing.
        let entries = [
            entry("blk.0.ffn_gate_exps.weight", &[2, 3, 5], 0, 120),
            entry("blk.0.ffn_up_exps.weight", &[2, 3, 5], 120, 120),
        ];
        assert!(matches!(
            MoeSliceIndex::build(&entries),
            Err(EngineError::Unsupported(_))
        ));
        // Layer 0 is dense and layer 1 is MoE.
        let entries = [
            entry("blk.1.ffn_gate_exps.weight", &[2, 3, 5], 0, 120),
            entry("blk.1.ffn_up_exps.weight", &[2, 3, 5], 120, 120),
            entry("blk.1.ffn_down_exps.weight", &[2, 5, 3], 240, 120),
        ];
        assert!(matches!(
            MoeSliceIndex::build(&entries),
            Err(EngineError::Unsupported(_))
        ));
        // The same expert described in both layouts.
        let entries = [
            entry("blk.0.ffn_gate_exps.weight", &[1, 3, 5], 0, 60),
            entry("layers.0.mlp.experts.0.gate_proj.weight", &[3, 5], 60, 60),
        ];
        assert!(matches!(
            MoeSliceIndex::build(&entries),
            Err(EngineError::Format { .. })
        ));
    }
}
