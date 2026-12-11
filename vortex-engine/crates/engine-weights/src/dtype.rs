//! Tensor element types and the block geometry of the quantised ones ("quant packing").
//!
//! One enum covers both file formats: the plain types of safetensors and the ggml types of GGUF.
//! A quantised type stores a tensor row as a run of fixed-size blocks; [`QuantLayout`] says how
//! many elements a block holds and how many bytes it takes, which is all a loader needs to size
//! and slice a tensor without decoding it.
//!
//! The ggml ids and block sizes were ported from this repository's existing engine
//! (`crates/engine/core/src/dtype.rs`), which transcribed them from `ggml-common.h` and
//! `gguf-py/gguf/constants.py` (both MIT) in October 2026. The test below recomputes every block
//! size from the C struct fields, so a slip in either transcription fails.

/// A tensor element type. Variants are in table order; do not reorder without [`TABLE`].
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Dtype {
    Bool,
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    U64,
    I64,
    F16,
    BF16,
    F32,
    F64,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2_K,
    Q3_K,
    Q4_K,
    Q5_K,
    Q6_K,
    Q8_K,
    IQ2_XXS,
    IQ2_XS,
    IQ3_XXS,
    IQ1_S,
    IQ4_NL,
    IQ3_S,
    IQ2_S,
    IQ4_XS,
    IQ1_M,
    TQ1_0,
    TQ2_0,
    MXFP4,
    NVFP4,
    Q1_0,
    Q2_0,
}

/// How a type packs elements into bytes: `block_elems` elements occupy `block_bytes` bytes.
/// Plain types have one element per block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuantLayout {
    pub block_elems: u32,
    pub block_bytes: u32,
}

struct Row {
    dtype: Dtype,
    name: &'static str,
    /// The GGUF tensor type id, for types GGUF can carry.
    ggml_id: Option<u32>,
    layout: QuantLayout,
}

const fn row(
    dtype: Dtype,
    name: &'static str,
    ggml_id: Option<u32>,
    elems: u32,
    bytes: u32,
) -> Row {
    Row {
        dtype,
        name,
        ggml_id,
        layout: QuantLayout {
            block_elems: elems,
            block_bytes: bytes,
        },
    }
}

/// One row per [`Dtype`], in declaration order (`TABLE[d as usize].dtype == d`, tested).
const TABLE: [Row; 40] = [
    row(Dtype::Bool, "bool", None, 1, 1),
    row(Dtype::U8, "u8", None, 1, 1),
    row(Dtype::I8, "i8", Some(24), 1, 1),
    row(Dtype::U16, "u16", None, 1, 2),
    row(Dtype::I16, "i16", Some(25), 1, 2),
    row(Dtype::U32, "u32", None, 1, 4),
    row(Dtype::I32, "i32", Some(26), 1, 4),
    row(Dtype::U64, "u64", None, 1, 8),
    row(Dtype::I64, "i64", Some(27), 1, 8),
    row(Dtype::F16, "f16", Some(1), 1, 2),
    row(Dtype::BF16, "bf16", Some(30), 1, 2),
    row(Dtype::F32, "f32", Some(0), 1, 4),
    row(Dtype::F64, "f64", Some(28), 1, 8),
    row(Dtype::Q4_0, "q4_0", Some(2), 32, 18),
    row(Dtype::Q4_1, "q4_1", Some(3), 32, 20),
    row(Dtype::Q5_0, "q5_0", Some(6), 32, 22),
    row(Dtype::Q5_1, "q5_1", Some(7), 32, 24),
    row(Dtype::Q8_0, "q8_0", Some(8), 32, 34),
    row(Dtype::Q8_1, "q8_1", Some(9), 32, 36),
    row(Dtype::Q2_K, "q2_K", Some(10), 256, 84),
    row(Dtype::Q3_K, "q3_K", Some(11), 256, 110),
    row(Dtype::Q4_K, "q4_K", Some(12), 256, 144),
    row(Dtype::Q5_K, "q5_K", Some(13), 256, 176),
    row(Dtype::Q6_K, "q6_K", Some(14), 256, 210),
    row(Dtype::Q8_K, "q8_K", Some(15), 256, 292),
    row(Dtype::IQ2_XXS, "iq2_xxs", Some(16), 256, 66),
    row(Dtype::IQ2_XS, "iq2_xs", Some(17), 256, 74),
    row(Dtype::IQ3_XXS, "iq3_xxs", Some(18), 256, 98),
    row(Dtype::IQ1_S, "iq1_s", Some(19), 256, 50),
    row(Dtype::IQ4_NL, "iq4_nl", Some(20), 32, 18),
    row(Dtype::IQ3_S, "iq3_s", Some(21), 256, 110),
    row(Dtype::IQ2_S, "iq2_s", Some(22), 256, 82),
    row(Dtype::IQ4_XS, "iq4_xs", Some(23), 256, 136),
    row(Dtype::IQ1_M, "iq1_m", Some(29), 256, 56),
    row(Dtype::TQ1_0, "tq1_0", Some(34), 256, 54),
    row(Dtype::TQ2_0, "tq2_0", Some(35), 256, 66),
    row(Dtype::MXFP4, "mxfp4", Some(39), 32, 17),
    row(Dtype::NVFP4, "nvfp4", Some(40), 64, 36),
    row(Dtype::Q1_0, "q1_0", Some(41), 128, 18),
    row(Dtype::Q2_0, "q2_0", Some(42), 64, 18),
];

impl Dtype {
    const fn row(self) -> &'static Row {
        &TABLE[self as usize]
    }

    /// Every type, in declaration order.
    pub fn all() -> impl Iterator<Item = Dtype> {
        TABLE.iter().map(|r| r.dtype)
    }

    /// Lower-case name as llama.cpp prints it ("q4_K", "f16").
    pub const fn name(self) -> &'static str {
        self.row().name
    }

    pub const fn layout(self) -> QuantLayout {
        self.row().layout
    }

    /// True for block-quantised types.
    pub const fn is_quantized(self) -> bool {
        self.layout().block_elems > 1
    }

    /// The GGUF tensor type id, or `None` for a type GGUF cannot carry.
    pub const fn ggml_id(self) -> Option<u32> {
        self.row().ggml_id
    }

    /// The type with this GGUF tensor type id.
    pub fn from_ggml_id(id: u32) -> Option<Dtype> {
        TABLE
            .iter()
            .find(|r| r.ggml_id == Some(id))
            .map(|r| r.dtype)
    }

    /// The engine type for a safetensors dtype, or `None` for the ones the engine does not read
    /// (4-, 6- and 8-bit floats and complex numbers).
    pub fn from_safetensors(dtype: ::safetensors::Dtype) -> Option<Dtype> {
        use ::safetensors::Dtype as St;
        Some(match dtype {
            St::BOOL => Dtype::Bool,
            St::U8 => Dtype::U8,
            St::I8 => Dtype::I8,
            St::U16 => Dtype::U16,
            St::I16 => Dtype::I16,
            St::U32 => Dtype::U32,
            St::I32 => Dtype::I32,
            St::U64 => Dtype::U64,
            St::I64 => Dtype::I64,
            St::F16 => Dtype::F16,
            St::BF16 => Dtype::BF16,
            St::F32 => Dtype::F32,
            St::F64 => Dtype::F64,
            _ => return None,
        })
    }
}

impl std::fmt::Display for Dtype {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl QuantLayout {
    /// Bits one element costs.
    pub fn bits_per_weight(self) -> f64 {
        f64::from(self.block_bytes) * 8.0 / f64::from(self.block_elems)
    }

    /// Bytes of a tensor with this layout and the given shape (outermost dimension first).
    ///
    /// Blocks never span rows, so the innermost dimension must be a whole number of blocks. A
    /// scalar (empty shape) is one element. The error text says what is wrong with the shape.
    pub fn tensor_bytes(self, shape: &[u64]) -> std::result::Result<u64, String> {
        let (row_len, outer) = match shape.split_last() {
            Some((last, outer)) => (*last, outer),
            None => (1, &[][..]),
        };
        let elems = u64::from(self.block_elems);
        if row_len % elems != 0 {
            return Err(format!(
                "innermost dimension {row_len} is not a multiple of the {elems}-element block"
            ));
        }
        let mut bytes = (row_len / elems).checked_mul(u64::from(self.block_bytes));
        for dim in outer {
            bytes = bytes.and_then(|b| b.checked_mul(*dim));
        }
        bytes.ok_or_else(|| format!("shape {shape:?} is too large to address"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_is_in_enum_order() {
        for (i, r) in TABLE.iter().enumerate() {
            assert_eq!(r.dtype as usize, i, "{}", r.name);
        }
        assert_eq!(Dtype::all().count(), TABLE.len());
    }

    #[test]
    fn names_and_ggml_ids_are_unique() {
        let mut names: Vec<_> = TABLE.iter().map(|r| r.name).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), TABLE.len());
        let mut ids: Vec<_> = TABLE.iter().filter_map(|r| r.ggml_id).collect();
        let n = ids.len();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), n);
    }

    #[test]
    fn ggml_ids_round_trip_and_unknown_ids_are_refused() {
        for d in Dtype::all() {
            if let Some(id) = d.ggml_id() {
                assert_eq!(Dtype::from_ggml_id(id), Some(d));
            }
        }
        assert_eq!(Dtype::from_ggml_id(0), Some(Dtype::F32));
        assert_eq!(Dtype::from_ggml_id(12), Some(Dtype::Q4_K));
        // Ids with no row in the table (4 and 5 were Q4_2 and Q4_3, which ggml removed).
        for id in [4, 5, 31, 32, 33, 36, 43, 1000, u32::MAX] {
            assert_eq!(Dtype::from_ggml_id(id), None, "{id}");
        }
        for d in [Dtype::Bool, Dtype::U8, Dtype::U16, Dtype::U32, Dtype::U64] {
            assert_eq!(d.ggml_id(), None);
        }
    }

    /// `sizeof(block_*)` in `ggml-common.h`, written out from the struct fields.
    fn block_bytes_from_c_structs(d: Dtype) -> Option<u32> {
        const HALF: u32 = 2; // ggml_half
        const QK_K: u32 = 256;
        const K_SCALE_SIZE: u32 = 12;
        Some(match d {
            Dtype::Q4_0 => HALF + 32 / 2,
            Dtype::Q4_1 => 2 * HALF + 32 / 2,
            Dtype::Q5_0 => HALF + 4 + 32 / 2,
            Dtype::Q5_1 => 2 * HALF + 4 + 32 / 2,
            Dtype::Q8_0 => HALF + 32,
            Dtype::Q8_1 => 2 * HALF + 32,
            Dtype::Q2_K => 2 * HALF + QK_K / 16 + QK_K / 4,
            Dtype::Q3_K => HALF + QK_K / 4 + QK_K / 8 + 12,
            Dtype::Q4_K => 2 * HALF + K_SCALE_SIZE + QK_K / 2,
            Dtype::Q5_K => 2 * HALF + K_SCALE_SIZE + QK_K / 2 + QK_K / 8,
            Dtype::Q6_K => HALF + QK_K / 16 + 3 * QK_K / 4,
            Dtype::Q8_K => 4 + QK_K + QK_K / 16 * 2,
            Dtype::IQ2_XXS => HALF + QK_K / 8 * 2,
            Dtype::IQ2_XS => HALF + QK_K / 8 * 2 + QK_K / 32,
            Dtype::IQ3_XXS => HALF + 3 * (QK_K / 8),
            Dtype::IQ1_S => HALF + QK_K / 8 + QK_K / 16,
            Dtype::IQ4_NL => HALF + 32 / 2,
            Dtype::IQ3_S => HALF + 13 * (QK_K / 32) + QK_K / 64,
            Dtype::IQ2_S => HALF + QK_K / 4 + QK_K / 16,
            Dtype::IQ4_XS => HALF + 2 + QK_K / 64 + QK_K / 2,
            Dtype::IQ1_M => QK_K / 8 + QK_K / 16 + QK_K / 32,
            Dtype::TQ1_0 => HALF + QK_K / 64 + (QK_K - 4 * QK_K / 64) / 5,
            Dtype::TQ2_0 => HALF + QK_K / 4,
            Dtype::MXFP4 => 1 + 32 / 2,
            Dtype::NVFP4 => 64 / 16 + 64 / 2,
            Dtype::Q1_0 => HALF + 128 / 8,
            Dtype::Q2_0 => HALF + 64 / 4,
            _ => return None,
        })
    }

    #[test]
    fn block_sizes_agree_with_the_c_structs() {
        let mut quantized = 0;
        for d in Dtype::all() {
            match block_bytes_from_c_structs(d) {
                Some(bytes) => {
                    assert!(d.is_quantized(), "{d}");
                    assert_eq!(d.layout().block_bytes, bytes, "{d}");
                    quantized += 1;
                }
                None => {
                    assert!(!d.is_quantized(), "{d}");
                    assert_eq!(d.layout().block_elems, 1, "{d}");
                }
            }
        }
        assert_eq!(quantized, 27);
    }

    #[test]
    fn bits_per_weight() {
        assert_eq!(Dtype::F32.layout().bits_per_weight(), 32.0);
        assert_eq!(Dtype::Q4_K.layout().bits_per_weight(), 4.5);
        assert_eq!(Dtype::Q8_0.layout().bits_per_weight(), 8.5);
        assert_eq!(Dtype::Q4_0.layout().bits_per_weight(), 4.5);
        assert_eq!(Dtype::Q6_K.layout().bits_per_weight(), 6.5625);
    }

    #[test]
    fn tensor_bytes() {
        let f32 = Dtype::F32.layout();
        assert_eq!(f32.tensor_bytes(&[]), Ok(4));
        assert_eq!(f32.tensor_bytes(&[10]), Ok(40));
        assert_eq!(f32.tensor_bytes(&[3, 5, 7]), Ok(420));
        assert_eq!(f32.tensor_bytes(&[3, 0, 7]), Ok(0));
        let q4k = Dtype::Q4_K.layout();
        assert_eq!(q4k.tensor_bytes(&[4096, 4096]), Ok(4096 * 16 * 144));
        assert_eq!(q4k.tensor_bytes(&[8, 2, 512]), Ok(8 * 2 * 2 * 144));
        // The row, not the tensor, has to be a whole number of blocks.
        assert!(q4k.tensor_bytes(&[256, 100]).is_err());
        assert!(q4k.tensor_bytes(&[]).is_err());
        assert!(Dtype::Q8_0.layout().tensor_bytes(&[2, 48]).is_err());
        assert!(f32.tensor_bytes(&[u64::MAX, 2]).is_err());
        assert!(f32.tensor_bytes(&[1 << 40, 1 << 40]).is_err());
    }

    #[test]
    fn safetensors_types() {
        use ::safetensors::Dtype as St;
        let pairs = [
            (St::BOOL, Dtype::Bool),
            (St::U8, Dtype::U8),
            (St::I8, Dtype::I8),
            (St::U16, Dtype::U16),
            (St::I16, Dtype::I16),
            (St::U32, Dtype::U32),
            (St::I32, Dtype::I32),
            (St::U64, Dtype::U64),
            (St::I64, Dtype::I64),
            (St::F16, Dtype::F16),
            (St::BF16, Dtype::BF16),
            (St::F32, Dtype::F32),
            (St::F64, Dtype::F64),
        ];
        for (st, ours) in pairs {
            assert_eq!(Dtype::from_safetensors(st), Some(ours));
            // The engine and the safetensors crate must agree on the element size.
            assert_eq!(
                ours.layout().block_bytes as usize * 8,
                st.bitsize(),
                "{ours}"
            );
        }
        for st in [St::F4, St::F6_E2M3, St::F8_E4M3, St::C64] {
            assert_eq!(Dtype::from_safetensors(st), None);
        }
    }
}
