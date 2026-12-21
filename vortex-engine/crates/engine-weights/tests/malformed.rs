//! Files that are wrong must be refused with an error that says why, never read as something
//! else and never a panic.

mod common;

use common::{GgufBuilder, ggml, meta, pattern, put_str, write_temp};
use engine_core::EngineError;
use engine_weights::{GgufFile, MetaValue, SafetensorsFile};

fn open_gguf(bytes: &[u8]) -> Result<GgufFile, EngineError> {
    let (_dir, path) = write_temp("model.gguf", bytes);
    GgufFile::open(&path)
}

fn expect_format(result: Result<GgufFile, EngineError>, needle: &str) {
    match result {
        Err(EngineError::Format {
            format: "GGUF",
            reason,
        }) => {
            assert!(
                reason.contains(needle),
                "`{reason}` does not mention `{needle}`"
            )
        }
        Err(other) => panic!("expected a GGUF format error about `{needle}`, got {other}"),
        Ok(_) => panic!("expected a GGUF format error about `{needle}`, but the file opened"),
    }
}

fn expect_unsupported(result: Result<GgufFile, EngineError>, needle: &str) {
    match result {
        Err(EngineError::Unsupported(reason)) => {
            assert!(
                reason.contains(needle),
                "`{reason}` does not mention `{needle}`"
            )
        }
        Err(other) => panic!("expected an unsupported error about `{needle}`, got {other}"),
        Ok(_) => panic!("expected an unsupported error about `{needle}`, but the file opened"),
    }
}

fn one_tensor() -> GgufBuilder {
    GgufBuilder::new()
        .str("general.architecture", "llama")
        .tensor("t", &[4, 32], ggml::F32, pattern(512, 1))
}

#[test]
fn a_valid_file_opens() {
    let file = open_gguf(&one_tensor().build()).unwrap();
    assert_eq!(file.tensor("t").unwrap().data, pattern(512, 1));
}

#[test]
fn missing_and_empty_files() {
    let dir = tempfile::tempdir().unwrap();
    let missing = dir.path().join("absent.gguf");
    assert!(matches!(
        GgufFile::open(&missing),
        Err(EngineError::Io { op: "open", .. })
    ));
    assert!(matches!(
        SafetensorsFile::open(&missing),
        Err(EngineError::Io { op: "open", .. })
    ));
    expect_format(open_gguf(b""), "empty");
    let (_dir, path) = write_temp("model.safetensors", b"");
    assert!(matches!(
        SafetensorsFile::open(&path),
        Err(EngineError::Format {
            format: "safetensors",
            ..
        })
    ));
}

#[test]
fn bad_magic_and_versions() {
    expect_format(open_gguf(&one_tensor().magic(*b"GGML").build()), "magic");
    expect_format(open_gguf(b"GG"), "truncated");
    expect_unsupported(open_gguf(&one_tensor().version(1).build()), "version 1");
    expect_unsupported(open_gguf(&one_tensor().version(4).build()), "version 4");
    assert_eq!(
        open_gguf(&one_tensor().version(2).build())
            .unwrap()
            .version(),
        2
    );
}

#[test]
fn truncated_files() {
    let bytes = one_tensor().build();
    let data_start = bytes.len() - 512;
    // Cut inside the header.
    for cut in [4, 8, 16, 24, 40, data_start - 40] {
        expect_format(open_gguf(&bytes[..cut]), "truncated");
    }
    // Cut inside the tensor data: the header is whole but the tensor does not fit.
    for cut in [data_start, data_start + 1, bytes.len() - 1] {
        expect_format(open_gguf(&bytes[..cut]), "past the end of the file");
    }
}

#[test]
fn implausible_counts_are_refused_before_allocating() {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"GGUF");
    bytes.extend_from_slice(&3u32.to_le_bytes());
    bytes.extend_from_slice(&u64::MAX.to_le_bytes());
    bytes.extend_from_slice(&0u64.to_le_bytes());
    expect_format(open_gguf(&bytes), "implausible");

    // A string that claims to be longer than the file.
    let mut payload = Vec::new();
    payload.extend_from_slice(&(1u64 << 40).to_le_bytes());
    let bytes = GgufBuilder::new().kv(b"k", meta::STRING, &payload).build();
    expect_format(open_gguf(&bytes), "string of");

    // An array that claims 2^60 items.
    let mut payload = Vec::new();
    payload.extend_from_slice(&meta::U8.to_le_bytes());
    payload.extend_from_slice(&(1u64 << 60).to_le_bytes());
    let bytes = GgufBuilder::new().kv(b"k", meta::ARRAY, &payload).build();
    expect_format(open_gguf(&bytes), "array of");

    // An array whose count is plausible but larger than what follows.
    let mut payload = Vec::new();
    payload.extend_from_slice(&meta::U64.to_le_bytes());
    payload.extend_from_slice(&1_000_000u64.to_le_bytes());
    let bytes = GgufBuilder::new().kv(b"k", meta::ARRAY, &payload).build();
    expect_format(open_gguf(&bytes), "truncated");
}

#[test]
fn bad_metadata() {
    let bytes = GgufBuilder::new().kv(b"k", 13, &[0; 8]).build();
    expect_format(open_gguf(&bytes), "unknown metadata value type 13");

    let mut nested = Vec::new();
    nested.extend_from_slice(&meta::ARRAY.to_le_bytes());
    nested.extend_from_slice(&1u64.to_le_bytes());
    let bytes = GgufBuilder::new().kv(b"k", meta::ARRAY, &nested).build();
    expect_format(open_gguf(&bytes), "nested");

    let bytes = GgufBuilder::new().u32("k", 1).u32("k", 2).build();
    expect_format(open_gguf(&bytes), "duplicate metadata key `k`");

    let bytes = GgufBuilder::new().kv(&[0xFF, 0xFE], meta::U8, &[1]).build();
    expect_format(open_gguf(&bytes), "not valid UTF-8");

    for alignment in [0, 24, 100] {
        let bytes = GgufBuilder::new()
            .u32("general.alignment", alignment)
            .build();
        expect_format(open_gguf(&bytes), "power of two");
    }
    let bytes = GgufBuilder::new().str("general.alignment", "32").build();
    expect_format(open_gguf(&bytes), "power of two");
}

#[test]
fn bad_tensor_infos() {
    let base = || GgufBuilder::new().str("general.architecture", "llama");

    let bytes = base()
        .tensor_raw(b"t", &[32, 4], 99, pattern(512, 1), None)
        .build();
    expect_unsupported(open_gguf(&bytes), "type id 99");

    // A Q4_K row must be a multiple of 256 weights.
    let bytes = base()
        .tensor_raw(b"t", &[100, 4], ggml::Q4_K, vec![0; 512], None)
        .build();
    expect_format(open_gguf(&bytes), "not a multiple of the 256-element block");

    let bytes = base()
        .tensor_raw(b"t", &[], ggml::F32, vec![0; 4], None)
        .build();
    expect_format(open_gguf(&bytes), "0 dimensions");
    let bytes = base()
        .tensor_raw(b"t", &[2; 5], ggml::F32, vec![0; 128], None)
        .build();
    expect_format(open_gguf(&bytes), "5 dimensions");

    let bytes = base()
        .tensor_raw(b"t", &[32, 4], ggml::F32, pattern(512, 1), Some(8))
        .build();
    expect_format(open_gguf(&bytes), "offset 8 is not aligned to 32");

    let bytes = base()
        .tensor_raw(b"t", &[32, 4], ggml::F32, pattern(512, 1), Some(1 << 40))
        .build();
    expect_format(open_gguf(&bytes), "past the end of the file");
    let far = u64::MAX - 31;
    let bytes = base()
        .tensor_raw(b"t", &[32, 4], ggml::F32, pattern(512, 1), Some(far))
        .build();
    expect_format(open_gguf(&bytes), "overflows");

    let bytes = base()
        .tensor_raw(b"t", &[u64::MAX, u64::MAX], ggml::F32, vec![], None)
        .build();
    expect_format(open_gguf(&bytes), "too large");

    let bytes = base()
        .tensor("t", &[4, 32], ggml::F32, pattern(512, 1))
        .tensor("t", &[4, 32], ggml::F32, pattern(512, 2))
        .build();
    expect_format(open_gguf(&bytes), "duplicate tensor `t`");

    let bytes = base()
        .tensor_raw(&[0xC3, 0x28], &[32, 4], ggml::F32, pattern(512, 1), None)
        .build();
    expect_format(open_gguf(&bytes), "not valid UTF-8");
}

#[test]
fn a_split_part_that_cannot_find_its_set_is_refused() {
    // The first part of a set of 3, but under a name that does not say where parts 2 and 3 are.
    // (Sets that open, and every other way a set can be wrong, are in `split_set.rs`.)
    let bytes = one_tensor()
        .u32("split.count", 3)
        .u32("split.tensors.count", 3)
        .build();
    expect_unsupported(open_gguf(&bytes), "does not end in `-00001-of-00003.gguf`");
    let bytes = one_tensor().u32("split.count", 3).build();
    expect_format(open_gguf(&bytes), "split.tensors.count");
    assert!(open_gguf(&one_tensor().u32("split.count", 1).build()).is_ok());
}

#[test]
fn custom_alignment_is_honoured() {
    let bytes = GgufBuilder::new()
        .alignment(4096)
        .tensor("a", &[3], ggml::F32, pattern(12, 1))
        .tensor("b", &[5], ggml::F32, pattern(20, 2))
        .build();
    let file = open_gguf(&bytes).unwrap();
    assert_eq!(file.alignment(), 4096);
    assert_eq!(file.data_offset() % 4096, 0);
    let (a, b) = (file.tensor("a").unwrap(), file.tensor("b").unwrap());
    assert_eq!(a.file_offset, file.data_offset());
    assert_eq!(b.file_offset, file.data_offset() + 4096);
    assert_eq!((a.data, b.data), (&pattern(12, 1)[..], &pattern(20, 2)[..]));
}

#[test]
fn every_metadata_type_is_read() {
    let mut string = Vec::new();
    put_str(&mut string, "héllo".as_bytes());
    let mut not_utf8 = Vec::new();
    put_str(&mut not_utf8, &[b'a', 0xE6, 0x97]);
    let mut array = Vec::new();
    array.extend_from_slice(&meta::I16.to_le_bytes());
    array.extend_from_slice(&3u64.to_le_bytes());
    for v in [-1i16, 0, 300] {
        array.extend_from_slice(&v.to_le_bytes());
    }
    let bytes = GgufBuilder::new()
        .kv(b"u8", meta::U8, &[200])
        .kv(b"i8", meta::I8, &(-3i8).to_le_bytes())
        .kv(b"u16", meta::U16, &60_000u16.to_le_bytes())
        .kv(b"i16", meta::I16, &(-30_000i16).to_le_bytes())
        .kv(b"u32", meta::U32, &4_000_000_000u32.to_le_bytes())
        .kv(b"i32", meta::I32, &(-2_000_000_000i32).to_le_bytes())
        .kv(b"f32", meta::F32, &1.5f32.to_le_bytes())
        .kv(b"bool", meta::BOOL, &[1])
        .kv(b"string", meta::STRING, &string)
        .kv(b"fragment", meta::STRING, &not_utf8)
        .kv(b"array", meta::ARRAY, &array)
        .kv(b"u64", meta::U64, &u64::MAX.to_le_bytes())
        .kv(b"i64", meta::I64, &i64::MIN.to_le_bytes())
        .kv(b"f64", meta::F64, &(-0.25f64).to_le_bytes())
        .build();
    let file = open_gguf(&bytes).unwrap();
    let get = |key: &str| {
        file.get(key)
            .unwrap_or_else(|| panic!("{key} missing"))
            .clone()
    };
    assert_eq!(get("u8"), MetaValue::U8(200));
    assert_eq!(get("i8"), MetaValue::I8(-3));
    assert_eq!(get("u16"), MetaValue::U16(60_000));
    assert_eq!(get("i16"), MetaValue::I16(-30_000));
    assert_eq!(get("u32"), MetaValue::U32(4_000_000_000));
    assert_eq!(get("i32"), MetaValue::I32(-2_000_000_000));
    assert_eq!(get("f32"), MetaValue::F32(1.5));
    assert_eq!(get("bool"), MetaValue::Bool(true));
    assert_eq!(get("string"), MetaValue::Str("héllo".into()));
    // A token that is a fragment of a multi-byte character is kept, with a replacement mark.
    assert_eq!(get("fragment"), MetaValue::Str("a\u{FFFD}".into()));
    assert_eq!(
        get("array"),
        MetaValue::Array(vec![
            MetaValue::I16(-1),
            MetaValue::I16(0),
            MetaValue::I16(300)
        ])
    );
    assert_eq!(get("u64"), MetaValue::U64(u64::MAX));
    assert_eq!(get("i64"), MetaValue::I64(i64::MIN));
    assert_eq!(get("f64"), MetaValue::F64(-0.25));
    assert_eq!(file.metadata().len(), 14);
    assert!(file.entries().is_empty());
}

/// A safetensors file from a hand-written JSON header and `data_len` zero bytes of data.
fn safetensors_bytes(header: &str, data_len: usize) -> Vec<u8> {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
    bytes.extend_from_slice(header.as_bytes());
    bytes.resize(bytes.len() + data_len, 0);
    bytes
}

fn open_safetensors(bytes: &[u8]) -> Result<SafetensorsFile, EngineError> {
    let (_dir, path) = write_temp("model.safetensors", bytes);
    SafetensorsFile::open(&path)
}

fn expect_bad_safetensors(bytes: &[u8], case: &str) {
    match open_safetensors(bytes) {
        Err(EngineError::Format {
            format: "safetensors",
            ..
        }) => {}
        Err(other) => panic!("{case}: expected a safetensors format error, got {other}"),
        Ok(_) => panic!("{case}: expected a safetensors format error, but the file opened"),
    }
}

#[test]
fn malformed_safetensors() {
    let good = r#"{"t":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}}"#;
    let file = open_safetensors(&safetensors_bytes(good, 16)).unwrap();
    assert_eq!(file.tensor("t").unwrap().shape, [2, 2]);
    assert!(file.metadata().is_empty());

    expect_bad_safetensors(&safetensors_bytes(good, 15), "data one byte short");
    expect_bad_safetensors(&safetensors_bytes(good, 17), "a trailing byte");
    expect_bad_safetensors(&[1, 2, 3], "shorter than the length prefix");
    expect_bad_safetensors(&u64::MAX.to_le_bytes(), "an absurd header length");
    expect_bad_safetensors(
        &safetensors_bytes("{ not json", 0),
        "a header that is not JSON",
    );

    let mut cut = safetensors_bytes(good, 16);
    cut.truncate(20);
    expect_bad_safetensors(&cut, "cut inside the header");

    let wrong_size = r#"{"t":{"dtype":"F32","shape":[2,2],"data_offsets":[0,12]}}"#;
    expect_bad_safetensors(
        &safetensors_bytes(wrong_size, 12),
        "range smaller than the shape",
    );

    let overlap = r#"{"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]},"b":{"dtype":"U8","shape":[4],"data_offsets":[2,6]}}"#;
    expect_bad_safetensors(&safetensors_bytes(overlap, 6), "overlapping tensors");

    let gap = r#"{"a":{"dtype":"U8","shape":[4],"data_offsets":[4,8]}}"#;
    expect_bad_safetensors(&safetensors_bytes(gap, 8), "a hole before the first tensor");
}

#[test]
fn safetensors_dtypes_the_engine_does_not_read_are_named() {
    let header = r#"{"w":{"dtype":"F8_E4M3","shape":[4],"data_offsets":[0,4]}}"#;
    match open_safetensors(&safetensors_bytes(header, 4)) {
        Err(EngineError::Unsupported(reason)) => {
            assert!(
                reason.contains("`w`") && reason.contains("F8_E4M3"),
                "{reason}"
            )
        }
        Err(other) => panic!("expected an unsupported error, got {other}"),
        Ok(_) => panic!("expected an unsupported error, but the file opened"),
    }
}
