//! Split GGUF sets (`llama-gguf-split`): the first part opens the whole set, every tensor is
//! read from the part that holds it, and a set that is incomplete or inconsistent is refused
//! with an error that names the file at fault.

mod common;

use common::{GgufBuilder, ggml, meta, pattern};
use engine_core::EngineError;
use engine_weights::{GgufFile, MetaValue};
use std::path::PathBuf;
use tempfile::TempDir;

const PREFIX: &str = "Model-Q4";

fn u16_kv(b: GgufBuilder, key: &str, v: u16) -> GgufBuilder {
    b.kv(key.as_bytes(), meta::U16, &v.to_le_bytes())
}

fn i32_kv(b: GgufBuilder, key: &str, v: i32) -> GgufBuilder {
    b.kv(key.as_bytes(), meta::I32, &v.to_le_bytes())
}

/// A part as `llama-gguf-split` writes one: its number, the count, and in the first part the
/// model's metadata and the total tensor count. Keys use the types llama.cpp writes (`u16`,
/// `u16`, `i32`).
fn part(no: u16, count: u16, total_tensors: i32) -> GgufBuilder {
    let mut b = GgufBuilder::new();
    if no == 0 {
        b = b
            .str("general.architecture", "llama")
            .u32("llama.block_count", 7);
        b = i32_kv(b, "split.tensors.count", total_tensors);
    }
    b = u16_kv(b, "split.no", no);
    u16_kv(b, "split.count", count)
}

fn f32_tensor(b: GgufBuilder, name: &str, len: u64, seed: u64) -> GgufBuilder {
    b.tensor(name, &[len], ggml::F32, pattern(len as usize * 4, seed))
}

fn name(i: u16, count: u16) -> String {
    format!("{PREFIX}-{i:05}-of-{count:05}.gguf")
}

/// Writes the parts into a new directory; returns it and the first part's path.
fn write_set(parts: &[(String, Vec<u8>)]) -> (TempDir, PathBuf) {
    let dir = tempfile::tempdir().expect("create a temporary directory");
    for (file, bytes) in parts {
        std::fs::write(dir.path().join(file), bytes).expect("write a part");
    }
    let first = dir.path().join(&parts[0].0);
    (dir, first)
}

/// Three parts: two tensors in the first, none in the second, one in the third.
fn three_parts() -> Vec<(String, Vec<u8>)> {
    let p0 = f32_tensor(f32_tensor(part(0, 3, 3), "a", 8, 1), "b", 40, 2).build();
    let p1 = part(1, 3, 0).build();
    let p2 = f32_tensor(part(2, 3, 0).alignment(64), "c", 24, 3).build();
    vec![(name(1, 3), p0), (name(2, 3), p1), (name(3, 3), p2)]
}

fn expect_err(result: Result<GgufFile, EngineError>, needle: &str) -> EngineError {
    match result {
        Err(e) => {
            assert!(
                e.to_string().contains(needle),
                "`{e}` does not mention `{needle}`"
            );
            e
        }
        Ok(_) => panic!("expected an error about `{needle}`, but the set opened"),
    }
}

#[test]
fn the_first_part_opens_the_whole_set() {
    let parts = three_parts();
    let (_dir, first) = write_set(&parts);
    let set = GgufFile::open(&first).unwrap();

    assert_eq!(set.part_count(), 3);
    assert_eq!(set.path(), first.as_path());
    for i in 0..3u16 {
        let path = set.part_path(usize::from(i)).unwrap();
        assert_eq!(path.file_name().unwrap().to_str().unwrap(), name(i + 1, 3));
        assert_eq!(
            set.part_bytes(usize::from(i)).unwrap(),
            parts[usize::from(i)].1.as_slice()
        );
    }
    assert!(set.part_path(3).is_none() && set.part_bytes(3).is_none());
    let total: u64 = parts.iter().map(|(_, b)| b.len() as u64).sum();
    assert_eq!(set.total_len(), total);
    assert_eq!(set.as_bytes(), parts[0].1.as_slice());

    // The metadata is the first part's.
    assert_eq!(
        set.get("general.architecture"),
        Some(&MetaValue::Str("llama".into()))
    );
    assert_eq!(set.get("split.no").and_then(MetaValue::as_u64), Some(0));

    // Every tensor is found, records its part, and its bytes are the ones written.
    let names: Vec<(&str, u32)> = set
        .entries()
        .iter()
        .map(|e| (e.name.as_str(), e.part))
        .collect();
    assert_eq!(names, [("a", 0), ("b", 0), ("c", 2)]);
    for (tensor, len, seed, part) in [("a", 8, 1, 0), ("b", 40, 2, 0), ("c", 24, 3, 2)] {
        let view = set.tensor(tensor).unwrap();
        assert_eq!(view.part, part);
        assert_eq!(view.data, pattern(len * 4, seed).as_slice(), "{tensor}");
        let start = view.file_offset as usize;
        let in_part = &set.part_bytes(part as usize).unwrap()[start..start + len * 4];
        assert_eq!(in_part, view.data, "{tensor} at its recorded offset");
    }
    assert_eq!(set.tensors().count(), 3);
}

/// A read-ahead hint names a part and a range inside that part: a range that fits one part
/// but runs past another's end is refused for that one, and a part the set lacks is refused.
#[test]
fn hints_are_checked_against_the_part_they_name() {
    let parts = three_parts();
    let (_dir, first) = write_set(&parts);
    let set = GgufFile::open(&first).unwrap();
    let lens: Vec<usize> = parts.iter().map(|(_, b)| b.len()).collect();
    let longest = *lens.iter().max().unwrap();
    for (i, &len) in lens.iter().enumerate() {
        for (offset, n) in [(0, 1), (0, len), (len - 1, 1)] {
            let r = set.will_need(i, offset, n);
            if cfg!(unix) {
                r.unwrap_or_else(|e| panic!("part {i}, {offset}+{n}: {e}"));
            } else {
                assert_eq!(r.unwrap_err().kind(), std::io::ErrorKind::Unsupported);
            }
        }
        let e = set.will_need(i, len - 1, 2).unwrap_err();
        assert_eq!(e.kind(), std::io::ErrorKind::InvalidInput, "part {i}");
        if len < longest {
            let e = set.will_need(i, 0, longest).unwrap_err();
            assert_eq!(e.kind(), std::io::ErrorKind::InvalidInput, "part {i}");
        }
    }
    assert!(
        lens.iter().any(|&l| l < longest),
        "the parts differ in length"
    );
    let e = set.will_need(3, 0, 1).unwrap_err();
    assert_eq!(e.kind(), std::io::ErrorKind::InvalidInput);
}

#[test]
fn a_set_of_one_is_an_ordinary_file() {
    let bytes = f32_tensor(part(0, 1, 1), "a", 8, 1).build();
    let (_dir, first) = write_set(&[("single.gguf".to_owned(), bytes)]);
    let file = GgufFile::open(&first).unwrap();
    assert_eq!(file.part_count(), 1);
    assert_eq!(file.tensor("a").unwrap().part, 0);
}

#[test]
fn opening_a_later_part_names_the_first() {
    let parts = three_parts();
    let (dir, _first) = write_set(&parts);
    let e = expect_err(
        GgufFile::open(&dir.path().join(name(3, 3))),
        "part 3 of a split set of 3",
    );
    assert!(e.to_string().contains(&name(1, 3)), "{e}");
    assert!(matches!(e, EngineError::Unsupported(_)));
}

#[test]
fn a_missing_part_is_named() {
    let mut parts = three_parts();
    parts.remove(1);
    let (_dir, first) = write_set(&parts);
    let e = expect_err(
        GgufFile::open(&first),
        "part 2 of 3 of the split set is missing",
    );
    assert!(e.to_string().contains(&name(2, 3)), "{e}");
}

#[test]
fn a_part_with_the_wrong_number_or_count_is_refused() {
    for (wrong, says) in [
        (
            part(2, 3, 0),
            "`split.no` = Some(2), `split.count` = Some(3)",
        ),
        (
            part(1, 4, 0),
            "`split.no` = Some(1), `split.count` = Some(4)",
        ),
        (
            GgufBuilder::new(),
            "`split.no` = None, `split.count` = None",
        ),
    ] {
        let mut parts = three_parts();
        parts[1].1 = wrong.build();
        let (_dir, first) = write_set(&parts);
        let e = expect_err(GgufFile::open(&first), says);
        assert!(e.to_string().contains(&name(2, 3)), "{e}");
    }
}

#[test]
fn the_tensor_count_must_match_the_parts() {
    let mut parts = three_parts();
    parts[0].1 = f32_tensor(f32_tensor(part(0, 3, 4), "a", 8, 1), "b", 40, 2).build();
    let (_dir, first) = write_set(&parts);
    expect_err(
        GgufFile::open(&first),
        "`split.tensors.count` = 4, but the 3 parts hold 3",
    );
}

#[test]
fn a_tensor_in_two_parts_is_refused() {
    let mut parts = three_parts();
    parts[1].1 = f32_tensor(part(1, 3, 0), "b", 4, 9).build();
    let (_dir, first) = write_set(&parts);
    expect_err(GgufFile::open(&first), "duplicate tensor `b`");
}

#[test]
fn a_tensor_past_the_end_of_its_part_names_the_part() {
    let mut parts = three_parts();
    let short = parts[2].1.len() - 4;
    parts[2].1.truncate(short);
    let (_dir, first) = write_set(&parts);
    let e = expect_err(GgufFile::open(&first), "tensor `c` ends at byte");
    assert!(e.to_string().contains(&name(3, 3)), "{e}");
}

#[test]
fn impossible_split_numbers_are_refused() {
    for (no, count, needle) in [(0, 0, "`split.count` = 0"), (3, 3, "`split.no` = 3")] {
        let bytes = part(no, count, 0).build();
        let (_dir, first) = write_set(&[(name(1, 3), bytes)]);
        expect_err(GgufFile::open(&first), needle);
    }
    // A split key of a type that is not an integer.
    let bytes = GgufBuilder::new().str("split.count", "two").build();
    let (_dir, first) = write_set(&[(name(1, 2), bytes)]);
    expect_err(
        GgufFile::open(&first),
        "`split.count` is not a non-negative integer",
    );
}

#[test]
fn the_expert_index_records_the_part_of_each_expert() {
    use engine_weights::{ExpertProj, MoeSliceIndex};
    // Gate and up experts in the first part, down experts in the second.
    let experts = |b: GgufBuilder, which: &str| {
        b.tensor(
            &format!("blk.0.ffn_{which}_exps.weight"),
            &[2, 4, 8],
            ggml::F32,
            pattern(256, 5),
        )
    };
    let p0 = experts(experts(part(0, 2, 3), "gate"), "up").build();
    let p1 = experts(part(1, 2, 0), "down").build();
    let (_dir, first) = write_set(&[(name(1, 2), p0), (name(2, 2), p1)]);
    let set = GgufFile::open(&first).unwrap();
    let index = MoeSliceIndex::build(set.entries()).unwrap().unwrap();
    for expert in 0..2 {
        assert_eq!(index.slice(0, expert, ExpertProj::Gate).unwrap().part, 0);
        assert_eq!(index.slice(0, expert, ExpertProj::Up).unwrap().part, 0);
        let down = index.slice(0, expert, ExpertProj::Down).unwrap();
        assert_eq!(down.part, 1);
        let bytes = &set.part_bytes(1).unwrap()[down.offset as usize..][..down.len as usize];
        assert_eq!(bytes, &pattern(256, 5)[expert as usize * 128..][..128]);
    }
}
