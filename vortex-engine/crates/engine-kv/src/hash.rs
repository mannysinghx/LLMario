//! The chained block hash (`CLAUDE.md` §5.1):
//!
//! `H_i = XXH3_128(H_{i-1} || tokens[0..B] || model_id || kv_dtype || lora_id)`
//!
//! Two sequences share a block exactly when their hashes for it are equal, and a block's hash
//! covers everything before it through `H_{i-1}`, so equal hashes mean equal prefixes.
//!
//! # The salt (owner's decision, 2026-12-10)
//!
//! The specification's formula has no salt. Unsalted XXH3 has two problems on a server shared by
//! people who do not trust each other: a client can learn that its prompt starts like someone
//! else's (the answer comes back faster), and XXH3 with its public default secret is not
//! collision-resistant, so a crafted prompt could be given another prompt's blocks.
//!
//! A [`HashDomain`] therefore takes a 128-bit salt. It enters twice: it is hashed into the root
//! `H_{-1}`, so chains under different salts never meet, and it seeds every XXH3 call, so the
//! hash's internal secret is not the public default. A single-user engine uses
//! [`HashDomain::SINGLE_USER_SALT`]; a shared server gives each tenant a secret salt.
//!
//! This is separation, not cryptography: XXH3 is not a MAC, and nothing here is claimed to
//! withstand an attacker who can observe hash values.

use xxhash_rust::xxh3::{xxh3_64, xxh3_128_with_seed};

/// Largest block size, in tokens, that [`HashDomain::chain`] accepts.
pub const MAX_BLOCK_TOKENS: usize = 32;

const SUFFIX_BYTES: usize = 8 + 1 + 8;
const MAX_INPUT_BYTES: usize = 16 + 4 * MAX_BLOCK_TOKENS + SUFFIX_BYTES;

/// Everything besides the tokens that decides whether two KV blocks are interchangeable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HashDomain {
    model_id: u64,
    kv_dtype: u8,
    lora_id: u64,
    salt: u128,
    seed: u64,
}

impl HashDomain {
    /// The salt of an engine with one user. Public and fixed: it separates nothing, it only
    /// keeps the single-user case on the same code path as the salted one.
    pub const SINGLE_USER_SALT: u128 = u128::from_le_bytes(*b"vortex-kv-salt-1");

    /// `model_id` identifies the weights, `kv_dtype` the element type the KV data is stored in,
    /// `lora_id` the adapter applied (0 for none).
    pub fn new(model_id: u64, kv_dtype: u8, lora_id: u64, salt: u128) -> Self {
        HashDomain {
            model_id,
            kv_dtype,
            lora_id,
            salt,
            seed: xxh3_64(&salt.to_le_bytes()),
        }
    }

    fn suffix(&self) -> [u8; SUFFIX_BYTES] {
        let mut suffix = [0u8; SUFFIX_BYTES];
        suffix[..8].copy_from_slice(&self.model_id.to_le_bytes());
        suffix[8] = self.kv_dtype;
        suffix[9..].copy_from_slice(&self.lora_id.to_le_bytes());
        suffix
    }

    /// `H_{-1}`: the parent hash of a sequence's first block. It depends on the salt, the block
    /// size and the domain, so caches that differ in any of them share nothing.
    pub fn root(&self, block_tokens: u32) -> u128 {
        const TAG: &[u8; 16] = b"vortex-kv-root/1";
        let mut input = [0u8; 16 + 16 + 4 + SUFFIX_BYTES];
        input[..16].copy_from_slice(TAG);
        input[16..32].copy_from_slice(&self.salt.to_le_bytes());
        input[32..36].copy_from_slice(&block_tokens.to_le_bytes());
        input[36..].copy_from_slice(&self.suffix());
        nonzero(xxh3_128_with_seed(&input, self.seed))
    }

    /// `H_i` from `H_{i-1}` and the block's tokens. Works on the stack: no allocation.
    ///
    /// # Panics
    /// If `tokens` is longer than [`MAX_BLOCK_TOKENS`].
    pub fn chain(&self, parent: u128, tokens: &[u32]) -> u128 {
        assert!(
            tokens.len() <= MAX_BLOCK_TOKENS,
            "a KV block has at most {MAX_BLOCK_TOKENS} tokens"
        );
        let mut input = [0u8; MAX_INPUT_BYTES];
        input[..16].copy_from_slice(&parent.to_le_bytes());
        let mut at = 16;
        for token in tokens {
            input[at..at + 4].copy_from_slice(&token.to_le_bytes());
            at += 4;
        }
        input[at..at + SUFFIX_BYTES].copy_from_slice(&self.suffix());
        nonzero(xxh3_128_with_seed(&input[..at + SUFFIX_BYTES], self.seed))
    }
}

/// A hash of 0 means "unsealed" in `BlockMeta`, so a sealed block must never hash to it.
fn nonzero(hash: u128) -> u128 {
    if hash == 0 { 1 } else { hash }
}

#[cfg(test)]
mod tests {
    use super::*;
    use xxhash_rust::xxh3::xxh3_128;

    #[test]
    fn the_hash_is_xxh3_128_as_published() {
        // Reference values of XXH3_128bits from the xxHash project's test vectors: the empty
        // input with seed 0.
        assert_eq!(xxh3_128(b""), 0x99aa06d3014798d86001c324468d497f);
        assert_eq!(xxh3_128_with_seed(b"", 0), xxh3_128(b""));
    }

    #[test]
    fn chain_follows_the_specified_formula() {
        let domain = HashDomain::new(0x1122_3344_5566_7788, 9, 0xAABB, 42);
        let tokens: Vec<u32> = (1000..1016).collect();
        let parent = 0x0123_4567_89ab_cdef_0011_2233_4455_6677u128;

        // H_i = XXH3_128(H_{i-1} || tokens || model_id || kv_dtype || lora_id), written out.
        let mut input = Vec::new();
        input.extend_from_slice(&parent.to_le_bytes());
        for t in &tokens {
            input.extend_from_slice(&t.to_le_bytes());
        }
        input.extend_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());
        input.push(9);
        input.extend_from_slice(&0xAABBu64.to_le_bytes());
        let seed = xxh3_64(&42u128.to_le_bytes());
        assert_eq!(
            domain.chain(parent, &tokens),
            xxh3_128_with_seed(&input, seed)
        );
    }

    #[test]
    fn every_input_changes_the_hash() {
        let base = HashDomain::new(1, 2, 3, 4);
        let tokens: Vec<u32> = (0..16).collect();
        let root = base.root(16);
        let h = base.chain(root, &tokens);
        assert_ne!(h, 0);
        assert_eq!(h, base.chain(root, &tokens), "deterministic");

        let mut other = tokens.clone();
        other[15] += 1;
        assert_ne!(h, base.chain(root, &other), "a token");
        assert_ne!(h, base.chain(root, &tokens[..15]), "the token count");
        assert_ne!(h, base.chain(root ^ 1, &tokens), "the parent");
        for (what, domain) in [
            ("model", HashDomain::new(9, 2, 3, 4)),
            ("dtype", HashDomain::new(1, 9, 3, 4)),
            ("lora", HashDomain::new(1, 2, 9, 4)),
            ("salt", HashDomain::new(1, 2, 3, 9)),
        ] {
            assert_ne!(h, domain.chain(root, &tokens), "{what}");
            assert_ne!(root, domain.root(16), "{what} in the root");
        }
        assert_ne!(root, base.root(32), "block size in the root");
    }

    #[test]
    fn the_chain_orders_blocks() {
        let domain = HashDomain::new(1, 2, 3, HashDomain::SINGLE_USER_SALT);
        let a: Vec<u32> = (0..32).collect();
        let b: Vec<u32> = (32..64).collect();
        let root = domain.root(32);
        let ab = domain.chain(domain.chain(root, &a), &b);
        let ba = domain.chain(domain.chain(root, &b), &a);
        assert_ne!(ab, ba);
        // The same block content under different prefixes is a different block.
        assert_ne!(
            domain.chain(domain.chain(root, &a), &b),
            domain.chain(root, &b)
        );
    }

    #[test]
    fn zero_is_never_returned() {
        assert_eq!(nonzero(0), 1);
        assert_eq!(nonzero(7), 7);
    }

    #[test]
    #[should_panic(expected = "at most 32 tokens")]
    fn longer_blocks_are_refused() {
        HashDomain::new(1, 2, 3, 4).chain(0, &[0u32; 33]);
    }
}
