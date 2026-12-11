Metal kernels (`.metal`), joined in the order below and compiled at start-up by
`crates/engine-backend/src/metal/gpu.rs` as one library:

- `common.metal`: byte loads and the exact half-float decoder
- `rmsnorm.metal`: `fused_rmsnorm_residual`
- `rope.metal`: `rope_inplace`
- `dequant.metal`: the weight decoders for f32, f16, bf16, q4_0, q5_0, q8_0, q4_K, q6_K, and the one
  order of summation both families of matrix kernels keep to
- `fused_dequant_gemv.metal`: `fused_dequant_gemv_<format>`, for batches of up to 24 tokens: a
  threadgroup computes a few rows for one token, each thread one row's chunk of 64 columns
- `fused_dequant_gemm.metal`: `fused_dequant_gemm_<format>`, for larger batches: tiles of 64 rows by
  32 tokens, the weights decoded once per tile
- `paged_attention.metal`: `paged_attention_v2` (a token's context in segments, each read once) and
  `paged_attention_combine` (the segments of a token brought together)
- `misc.metal`: `kv_store`, `swiglu`, and `half_selftest` (run once when the kernels are compiled:
  the weight decoders rely on the GPU's half-to-float conversion being exact)

Each reproduces the arithmetic of the CPU reference backend; `tests/metal_parity.rs` compares them.
