Vulkan compute kernels: GLSL (`.comp`), compiled ahead of time to SPIR-V in `spv/`.

- `common.glsl`: the half-float conversions, in integer arithmetic (included by the others)
- `rmsnorm.comp`: `fused_rmsnorm_residual`
- `rope.comp`: `rope_inplace`
- `fused_dequant_gemv.comp`: `fused_dequant_gemv_<format>` for f32, f16, bf16, q4_0, q5_0, q8_0,
  q4_K, q6_K (one SPIR-V module per format, chosen with `-DFORMAT=`)
- `paged_attention.comp`: `paged_attention_v1`
- `kv_store.comp`, `swiglu.comp`, and `half_selftest.comp` (run by a test only)
- `loop_selftest.comp`: run once when a backend starts, to learn whether the driver ends a
  kernel's loops early (Mesa 22's llvmpipe does, after 65,535 rounds) and so how long a
  context the attention kernel can compute on it

`spv/*.spv` are committed, so building the engine needs no shader compiler:
`crates/engine-backend/src/vulkan/gpu.rs` includes them. After changing a source, run
`scripts/build-shaders.sh` and commit the result; `scripts/build-shaders.sh --check` (run by the
local CI) fails if a `.spv` is not what its source compiles to. `spv/GLSLANG_VERSION` names the
compiler version that wrote them.

Each kernel reproduces the arithmetic of the CPU reference backend; `tests/vulkan_parity.rs`
compares them. None needs an optional device feature.
