Vulkan compute kernels: GLSL (`.comp`), compiled ahead of time to SPIR-V in `spv/`.

- `common.glsl`: the half-float conversions, in integer arithmetic, and the switch that leaves
  halves to the device where its own conversion is exact (included by the others)
- `dequant.glsl`: the weight formats' decoders, a word of the matrix at a time, and the order
  every matrix kernel sums in (included by the two below)
- `fused_dequant_gemv.comp`: `fused_dequant_gemv_<format>`, the matrix kernels for a few
  tokens: a work group computes some rows for one token
- `fused_dequant_gemm.comp`: `fused_dequant_gemm_<format>`, the matrix kernels for many
  tokens: a work group computes a tile of 64 rows by 32 tokens and decodes its weights once.
  Both for f32, f16, bf16, q4_0, q5_0, q8_0, q4_K, q6_K (one SPIR-V module per format and
  kernel, chosen with `-DFORMAT=`), and both give the same bits
- `rmsnorm.comp`: `fused_rmsnorm_residual`, a work group a token
- `rope.comp`: `rope_inplace`
- `paged_attention.comp`: `paged_attention_v2`, a work group for 64 positions of one head's
  context: their scores, weights and weighted values
- `paged_attention_combine.comp`: adds a head's segments of 64 positions
- `kv_store.comp`, `swiglu.comp`
- `half_selftest.comp`, `fma_selftest.comp`, `loop_selftest.comp`: run once when a backend
  starts. The first two decide how the other kernels are built: whether half floats are left
  to the device (only if it converts every one of the 65,536 exactly; Mesa 22's llvmpipe gets
  the subnormal ones wrong) and whether sums use `fma()` (only if the device's is a fused
  multiply-add on floats and on vectors; otherwise every product and every sum is rounded on
  its own, which MoltenVK runs three times slower). The third finds whether the driver ends
  a kernel's loops early (Mesa 22's llvmpipe does, after 65,535 rounds) and so how wide a
  matrix and how long a context the kernels can compute on it

The backend sets three specialization constants when it builds a kernel: 0, the invocations
of a work group, for the kernels whose work groups it sizes for the device and the model
(`fused_dequant_gemv_*`, `fused_rmsnorm_residual`, `paged_attention_combine`); 1, whether
half floats are left to the device; 2, whether sums are fused. A kernel without one of them
ignores it.

`spv/*.spv` are committed, so building the engine needs no shader compiler:
`crates/engine-backend/src/vulkan/gpu.rs` includes them. After changing a source, run
`scripts/build-shaders.sh` and commit the result; `scripts/build-shaders.sh --check` (run by the
local CI) fails if a `.spv` is not what its source compiles to. `spv/GLSLANG_VERSION` names the
compiler version that wrote them.

Each kernel computes what the CPU reference backend computes, to within rounding;
`tests/vulkan_parity.rs` compares them. None needs an optional device feature or more than
Vulkan requires of every device: work groups share partial results through shared memory and
`barrier()`, not subgroup operations, in at most 128 invocations (more where the device has
them) and 16 KiB.
