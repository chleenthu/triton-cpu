# `TRITON_CONTIG_RUNS`: contiguous-run loads for the RoPE/transpose kernels

The static count has finished 10 of its 12 jobs; the two left are the large vLLM-flow captures. Board results for the 21 RoPE/transpose kernels, `TRITON_CONTIG_RUNS` off → on, at each kernel's picked LMUL with the 24 + 5 default, median of 3 alternating rounds:

| Kernel | LMUL | Off (ms) | On (ms) | Speedup |
|---|---|---|---|---|
| Gemma `clone_transpose_view_8` | 8 | 0.992 | 0.112 | 8.9× |
| Qwen `neg_slice_transpose_view_2` | 8 | 0.562 | 0.068 | 8.3× |
| Qwen `clone_expand_transpose_unsqueeze_view_7` | 8 | 0.828 | 0.101 | 8.2× |
| Llama `clone_transpose_view_8` | 8 | 1.644 | 0.221 | 7.4× |
| Llama `neg_slice_transpose_view_2` | 8 | 1.910 | 0.279 | 6.9× |
| Gemma `cat_mean_mul_neg` (×2) | 4 | 1.971 / 0.463 | 0.416 / 0.118 | 4.7× / 3.9× |
| Llama `neg_slice_transpose_view_1` | 4 | 1.613 | 0.353 | 4.6× |
| Gemma `bmm_cat` (large) | 8 | 6.130 | 3.717 | 1.65× |
| Llama `bmm_cat` | 8 | 9.647 | 6.367 | 1.52× |
| Gemma `mean_pow_transpose_view_1` | 8 | 0.184 | 0.186 | 0.99× |

- **All 21 kernels pass** the comparison with the reference in both builds.
- **Speedup over all 21:** geomean 3.66×, range 0.99× to 8.88×.
- **Static check on Llama `clone_transpose_view_8`:** 8,520 → 174 instructions, and 1,902 → 8 spills + reloads.
- **The board is clean:** `~/vk_rv_runs` was removed.

**What fix 1 turned out to need**

Fix 1 alone wasn't enough. Removing the gather left the 512 scalar loads in place, because two other bf16 operations are also scalarized when `zvfbfmin` is missing. All three changes are behind one flag, `TRITON_CONTIG_RUNS`, so the default build is unchanged:

1. **Contiguous runs:** `ConvertMemoryOps.cpp`, the fix as planned. A load or store that is contiguous only in runs shorter than the row, such as `% 64` inside a 512-wide block, now becomes one vector load or store per run, each from a scalar start address. Before, it became a gather or scatter over a full pointer vector.
2. **bf16 runs moved as `i16`:** `ConvertMemoryOps.cpp`. Joining the 64-wide pieces into one 512-wide vector is a `shufflevector`, and without `zvfbfmin` LLVM scalarizes a bf16 `shufflevector`. The runs now move the same bits as `i16`, with one bitcast at the end.
3. **bf16 → f32 → bf16 round trip folded:** `DecomposeFpConversions.cpp`.
   - **Why:** the kernel's `.to(tl.float32)` followed by the bf16 store left a step that LLVM turned into a bf16 `fabs`, which was also scalarized. The round trip now returns the bf16 value directly.
   - **One difference:** a signaling NaN now passes through unchanged instead of coming out quiet.

**Still to check:**
- **The static count of all 84 kernels**, to make sure the flag doesn't make any non-RoPE kernel worse. I'll report it when the last two jobs finish.
- **Remaining spills in `bmm_cat`:** the two `bmm_cat` kernels (1.5–1.65×) and the `mean_pow` kernels (no change) still spill, so they have another cause.

Nothing is committed.

The static count of all 84 kernels confirms it: with `TRITON_CONTIG_RUNS=1` no kernel gets worse in either spills + reloads or instructions, and 26 of the 84 get better. The other 58 compile to exactly the same counts.

| Kernels | Count | Spills + reloads, on ÷ off (geomean) | Instructions, on ÷ off (geomean) | Unchanged | Worse |
|---|---|---|---|---|---|
| All | 84 | 0.352 | 0.449 | 58 | 0 |
| RoPE/transpose | 21 | 0.036 | 0.082 | 3 | 0 |
| Others | 63 | 0.749 | 0.792 | 55 | 0 |

The fix also helps 8 kernels outside the RoPE group. They include the huge vLLM-flow kernels that dominated the totals:

| Kernel | Spills + reloads, off → on | Instructions, off → on |
|---|---|---|
| Qwen `mul_onednn_mm_silu_slice_4` | 409 k → 310 | 1.06 M → 4.6 k |
| Gemma `gelu_mul_onednn_mm_slice_6` | 410 k → 372 | 1.12 M → 5.2 k |
| Gemma `index_select_mean_..._split` (×2) | 1.23 M → 411 k | 3.0 M → 1.0 M |
| Qwen `index_select_..._split` (×2) | 822 k → 410 k | 2.0 M → 1.06 M |
| Llama `index_select_..._split` (×2) | about 930 → about 750 | about 6.8 k → 5.6 k |

The board A/B from my last message stands: all 21 RoPE kernels pass, geomean 3.66× faster. I haven't run the 8 non-RoPE kernels above on the board, so they have no correctness or timing check yet.

The changes are in `ConvertMemoryOps.cpp` and `DecomposeFpConversions.cpp`, behind `TRITON_CONTIG_RUNS`.
