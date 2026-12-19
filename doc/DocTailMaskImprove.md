# Near-1.0× kernels: what changed

I compiled each kernel with and without CHUNK (CHUNK+REDUCE for reductions)
and counted masked vector ops in the generated RISC-V code. This compile ran
on this machine; nothing was sent to the board.

## A. Nothing changed (same code, so the ±2% is noise)

- **Inductor RoPE, transpose and SiLU kernels (all 1.00):** the generated code
  is identical. Inductor had already removed the tail mask
  (`xmask = tl.full(True)`) because the sizes divide the block, so there was
  nothing for CHUNK to replace.
- **vLLM RoPE (0.99 / 1.00):** every memory op is an indexed gather or
  scatter (128 masked, before and after). CHUNK doesn't convert those.
- **Liger swiglu, geglu and rope:** masked ops went 64 → 63 or 0 → 0, so
  essentially nothing changed.

## B. Masks removed, no speedup

| Kernel | Speedup | Masked load/store before → after | What's left / overhead |
|---|---|---|---|
| unified_attention | 0.99 | 192 + 64 → 0 | 512 masked gathers on the paged KV cache remain; the dot products and exp dominate the time |
| reduce_segments | 0.96 | 132 loads → 0 | tiny kernel; vsetvli 32 → 254 |
| reshape_and_cache | 0.81 | 16 → 0 | 64 masked scatters/gathers into the cache remain |
| vLLM SiLU | 0.95 | 32 stores → 0 | vsetvli 665 → 1051 |
| Inductor softmax | 0.98 | 8 + 8 → 0 | select 148 → 126 |
| vLLM RMSNorm (slow ones: 0.82, 0.94, 0.97) | — | e.g. 120 + 64 → 0 | vsetvli 10 → 337 |
| Liger rms-norm-bwd, layer-norm-bwd, poly-norm | 0.98–1.02 | 320, 384, 128 → 0 | |
| Liger group-norm, cross-entropy, kl-div | 0.98–1.01 | partly removed (e.g. 768 → 256) | |

The Liger counts are all `v0.t` ops (any instruction using the mask
register), not only loads and stores, because that is what the eval CSV
records.

## What this means for the talk

Removing the masks works on all of these, as the counts show. Where there's
no speedup, one of three things is true:

1. What's left is gathers or scatters, which CHUNK doesn't convert.
2. The kernel is dominated by math.
3. The extra `vsetvli` instructions cancel out the saving, which is worst at
   LMUL=1 with short vectors.

The 2.6–4.1× results come from RMSNorm-style reductions, where the masked
loop body is the main cost.
