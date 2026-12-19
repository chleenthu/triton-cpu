# Liger-Kernel forward kernels on RISC-V

Results: CHUNK+REDUCE speedup over baseline, with both builds at the baseline's best LMUL. Ranges are min–max across models.

| Kernel | Coverage | Speedup |
|---|---|---|
| RMSNorm | 14 models | 1.21× (1.03–1.32) |
| q/k RMSNorm | 5 models | 1.18× (1.08–1.33) |
| PolyNorm | standalone op | 1.22× |
| Attention residuals | standalone op | 1.21× |
| Softmax / sparsemax | standalone ops | 1.04× / 1.03× |
| MoE up-proj + SwiGLU | Granite-3.1-3B-A800M | 1.04× |
| SwiGLU | 12 models | 1.00× (0.94–1.05) |
| GEGLU | 2 models | 1.01× |
| RoPE | 14 models | 1.00× (0.96–1.04) |
| DyT | standalone op | 1.00× |
| MoE down-proj / routing | Granite-3.1-3B-A800M | about 1.00× |
| Fused add + RMSNorm | standalone op | 0.91× |
| LayerNorm | standalone op | 0.96× |
| ReLU² | Nemotron | 0.96× |
| mHC hyper-connections | 3 kernels | 1.00× overall: pre 1.21×, post-residual 0.78× |

The mHC post-residual kernel at 0.78× is the largest loss.

Not on the figure:

- OLMoE-1B-7B: the board hung on this model, so it's out. Granite-3.1-3B-A800M is the only MoE row.
- mHC matmul+norm kernel: it didn't finish compiling within 40 minutes in either build.
- MoE router histogram: it can't run on the board because of the missing atomic-add symbol.
- MoE router prefix-sum: it takes 0.03 ms, below the 0.1 ms cutoff.

## Why the current numbers look the way they do

- RMSNorm and PolyNorm reach 1.2× because masks are a real share of their small loop.
- SwiGLU, GEGLU and RoPE stay at about 1.0× because spills and scalar `exp` dominate; the mask code is a few percent.
- Fused add+RMSNorm, LayerNorm and mHC post-residual get slower: CHUNK+REDUCE adds `vsetvli`s (4% of samples vs 1%) to code that is already spill-bound.

## What would get to 1.2–1.4×

In order of expected payoff:

1. Strip-mine big blocks into a loop. Extend the CHUNK pass so a large elementwise block becomes an `scf.for` over LMUL-sized chunks (load a chunk, compute, store), not unrolled chunks. That removes the spills and the code bloat. It fits the CHUNK pass, since it already splits vectors into chunks with their own `vl`, and it would help almost every row.
2. Vectorize `exp`/`tanh` on RISC-V. Either run MLIR's math polynomial-approximation patterns for riscv64, or enable SLEEF's RVV functions in `MathToVecLib`. The first is the smaller change.
3. Vectorize f32→bf16 rounding where `__truncsfbf2` still appears (ReLU²).
4. Don't add `vsetvli`s where they don't pay (fused add+RMSNorm, LayerNorm, mHC post-residual), e.g. skip CHUNK when there's no tail.

Start with #2: it's a small, contained change, and SwiGLU alone (12 models, the slowest decoder kernel) gives a fast yes/no. #1 is the big win but a larger compiler change.

Status of #2: `TRITON_EXP_POLY=1` (`ExpandMathExp` in `RVVIntrinsicLowering.cpp`) expands both `math.exp` and `math.tanh` into MLIR's polynomial approximations; with it, SwiGLU, GEGLU and DyT compile with no `expf`/`tanhf` calls.
