# Tail-mask talk material (Andes monthly / internal EuroLLVM review)

Slide-ready content for the two meetings. The formal part is in
`DocTailMaskDataflow.md`; the numbers come from `scripts/tailmask_eval.py`
(`scripts/tailmask_eval_static.csv`, `scripts/tailmask_eval_board.csv`).

## 1. One-slide problem statement

Triton guards every block access with a mask. On RVV a mask lives in `v0`:
it is produced by `vmslt`/`vmand`, moved into `v0`, and every guarded op is
`... v0.t`. Most of these masks are **tails**: lane `i` on iff `i < B`. A
tail needs no mask at all, only `vl = B`.

> Given an i1 mask tensor, decide statically whether it is a box
> `m[i] = AND_d (i_d < B_d)` and compute the scalar bounds `B_d`; then
> generate `vl`-controlled code instead of `v0`-masked code.

## 2. Data-flow formulation (the professor's request)

Two analyses (details and all equations: `DocTailMaskDataflow.md`):

1. **Forward, sparse (SSA) analysis** over two flat lattices:
   index tensors `Splat(s) | Range(a, s, st, div) | RangeMod | ⊥` and masks
   `Box(B_0..B_{n-1}) | ⊥`, where `B_d` are symbolic scalar expressions.
   - `cmpi slt(Range(a,s,st,div), Splat(n))  =  Box(.., B_a = div*(n-s) - st, ..)`
   - `andi = per-axis min`, `ori = per-axis max if the boxes differ in one axis`
   - `scf.if`: **gated join** `B_d = c ? T_d : E_d` (a classical join would
     give ⊥)
   - loops: **optimistic fixed point** over carried bounds (fresh symbols,
     drop the candidates that fail, repeat)
2. **Backward analysis** (lanes a value can still expose):
   `D(v) = U_uses g_u(D(u))`; a masked load whose `D ⊆ [0, L)` needs no
   pass-through, so it becomes `vp.load` with a poison pass-through and the
   `vmerge` disappears.

Why a new domain: interval analysis (MLIR IntegerRangeAnalysis) bounds the
values of `offs` but cannot state the relation "lane i is on iff i < B". The
box domain keeps exactly that one relation, at the cost of a flat lattice.

## 3. Link to the CGO paper (Spindle, cgo27-paper322)

Spindle takes a **fixed sparsity mask** and decomposes its support
`Ω = ⊎ Ω_ω` into block / vector / N:M / element components, picking each
component's representation with a **measured, backend-specific cost model**
(SparCompass), then lowering through MLIR.

The same framing fits our work:

| Spindle | Tail-mask work |
|---|---|
| support Ω of a pruning mask (data, known at compile time) | enabled lanes of a Triton mask (symbolic, known only at run time) |
| components: block, vector, N:M, element | components: box (one `vl`), bands (a few `vl`s, GQA causal), residual (`v0` mask) |
| coarse-to-fine extraction, residual updated | `Box` first, then `Bands`, else keep the `v0` mask |
| SparCompass: measured cost picks per component | **missing today**: MINE / CHUNK / LANE / masked is chosen by an env var for the whole kernel |
| Fig. 5 pattern distribution across models | our pattern coverage table (section 4) |
| ablation table of planning components | our flags MINE / LANE / CHUNK / REDUCE / poison as an ablation |

The data below shows why the cost-model step matters: removing the mask is
not always faster (more `vsetvli`, row loops).

## 4. Experiments

Setup: `TRITON_RISCV_LMUL=8`, riscv64 cross-compile, SpacemiT K1 (8 cores,
VLEN 256). `base` = no flag (masked code), `mine` = `TRITON_VSETVL_MINE=1`.
The suite is every `python/tutorials/cpu/rvv_*_elf.py` launch: Triton
tutorials, Liger kernels, vLLM GQA attention, mask micro-tests.

### 4.1 Pattern coverage (static)

69 kernel launches; 51 contain `v0`-masked instructions without the pass.

| result with the pass | launches |
|---|---|
| all `v0`-masked instructions removed | 34 |
| some removed | 8 (dropout, layer-norm, persistent matmul, GQA attention, group-norm fwd, sparsemax fwd/bwd, mask-reduce2d) |
| none removed | 9 (blocked matmul, attention fwd, gemv-bf16, Gluon causal mask, cumsum, Gluon memcpy-2d, mask-to-vector, reduce2d, tril) |

Over the whole suite: `v0.t` instructions 2817 → 1645 (−42%),
mask-producing instructions (`vms*`, `vmand`...) 971 → 340 (−65%),
writes to `v0` 3599 → 2575 (−28%), total instructions 289504 → 279530 (−3.4%).

Not covered, and why (from the data-flow view, they are `⊥` in the `Box`
lattice):
- per-row bounds (causal `col <= row`, `tril`): one band per row;
- bit-test masks (Gluon causal `(mask & (1 << i)) == 0`): not a compare of a
  range against a bound;
- masks in matmul / attention inner loops that the vector dialect lowering
  already handled differently (blocked matmul, attention-fwd).

### 4.2 Code size: where it gets worse

14 of 69 launches grow, e.g. `reduce` 918 → 1472, `liger-group-norm-bwd`
1057 → 1527, `liger-poly-norm-bwd` 3020 → 3736, `liger-layer-norm-fwd`
979 → 1143. The `vl`-controlled form adds `vsetvli` and per-row loops for 2-D
boxes. This is the argument for a cost model (section 3) instead of one global
switch.

### 4.3 Board time

`scripts/tailmask_eval_board.csv`: 45 launches whose code changes, median of
5 rounds × 100 iterations, OpenMP 8 threads, `base` vs `mine`; the output is
checked against torch on every run.

- **Geomean 0.97×** (`base` time / `mine` time). 12 launches are faster by
  more than 5%, 14 are slower by more than 5%, and the rest are within ±5%.
- **Best:** vector-add 1.41×, Gluon memcpy-2d 1.32×, histogram (tail)
  1.29×, liger relu² fwd 1.25×, liger cross-entropy 1.17×, mask3d 1.13×,
  geglu fwd 1.09×, group-norm fwd 1.08×, poly-norm fwd 1.08×.
- **Worst:** tutorial softmax 0.32× (1.09 → 3.41 ms) and mask2d 0.71× (neither reproduced, see below), liger
  layer-norm fwd 0.76×, liger softmax bwd 0.80×, reduce 0.81×.
- **Correctness:** every launch gives the same result with and without the
  pass. Liger cross-entropy, geglu bwd and swiglu bwd fail the check in
  **both** configurations, so that failure predates the pass (tolerance or
  reference issue, still to look at).
- Many launches run in about 0.03 ms, where launch and OpenMP overhead
  dominate. Their ±5% is noise, not signal.

**The board is noisy, and these single sweeps are not enough.** A second
run of 11 of these kernels two hours later
(`scripts/tailmask_eval_chunk.csv`) moved two of the extremes completely:

| launch | sweep 1 (base/mine) | sweep 2 (base/mine) | sweep 2 CHUNK |
|---|---|---|---|
| tutorial softmax | 0.32× | **1.13×** | 0.83× |
| mask2d | 0.71× | **1.70×** | 1.08× |
| vector-add | 1.41× | 1.39× | 1.36× |
| histogram (tail) | 1.29× | 0.98× | 0.60× |
| liger rms-norm fwd | 1.05× | 1.13× | **1.50×** |
| liger layer-norm fwd | 0.76× | 0.86× | 0.94× |
| reduce | 0.81× | 1.12× | 1.15× |

The board's load average is about 3.4 with nothing of ours running (shared
machine, other users logged in), and 8-thread runs of 0.03–1 ms kernels
pick that up. Only vector-add is stable across both sweeps. Before EuroLLVM
the timing needs: 1 thread (`OMP_NUM_THREADS=1`), many more rounds, the
board otherwise idle, and confidence intervals, or a cycle counter (`rdcycle`)
instead of wall-clock time.

The static counts in 4.1 do not have this problem; lead with them.

The asm does show one real cost: for a `vector<1024xf32>` row (16 register
groups at LMUL=8, VLEN=256), MINE strip-mines the load with a `vsetvli` loop
through a stack temporary, then reloads it in m8 pieces with `vs8r.v`
spills. CHUNK keeps the pieces in registers.

### 4.4 Qwen2.5-0.5B RMSNorm (real Inductor kernels, hidden 896 in a 1024 block)

`scripts/qwen_rv_run.py`, the captured prefill launch, single thread, mean of
10 iterations, the output checked against x86 (max error 0 in every
configuration). One run each, so treat this as indicative:

| kernel | base ms | MINE ms | CHUNK ms | CHUNK speedup |
|---|---|---|---|---|
| `rsqrt_0` | 1.189 | 1.540 | 1.256 | 0.95× |
| `rsqrt_3` | 1.948 | 2.288 | 1.630 | 1.20× |
| `rsqrt_5` | 2.725 | 3.312 | 2.282 | 1.19× |
| `rsqrt_6` | 3.969 | 4.541 | 3.370 | 1.18× |
| `rsqrt_7` | 1.648 | 1.972 | 1.500 | 1.10× |
| `rsqrt_8` | 2.985 | 2.964 | 1.989 | 1.50× |
| `rsqrt_9` | 3.640 | 4.009 | 2.906 | 1.25× |
| `rsqrt_10` | 4.841 | 5.594 | 3.757 | 1.29× |

MINE is slower on 7 of 8 kernels (the stack-temporary lowering for a
1024-wide row), and CHUNK is faster on 7 of 8. SiLU-mul: 8183 ms (base) vs
7691 ms (MINE). The same mask therefore wants a different lowering depending
on the row width.

This is the strongest argument for the cost-model step: the right lowering
depends on block width vs register-group size (`BLOCK_SIZE × elem bits` vs
`VLEN × LMUL`), on whether the access is in a loop, and on how many rows a
2-D box has. A per-access choice between masked / MINE / CHUNK / LANE is the
analogue of Spindle's SparCompass.

## 5. What is still missing (say it before they ask)

1. A cost model choosing masked vs `vl` per access (Spindle's SparCompass
   step), from the board data.
2. Per-row / triangular masks (causal, tril): extend `Bands` to one band per
   row = a `vl` that changes per row, `vl_r = min(r + 1, N)`.
3. Bit-test masks: a rule for `(C & (1 << i)) != 0` with `C = 2^k - 1`
   (prefix of length k), and `(-1 << k) & (1 << i) == 0`.
4. End-to-end: Qwen2.5-0.5B kernels on the board with the pass on/off
   (`scripts/qwen_rv_run.py`), especially RMSNorm with hidden 896 in a 1024
   block, where every row has a 128-lane tail.
