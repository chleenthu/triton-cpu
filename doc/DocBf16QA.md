# bf16 flags on riscv64: questions and answers

I checked the pass code and ran a few small LLVM tests (`llc`, current features, no `zvfbfmin`). I did not change any code or doc, and I didn't recompile the whole compiler with the flags off.

**1. Do they affect f16?** No, only bf16.
- Every pattern behind both flags first checks `isBf16` (`ConvertUnsupportedOps.cpp:62-250`, `DecomposeFpConversions.cpp:33, 83`).
- The f16 code you see in `DecomposeFpConversions.cpp:103-200` belongs to the fp8 conversions, which run under `decompose_fp8_conv`.
- f16 is promoted in one place only: `PromoteOpToFp32` under `promote_lib_math_to_fp32` (`:363`), for libm functions such as `exp` and `cos`.
- f16 doesn't need these flags anyway: with `zvfhmin`, LLVM converts f16 natively. In my test, `fptrunc <16 x float> to <16 x half>` became one `vfncvt.f.f.w`.

**2. Both flags false: a trap, or a compile failure?** Most likely neither: it compiles and runs, just slowly.
- **No SIGILL with today's features.** The instructions that would trap, `vfncvtbf16`/`vfwcvtbf16`, are only emitted when `+zvfbfmin` is in the feature list. I confirmed that LLVM emits them only with `+zvfbfmin`. The current list (24 + 5) doesn't have it, so the "would raise SIGILL" comment in `compiler.py` applies only if someone adds `+zvfbfmin`.
- **What LLVM does instead without `zvfbfmin`:**
  - f32 → bf16 `fptrunc`: one call to `__truncsfbf2` per element (16 calls for a 16-wide vector).
  - bf16 → f32 `fpext`: scalar `lhu` + `slli` per element, inserted back into the vector.
  - bf16 arithmetic (e.g. a bf16 `maxnum`): extended to f32 per element, then `__truncsfbf2` per element.
- **Not tested:** the bf16 masked loads and stores that `promote_bf16_to_fp32` normally turns into `i16`. LLVM might scalarize them, or might fail with "Do not know how to scalarize". So compiling is probable but not certain.

**3. Only one flag on?** Not tested; this is from what each pass covers.
- **Only `promote_bf16_to_fp32`:** loads and stores go through `i16` and are fine. But every `extf`/`truncf` reaches LLVM as a bf16 `fpext`/`fptrunc`, so every conversion is scalarized, and each f32 → bf16 one calls `__truncsfbf2`. In your RMSNorm kernel that means 1,024 calls per program for the output store alone.
- **Only `decompose_bf16_conv`:** the conversions stay vectorized as integer shifts. But loads and stores stay bf16-typed vectors, and bf16 `addf`/`mulf` are no longer done in f32, so LLVM handles them per element with `__truncsfbf2`. Inductor kernels upcast to f32 before computing, so they would mostly be hit at the loads and stores. That is the part I'm least sure about.

**4. How `__truncsfbf2` relates to the two passes:** neither pass calls it; they exist to keep it from appearing.
- **What it is:** a runtime-library function (compiler-rt/libgcc) that converts one scalar f32 to bf16, rounding to nearest even.
- **When it appears:** LLVM calls it whenever an f32 → bf16 `fptrunc` reaches the backend and the target has no bf16 convert instruction.
- **How the passes avoid it:**
  - `decompose_bf16_conv` turns each `truncf` into the vector integer sequence (round to nearest even, quiet the NaNs, shift right by 16) before LLVM sees it.
  - `promote_bf16_to_fp32` moves bf16 arithmetic to f32, so the only bf16 conversions left are ones the decomposition handles.
- **It still appears when a bf16 op is in neither list.** The promotion covers only `addf`, `subf`, `mulf`, `sitofp`, `uitofp`, `absf` and the loads and stores, so any other bf16 op goes to LLVM as bf16, and LLVM rounds it back with `__truncsfbf2`. The case in `DocLiger.md` with `REDUCE` was a bf16 `llvm.vector.reduce.fadd`, scalarized into 1,024 × `fadd.s` + `__truncsfbf2`.
- **ReLU²:** most likely the same cause, through a bf16 `maximumf`/`maxnumf` (ReLU is a max), which isn't in the promotion list; I haven't confirmed it. Item 3 would then be fixed by adding that op to the promotion list, so its rounding goes through the vectorized decomposition.

## `+zvfbfmin` on a board without it: SIGILL or not

Mostly right, with two corrections: the signal is SIGILL, not SIGKILL, and not every unpromoted bf16 op crashes.

**1. The board doesn't have these two instructions: correct.**
- `vfwcvtbf16.f.f.v` (bf16 → f32) and `vfncvtbf16.f.f.w` (f32 → bf16) are the only instructions the `zvfbfmin` extension adds.
- I checked the board's ISA string (`/proc/cpuinfo`): `rv64imafdcv_…_zvfh_zvfhmin_…` has `zvfh` and `zvfhmin` (f16) but no `zvfbf*`.
- LLVM's `spacemit-x60` model (`RISCVProcessors.td:854`) doesn't include it either.

So if either instruction runs on the board, the CPU reports an illegal instruction.

**2. The signal is SIGILL, not SIGKILL.**
- **SIGILL** means "illegal instruction". The kernel sends it when the CPU hits an instruction it doesn't implement, and the program dies right there.
- **SIGKILL** is a different signal: it's what the out-of-memory killer or `kill -9` sends.

**3. Unpromoted bf16 crashes only with `+zvfbfmin`, and only for ops that need arithmetic.** Two conditions must both hold:

| | Without `+zvfbfmin` (today) | With `+zvfbfmin` |
|---|---|---|
| bf16 op that needs arithmetic or a conversion (`maxnum`, `cmpf`, `divf`, `fpext`/`fptrunc`, a reduction…) and isn't promoted | element by element + `__truncsfbf2`: **slow, correct** | `vfwcvtbf16` → f32 op → `vfncvtbf16`: **SIGILL** |
| bf16 op that only moves bits (load, store, gather, shuffle, `select`, `fabs`/`neg` as bit operations) | element by element: **slow, correct** | plain V instructions (`vle16`, `vluxei`, `vand`…): **fast, correct** |

- **Today nothing can crash.** LLVM is told the CPU has no `zvfbfmin`, so it never emits these two instructions. An unpromoted bf16 op is only slow (that was ReLU²).
- **With `+zvfbfmin`, only arithmetic or conversions crash.** The transpose kernels moved bf16 data around without arithmetic, so they had 0 bf16 instructions and became faster. ReLU² before the `maxnumf` fix would have crashed.

In short, `+zvfbfmin` turns "slow" into "fast" for data movement, and into "crash" for any uncovered bf16 arithmetic.
