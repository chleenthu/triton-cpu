# RVV dot and exp/tanh lowering: TRITON_DOT_ROWLOOP and TRITON_EXP_POLY

They fix two different problems. The dot problem is register spilling from how the lowering is laid out; the exp/tanh problem is that there's no vector math library, so it's a missing function call.

| | `TRITON_DOT_ROWLOOP` (dot) | `TRITON_EXP_POLY` (exp/tanh) |
|---|---|---|
| **Problem** | The generic `vector.contract` lowering is fully unrolled and keeps whole tiles as one vector. That needs far more than the 32 vector registers, so it spills heavily, and every A element is broadcast with `vrgather`. | riscv64 has no vector libm (no SLEEF RVV / libmvec in `MathToVecLib`), so a vector `math.exp` / `math.tanh` becomes one scalar `expf` / `tanhf` call per lane. |
| **Kind of problem** | The vector code exists but has a bad layout: register pressure and data movement. | There is no vector code at all; the hot path is scalar function calls. |
| **What the flag does** | `ConvertDotToRowLoops`: A, B and C go to stack buffers once. Then an `scf.for` over result rows keeps only `<rows>` accumulator rows in registers: `acc[r] += A[m+r, k] * B[k, :]` with `vfmacc.vf` (A as a scalar, B as a vector row). | `ExpandMathExp`: replaces f32 `math.exp` / `math.tanh` with MLIR's polynomial approximations, so the computation stays in vector registers. |
| **Value of the flag** | `=<rows>`: how many accumulator rows to keep per step (the runs used 2). | `=1`: on or off. |
| **Accuracy** | Same arithmetic as before, only reordered (multiply-adds per row), so results stay within rounding. | Polynomial approximation, so results are not bit-identical to libm `expf` / `tanhf`; they agree within a few ulp. |
| **Kernels it helps** | Kernels with `tl.dot`: unified_attention, MoE down-proj / up-proj, attention residuals, mHC. | Kernels with exp/tanh: softmax, SwiGLU / GEGLU (SiLU, GELU), DyT (tanh). |

The largest green bars come from each flag:
- **dot:** MoE down-proj 22× and unified_attention 7×. The spills of the unrolled tiles disappear.
- **exp:** softmax 3.4–5.4× and DyT 4.3×. Thousands of `expf` / `tanhf` calls become a few vector instructions.

Both live in the same file, `third_party/cpu/lib/TritonCPUTransforms/RVVIntrinsicLowering.cpp`, and both came in the same commit (`de7bbc8d8 add Intrinsic and Chunk skip`). Neither has anything to do with tail masks. Since this work is about removing masks, the green bars (and the purple bars, which include these flags) show gains that don't come from mask removal.

## How the row loop and the polynomial approximation work

**1. `TRITON_DOT_ROWLOOP`:** yes, it's an outer-product formulation, but not a whole column times a whole row. Each step takes only RB elements of a column of A (RB = 2 in the runs), as scalars:

```
for m in 0, RB, 2·RB, ... < M:                # block of RB result rows
    acc[r] = C[m+r, :]          for r < RB    # each acc = one full result row, N elements
    for k in 0 .. K-1:                         # unrolled
        b = B[k, :]                            # vle: row k of B, loaded once per k
        for r < RB:
            acc[r] += A[m+r, k] * b            # A element as a scalar → vfmacc.vf
    C[m+r, :] = acc[r]
```

- **Per k:** `A[m..m+RB-1, k]` (RB scalars from column k) times `B[k, :]` (a vector row) is a rank-1 update, an outer product, of the RB×N block of C. Summing over k gives the matrix product.
- **The B row is loaded once and reused** for all RB rows. The A values are scalar operands (`vfmacc.vf`), so the generic lowering's `vrgather` broadcasts disappear.
- **LMUL isn't fixed at 4.** It follows the row width N and the kernel's LMUL cap. For example, N = 64 f32 = 2048 bits is m8. With a cap of 4, LLVM splits that into two m4 operations.
- **Why RB is small:** at m8, RB accumulators plus one B row need (RB + 1) × 8 registers. With RB = 2 that's 24 of the 32, so everything stays in registers and nothing spills. The generic lowering kept whole M×N tiles live and spilled.

**2. Polynomial approximation:** this is MLIR's `math` polynomial approximation, ported from Cephes. A smooth function restricted to a small interval can be matched by a low-degree polynomial with very small error. So the input is first reduced to a small interval, and then a polynomial with precomputed coefficients is evaluated with fused multiply-adds.

**exp(x):**
1. **Clamp:** limit x to about [−87.8, 88.8]. Beyond that range the result is 0 or inf.
2. **Range reduction:** n = round(x / ln2), a = x − n·ln2. Then a is in (−ln2/2, ln2/2) ≈ (−0.35, 0.35), and eˣ = eᵃ · 2ⁿ.
3. **Polynomial:** eᵃ ≈ 1 + a + c₂a² + … + c₆a⁶, evaluated by Horner's rule as a chain of `vfmacc`.
4. **2ⁿ without arithmetic:** build the float's bits directly, `(n + 127) << 23`, then reinterpret them as f32. That's an integer shift (`vsll`).
5. **Result:** p(a) · 2ⁿ. The relative error is under 2⁻²²·⁵, about 1 f32 ulp.

Example, x = 3.0:
- n = round(3 / 0.693) = 4
- a = 3 − 4 × 0.693 = 0.227
- p(a) ≈ 1.2553
- 2⁴ = 16
- 1.2553 × 16 = 20.085, which is e³.

**tanh(x):**
1. **Clamp:** limit x to about [−7.9, 7.9]. Outside that, tanh is ±1 to f32 precision.
2. **Tiny |x|:** return x itself, since tanh(x) ≈ x there.
3. **Otherwise, a rational approximation:** tanh(x) ≈ x · P(x²) / Q(x²). P(x²) is the odd numerator polynomial and Q(x²) the even denominator; both are evaluated with Horner's rule. That costs one vector division.

Every step is a vector instruction (`vfmul`, `vfmacc`, `vfcvt`, `vsll`, `vfdiv`) with no function call. That's why softmax, SwiGLU and DyT speed up so much: thousands of scalar `expf` / `tanhf` calls per kernel become about 15–20 vector instructions per register group.
