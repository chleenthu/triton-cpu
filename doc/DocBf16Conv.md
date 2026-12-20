# bf16 flags on riscv64: `promote_bf16_to_fp32` and `decompose_bf16_conv`

The other one is **`decompose_bf16_conv`**. In your tree both flags are on for riscv64: `backend/compiler.py:269` and `:284`. The snippet you pasted is the older x86-only version, where both would be off on riscv64.

## 1. `promote_bf16_to_fp32` → `ConvertUnsupportedOps`

The name is broader than what it does on your kernels. It adds two kinds of patterns (`ConvertUnsupportedOps.cpp:396-409`):

- **bf16 memory ops are done on `i16`.** This covers `vector.maskedload`/`maskedstore`, `transfer_read`/`write` and `memref.load`/`store`. The memref becomes `memref<…xi16>`, the value is loaded as `i16`, and an `arith.bitcast` turns it back into bf16. The bits are the same; only the type changes, because RVV without `zvfbfmin` can't hold a bf16 vector in a legal type.
- **bf16 arithmetic is done in f32.** This covers `addf`/`subf`/`mulf`, `sitofp`/`uitofp` and `absf`: each operand is extended to f32, the op runs in f32, and the result is truncated back to bf16.

In your kernel only the memory part fires. Inductor already upcasts to f32 (`.to(tl.float32)`), so `addf`/`mulf` are f32 from the start. In `before.tttcir`:
```mlir
%tmp0_16 = triton_cpu.ptr_to_memref %tmp0_15 : <bf16> -> memref<1024xi16>
%tmp0_21 = vector.maskedload %tmp0_16[...] ... into vector<1024xi16>
%tmp0_22 = arith.bitcast %tmp0_21 : vector<1024xi16> to vector<1024xbf16>
...
%15 = arith.bitcast %14 : vector<1024xbf16> to vector<1024xi16>
vector.maskedstore %13[...], %tmp0_20, %15 : memref<1024xi16>, ...
```

## 2. `decompose_bf16_conv` → `DecomposeFpConversions`

This one turns bf16 ↔ f32 conversions into integer ops (`DecomposeFpConversions.cpp:553-555`). The native RVV instructions `vfwcvtbf16`/`vfncvtbf16` need `zvfbfmin`, which the X60 doesn't have: they would raise SIGILL.

- **bf16 → f32 (`extf`):** zero-extend to `i32` and shift left by 16. This is exact. Lines 45-48:
  ```mlir
  %tmp0_25 = arith.extui %tmp0_24 : vector<1x1024xi16> to vector<1x1024xi32>
  %tmp0_26 = arith.shli %tmp0_25, %cst_5      // 16
  %tmp0_27 = arith.bitcast %tmp0_26 : ... to vector<1x1024xf32>
  ```
- **f32 → bf16 (`truncf`):** round to nearest even, quiet the NaNs, then shift right by 16. Lines 98-110:
  ```mlir
  %1 = arith.shrui %0, 16 ; %2 = arith.andi %1, 1       // LSB of the result
  %4 = arith.addi %0, (%2 + 0x7fff)                     // rounding
  %6 = arith.cmpi ugt, (%0 & 0x7fffffff), 0x7f800000    // is NaN
  %8 = arith.select %6, (%0 | 0x400000), %4             // NaN → quiet NaN
  %10 = arith.trunci (%8 >> 16) : ... to vector<1x1024xi16>
  ```
  This sequence is where my `TRITON_CONTIG_RUNS` fold applies. When the input of `truncf` is an `extf` from bf16 (a pure round trip), the whole sequence is replaced by the original bf16 value. In this kernel the input is a real f32 result (`tmp21`), so the fold doesn't fire.
