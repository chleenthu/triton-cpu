# Environment Flags

Environment variables added in this fork on top of upstream triton-cpu. Unset means off unless a default is given.

## Compiler and code generation

### Target and LLVM settings

| Flag | Where it's read | What it does |
|---|---|---|
| `TRITON_CPU_TARGET` | `llvm.cc`, `backend/build.py`, `GetEnv.h` | `native` compiles for the build machine. Otherwise the target is riscv64 (`generic-rv64`, `+m,+f,+d,+v,+zvfhmin,+zvfbfmin`). |
| `TRITON_RISCV_LMUL` | `llvm.cc` | Vector register group size LMUL: 1, 2, 4 or 8. Default 1 (about 19% faster than 8 on unified-attention). |
| `TRITON_RISCV_LLVM_ARGS` | `llvm.cc` | Extra LLVM options separated by spaces. `-debug` / `-debug-only` only apply during code generation. |
| `TRITON_VSETVL_STATS` | `MemoryOpToLLVM.cpp` | Prints how many masked loads/stores reach that lowering step. |
| `TRITON_RISCV_FEATURES` | `llvm.cc`, `GetEnv.h` | Replaces the riscv64 target feature list `kRISCV64Features` (comma-separated, e.g. `+m,+f,+d,+v`). Unset: the built-in list. |

### Code generation options

| Flag | Where it's read | What it does |
|---|---|---|
| `TRITON_VSETVL_MINE` | `compiler.py`, `MemoryOpToLLVM.cpp` | Tail-masked loads/stores go through a stack slot with a `vsetvli` loop. |
| `TRITON_VSETVL_CHUNK` | `compiler.py`, `MemoryOpToLLVM.cpp` | Tail-masked loads/stores are split into chunks of one 8-register group each, one `vsetvli` per chunk, kept in registers. Prints `!TRITON_VSETVL_CHUNK is set`. |
| `TRITON_VSETVL_LANE` | `compiler.py`, `MemoryOpToLLVM.cpp` | Tail-masked loads/stores become `vp.load` / `vp.store`. |
| `TRITON_VSETVL_REDUCE` | `compiler.py` | Masked reductions use `vp.reduce` (pass option `use-masked-reduction`). |
| `TRITON_SINK_LOADS` | `OptimizeMasks.cpp` | Moves loads and other ops down to just before their first use. |
| `TRITON_FLIP_TO_SHUFFLE` | `compiler.py` | `=1` lowers flips with a shuffle. Off by default. |
| `TRITON_DOT_ROWLOOP` | `compiler.py` | `=<rows>` (riscv64): dots become an `scf.for` over result rows through stack buffers (`vle` B row, scalar A, `vfmacc.vf`), `<rows>` accumulator rows per step, instead of the unrolled `vector.contract`. |
| `TRITON_EXP_POLY` | `compiler.py` | `=1` (riscv64): f32 vector `math.exp` and `math.tanh` become MLIR's polynomial approximations instead of one `expf` / `tanhf` call per element. |
| `TRITON_CONTIG_RUNS` | `ConvertMemoryOps.cpp`, `DecomposeFpConversions.cpp` | A load/store contiguous only in runs shorter than the row (e.g. `% 64` in a 512-wide block) becomes one vector load/store per run instead of a gather/scatter; bf16 runs move as `i16`; a bf16 → f32 → bf16 round trip returns the bf16 value. |

Any of `TRITON_VSETVL_MINE`, `_CHUNK`, `_LANE` or `_REDUCE` also turns on the tail-mask → EVL rewrite (`add_tail_mask_to_evl`).

## Building and running on the riscv64 board

Read in `backend/riscv.py` and `backend/build.py`.

| Flag | Default | What it does |
|---|---|---|
| `TRITON_RISCV_TOOLCHAIN` | `~/toolchain` | Cross toolchain root. |
| `TRITON_RISCV_SYSROOT` | `<toolchain>/sysroot` | Sysroot for cross linking. |
| `TRITON_RISCV_MARCH` | `rv64gcv` | `-march` for the cross compiler. |
| `TRITON_RISCV_MABI` | `lp64d` | `-mabi` for the cross compiler. |
| `TRITON_RISCV_HOST` | none | Board host, used when `--host` isn't given. |
| `TRITON_RISCV_BOARD_LOCK` | none | Lock file on the board, held during a run. |
| `TRITON_BENCH_ITERS` / `TRITON_BENCH_WARMUP` | | Iteration and warm-up counts, read by the generated benchmark program on the board. |

## Scripts only

Read only by scripts under `scripts/` and `python/tutorials/cpu/`: `TRITON_ATTN`, `TRITON_RISCV_LMUL_MAP` (JSON file of per-kernel, per-build LMULs for `scripts/benchmark/tailmask_eval.py`), `QWEN_RV_DIR`, `UA_CAPTURE_DIR`, `DTYPE`, `PREPACKED`, `CACHE_PADDING`, `USE_BLOCK_POINTERS`.

## LLVM options (`~/llvm-project`)

Command-line options added by the `~/llvm-project` commits. They are `cl::opt`s, not environment variables: pass them to `llc`, or to triton-cpu through `TRITON_RISCV_LLVM_ARGS` (for example `TRITON_RISCV_LLVM_ARGS="-custom-sink -custom-remat"`). All are hidden (`--help-hidden`).

| Option | Default | Where | What it does |
|---|---|---|---|
| `-riscv-v-fixed-length-vector-lmul-max=<1/2/4/8>` | 8 | `RISCVSubtarget.cpp` | Maximum LMUL for fixed-length vectors; larger vectors are split. Other values are a fatal error. triton-cpu sets it from `TRITON_RISCV_LMUL` (`llvm.cc`). |
| `-custom-copy` | off | `ExpandPseudos.cpp` | A `COPY` of a vector splat (`vmv.v.i 0` / `vmv.v.x`) becomes the splat written directly to the `COPY` destination. |
| `-custom-sink` | off | `ExpandPseudos.cpp` | In every block, without measuring pressure, moves defs down to just before their first use: splats (`vmv.v.i` whose passthru is itself), `vmsle.vi` compares, and `vle32` / whole-register loads together with their mask `COPY` and passthru splat. |
| `-custom-affine` | off | `ExpandPseudos.cpp` | A bound check `(vid.v + s1 + ... + sk) < n` becomes `vid.v < (n - s1 - ... - sk)`, with the offsets subtracted from `n` in scalar registers, so the `vadd.vx` / disjoint `vor.vx` chain before the `vmslt.vx` goes away. |
| `-custom-remat` | off | `ExpandPseudos.cpp` | Redundant masked reloads become full loads, and whole-register loads are reloaded before distant uses (a use at least 6 instructions after the previous one, after at least 2 uses). |
| `-custom-reverse` | off | `ExpandPseudos.cpp` | Reverse rematerialization: with the timing of `-custom-remat`, recomputes the value before the distant use by inverting one of its earlier uses, or by replaying its def chain from a value still live there. Implies `-custom-remat`. Reversible ops: `DocVectorTable.md`. |
| `-custom-pressure` | **on** | `RISCVRegisterPressure.cpp` | Only in loop blocks of more than 20 instructions: finds the first range where vector register pressure exceeds 32, takes the live vector register untouched longest there, and if a vector load defines it, inserts a second load of it before its use in that range (a reload; the code that moved the load is commented out). Turn off with `-custom-pressure=false`. |

Both passes (`ExpandPseudos`, `RISCVRegisterPressure`) run before the machine scheduler (`RISCVPassConfig::addOptimizedRegAlloc`), so they only run when the register allocator is optimized (`-O1` and up).
