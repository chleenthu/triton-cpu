# Tail-mask detection as data-flow equations

This writes the two analyses of the tail-mask work as data-flow problems, the
way a compiler textbook states them: a lattice, a transfer function per op, a
join at control-flow merges, and the fixed point that is computed. It matches
what the code does today:

- `AnalyzeTailMasks.cpp` (TTIR): a **forward** problem that computes, for
  every i1 mask tensor, whether it is a box and its per-axis bounds.
- `TailMaskToEVL.cpp` (TTCIR/vector): a **backward** problem that computes
  which lanes of a loaded vector the program can still observe (decides the
  poison pass-through).

Notation: a mask `m : tensor<s_0 x ... x s_{n-1} x i1>`, lane index
`i = (i_0, ..., i_{n-1})`, `clamp_d(x) = min(max(x, 0), s_d)`.

## 1. The property

A mask is a **tail (box) mask** if there are scalars `B_0, ..., B_{n-1}` with

    m[i] = AND_d ( i_d < B_d )        for every lane i.            (1)

`B_d` is a scalar expression, not a constant: it can depend on
`tl.program_id`, kernel arguments, loop induction variables and branch
conditions. On RVV a 1-D box is exactly `vl = clamp(B_0)`; an n-D box is one
`vl` per row (innermost axis) plus a row count.

### Relation to the class tables in `notes/DocFlowEquation.md`

The slide tables (U/A/V for i32, B/SB/MB/D for i1) are the **class
abstraction** of the lattices below: they say *which shape* a result has,
not its bound. Projecting each element onto its class:

| this doc | class table |
|---|---|
| `Splat(s)` | U |
| `Range(a, s, st, 1)` | A (stride 1) |
| `Range(.., div > 1)`, `RangeMod` | V (the analysable part of V) |
| `Box(B)` | B |
| one band `[lo, hi)`, `lo > 0` | SB |
| `Bands` (union) | MB |
| `⊥` | D, or V that is not analysable |

The class tables are the transfer functions over that abstraction, checked
on RVV (`flow_andor`, `flow_arith`, `flow_cmp`). What a data-flow
formulation needs on top of them, and what this doc adds:

1. **Values, not only classes:** the bound `B_d` each B carries, which is
   what codegen needs (`vl = B`). Equations (2) to (5) give them.
2. **Merges:** the tables only cover straight-line ops. Section 3 gives the
   join at `scf.if` (6) and the loop fixed point (7).
3. **Direction and solution:** forward and sparse, computed on demand from
   the mask uses. Plus the backward lane problem (section 4).

Where the code is narrower than the class table (it returns `⊥` where the
table allows a class):
- `cmpi` with U on the left and A on the right is SB in the table. The code
  handles `sgt`/`sge` with the range on the right, which gives B, and an
  SB is `⊥` unless it reaches the `Bands` path.
- i1-vs-i1 compares (B, B → SB/MB): the code only matches the
  `select(c, 1, 0) != 0` re-test of a condition.
- OR in 2-D is a box only when one box contains the other, or the boxes
  differ in one axis. That is exactly rule (5), and matches the measured 41%
  L-shape note.

## 2. Domains (lattices)

Both are flat lattices over symbolic descriptions, like constant propagation,
with `⊤` = not yet computed and `⊥` = "not of this form" (NAC).

**Scalar expressions** `E` (the content of the lattice elements):

    e ::= c | x | e + e | e - e | c * e | min(e, e) | max(e, e)
        | (p ? e : e)                  p an i1 scalar (scf.if condition, i1 splat)
        | [e >= 1] * c                 (broadcast of a size-1 axis)

`x` is any i32 SSA scalar (kernel argument, `program_id`, loop IV, carried
bound).

**Index tensors** (i32 tensors), lattice `I`:

    ⊤
    Splat(s)                       every lane = s
    Range(a, s, st, div)           lane i = s + (st + i_a) / div      st >= 0, div >= 1
    RangeMod(a, s, st, C)          lane i = s + (st + i_a) % C        (wrapping remainder)
    ⊥

**Masks** (i1 tensors), lattice `M`:

    ⊤
    Box(B_0, ..., B_{n-1})         B_d in E, meaning (1)
    ⊥

`γ(Box(B)) = { i : 0 <= i_d < clamp_d(B_d) for all d }` is the set of
enabled lanes. `Box` elements are ordered by `provablyLE` (per-axis
`clamp(B_d) <= clamp(B'_d)`, proven syntactically: same base with constant
offsets, `min`/`max` rules, both arms of a select).

## 3. Forward equations (AnalyzeTailMasks)

For each SSA value `v = op(u_1, ..., u_k)`:

    OUT(v) = f_op( OUT(u_1), ..., OUT(u_k) )

### Index transfer functions `f : I^k -> I`

| op | equation |
|---|---|
| `tt.make_range [0, N)` | `Range(0, 0, 0, 1)` |
| `tt.splat x` | `Splat(expr(x))` |
| `arith.constant` (splat c) | `Splat(c)` |
| `addi(Range(a,s,..), Splat(t))` | `Range(a, s + t, ..)` (commutative) |
| `subi(Range(a,s,..), Splat(t))` | `Range(a, s - t, ..)` |
| `addi/subi(Splat, Splat)` | `Splat(s ± t)` |
| `divsi(Range(a,s,st,div), Splat(C>0))`, const part of s >= 0 | `Range(a, 0, st + s*div, div*C)` |
| `remsi(Range(a,s,st,1), Splat(C>0))`, never wraps (`s + st + s_a <= C`) | identity |
| `remsi(...)`, wraps | `RangeMod(a, s, st, C)` |
| `expand_dims k` / `broadcast` / `trans` | move axis `a` accordingly; a size-1 axis becomes `Splat` |
| `scf.if` result | same shape in both branches: scalar `(c ? s_then : s_else)` |
| anything else | `⊥` |

### Mask transfer functions `f : (I | M)^k -> M`

Compare against a bound (`R = OUT(range side) = Range(a, s, st, div)`,
`N = OUT(bound side) = Splat(n)`, `δ = 1` for `sle`/`sge`, else 0; `sgt`/`sge`
swap the sides):

    cmpi slt/sle(R, N)  =  Box(s_0, ..., B_a, ..., s_{n-1}),
                           B_a = div * (n - s + δ) - st                   (2)

    cmpi slt(RangeMod(a,s,st,C), Splat(n)),  n - s = C*q provable
                        =  Box(..., B_a = [q >= 1] * s_a, ...)             (3)

    cmpi pred(select(c, A, B), Z),  A pred Z  and not (B pred Z)
                        =  OUT(c)                     (tl.where(c,1,0) != 0)

Combining masks:

    andi(Box(L), Box(R))   =  Box( min(L_d, R_d) )                        (4)

    ori(Box(L), Box(R))    =  Box(R)            if L <= R on every axis
                           =  Box(L)            if R <= L on every axis
                           =  Box(L with L_d := max(L_d, R_d))
                                                if L, R differ only in axis d
                           =  ⊥                 otherwise                 (5)

    splat(c : i1)          =  Box((c ? s_0 : 0), s_1, ..., s_{n-1})
    expand_dims k (Box B)  =  Box(B with 1 inserted at k)
    broadcast (Box B)      =  Box(B_d, or [B_d >= 1] * s_d on a size-1 axis)
    trans perm (Box B)     =  Box(B permuted)
    constant (dense i1)    =  Box(run lengths)  if the bits are that box, else ⊥
    triton_cpu.tail_mask b =  Box(b)
    any other op           =  ⊥     (bit tests cmpi eq/ne of an and,
                                     xori/not, compare of two ranges, ...)

Every equation keeps `γ` exact: `γ(f(x)) = f(γ(x))`. That is the soundness
argument: by induction over the SSA def-use order, `OUT(m) = Box(B)` implies
(1).

### Join at control-flow merges

**`scf.if` (gated join).** For a result `r` yielded as `t` / `e`:

    OUT(r) = Box( T_d          if T_d == E_d  (syntactically)
                  (c ? T_d : E_d)  otherwise )                            (6)

A classical join would take the least upper bound of `Box(T)` and `Box(E)`
and lose the bound (`⊥` when `T_d ≠ E_d`). Keeping the branch condition `c`
inside the bound is a **gated φ** (as in Gated SSA): the result is still exact,
and it lowers to one scalar `arith.select` on the bound instead of a select on
the whole i1 vector.

**Loops (`scf.for` / `scf.while` iter_args): a fixed point.** A carried mask
`x` has the equation

    OUT(x_iter) = OUT(x_init)  ⊔  f_body( OUT(x_iter) )                   (7)

which refers to itself. The pass solves it **optimistically** (greatest fixed
point, like SCCP):

1. Assume every carried mask / index tensor is a box (index tensor: the same
   shape it has on entry) whose bounds are **fresh symbols** `β` (new i32
   iter_args).
2. Evaluate the init and the yielded value with the equations above. A
   candidate survives if both are boxes expressible in `β` and visible at the
   loop.
3. Drop the candidates that fail and repeat from 2.

The candidate set only shrinks, so this ends after at most `#candidates`
rounds. The survivors satisfy (7) with `β_init = B(init)` and
`β_next = B(yield)`, so by induction over iterations every iteration's mask is
the box of its carried bounds. The pass then adds the `β` iter_args and
deletes carried masks that are only used by their own update.

### Solving

The problem is sparse (SSA): no per-block IN/OUT sets, one lattice value per
SSA value. The code evaluates it **on demand**, starting from each mask
operand of `tt.load`, `tt.store`, `tt.histogram` and `arith.select`, and
walking back through definitions (depth limit `kMaxDepth`). This computes the
same fixed point as a forward worklist solver restricted to the backward slice
of the masks, and only that slice is ever visited.

### Beyond a box: bands

For a `select` condition that is `⊥` in `M`, the pass tries a second lattice
`Bands`: a union of boxes with lower bounds,
`{ [lo_0, hi_0) x ... x [lo_{n-1}, hi_{n-1}) }`.
Its compare rule handles a column bound that depends on the row only through
`(st + i_row) / div` (the GQA causal mask): rows with the same quotient form
one band. `andi` is pairwise intersection. A per-row bound with `div = 1`
(the plain causal mask `col <= row`) gives one band per row; that case and the
bit-test form of the Gluon causal mask are `⊥` today.

## 4. Backward equations (TailMaskToEVL, poison pass-through)

Question: for a masked load with tail length `L`, can a lane `>= L` of its
result ever be observed? If not, the pass-through value (`other=`) is not
needed and the load becomes `vp.load` with a poison pass-through. Without
the pass-through, the merge is not needed, and with tail-agnostic `vsetvli` no
`vmerge` and no mask in `v0` remain.

Lattice: `D(v)`, the set of observed lanes of `v`, ordered by `⊆`. It is
computed **backward** over uses:

    D(v) = U over uses u of v :  g_u( D(result of u) )                    (8)

| use `u` of `v` | `g_u` |
|---|---|
| `vector.maskedstore v, mask Box(K)` | `[0, K)` |
| masked `vector.reduction` of `v`, mask `Box(K)` | `[0, K)` |
| `vector.extract v[p]`, constant `p` | `{p}` |
| `vector.extract v[iv]`, `iv` of `scf.for lb..ub` (`lb >= 0`, step > 0) | `[lb, ub)` |
| `arith.select %c, v, w` with `%c = Box(K)` (`v` is the true value) | `[0, K)` |
| lane-wise op (elementwise arith, casts) | `D(result)` |
| anything else | all lanes `[0, n)` |

The load is rewritten with a poison pass-through iff

    D(load) ⊆ [0, L)                                                      (9)

proven with `provablyLE(K, L)` / `ub <= L`. The code checks (9) directly
(`tailLanesUnused`): it walks the uses and answers "no" as soon as a use can
observe a lane `>= L` (a cycle answers "yes", which is the greatest fixed
point of (8)).

## 5. Where this sits

| | domain | direction | join | relational? |
|---|---|---|---|---|
| SCCP / constant propagation | constants | forward | `⊔` (flat) | no |
| MLIR IntegerRangeAnalysis | intervals | forward | interval hull | no |
| **AnalyzeTailMasks** | symbolic boxes | forward | gated (6), optimistic loops (7) | yes, one relation: `lane_d < B_d` |
| liveness / demanded bits | lane sets | backward | `∪` | no |
| **TailMaskToEVL** (poison) | lane prefixes | backward | `∪` | no |

The point for the talk: an interval analysis cannot express (1). It bounds the
values of `offs`, but loses the relation between a lane and its value. The box
domain keeps exactly that one relation, which is all RVV's `vl` needs, at the
cost of a flat lattice. Each mask's slice is visited once, and loops take at
most `#candidates` extra rounds.

## 6. Why it has to be a relational domain (link to the CGO'27 #951 reading)

> The paper is a CGO'27 submission under review. Use it to shape the argument
> and the vocabulary, but **do not cite or quote it** in the Andes slides or
> the EuroLLVM submission. Cite the published work it builds on instead:
> trace partitioning (Rival & Mauborgne, TOPLAS 2007), octagons (Miné 2006),
> Gated SSA (Tu & Padua 1995), SCCP (Wegman & Zadeck 1991).

### 6.1 The textbook form, for one slide

Sparse forward problem over SSA, one lattice value per SSA value:

    OUT(v)  = f_op( OUT(u_1), ..., OUT(u_k) )             v = op(u_1..u_k)
    OUT(r)  = Box( c ? T_d : E_d )                        r = scf.if c yield T / E   (gated φ, (6))
    OUT(x)  = OUT(x_init) ⊓ f_body( OUT(x) )              x = loop iter_arg          (greatest fixed point, (7))
    tail(m) ⇔ OUT(m) = Box(B_0, ..., B_{n-1}) ≠ ⊥

Lattices: `I = {⊤} ∪ {Splat(e), Range(a,s,st,div), RangeMod(...)} ∪ {⊥}` for i32
tensors, `M = {⊤} ∪ {Box(B)} ∪ {⊥}` for i1 tensors. Both are flat (height 3).
Solved on demand from the mask operands of `tt.load` / `tt.store` /
`arith.select` / `tt.histogram`. Cost is linear in the backward slice of the
masks, plus at most `#candidates` rounds per loop.

### 6.2 What a non-relational analysis gets on a tail mask

    offs = pid * 1024 + arange(0, 1024)      mask = offs < N

MLIR `IntegerRangeAnalysis` keeps one interval per SSA value. With `pid` and
`N` unknown it gets `offs ∈ [0, INT_MAX]` (lane-wise union), `N ∈ [INT_MIN,
INT_MAX]`, and `mask ∈ [0, 1]`. That is correct and useless: "every lane may
be on or off". The fact we need is a **relation between the lane index and a
value**:

    mask[i] ⇔ i < N - pid*1024        (one relation per axis: i_d < B_d)

The paper's thesis is the general version of this: per-value (non-relational)
domains are what production compilers ship, and they destroy every relation
at a merge or a boundary. Full relational domains (octagons `O(n²)`,
polyhedra exponential) are too expensive. The box lattice is the middle
point: it keeps **exactly one** relation per axis, between the lane index and
a symbolic scalar `B_d`, and no others. So it costs the same as constant
propagation (flat lattice, one value per SSA value) but holds the one fact
RVV codegen needs (`vl = clamp(B_d)`).

| paper's term | our analysis |
|---|---|
| correlation lost at a merge (`f(x ⊔ y) ⊐ f(x) ⊔ f(y)`) | joining `Box(T)` and `Box(E)` at an `scf.if` with a plain join gives `⊥` when `T ≠ E` |
| condition partitioning on the `k` shared conditions (the "certificate") | gated φ (6): keep the branch condition `c` inside the bound, `B = c ? T : E`. This is partitioning with `k = 1` per merge, and it needs no extra solver runs (the partition is kept symbolically as a scalar `select`) |
| cap `K` on the partitions so the cost stays linear | nested `scf.if` nest the `select`s; the depth limit `kMaxDepth` is our cap, and past it the result is `⊥` (sound, just not optimized) |
| mask-as-data after lowering (`cmpi` feeding `select`) | the same: Triton masks are i1 tensors built from `cmpi`, so the "box" fact has to be recovered from data, not read from an iteration domain |

### 6.3 The launch boundary, and why we do not need to cross it

Prop. 8.1 of the paper: a fact that is a relation between kernel arguments
established by the host (e.g. `N % BLOCK == 0`) cannot be proven by any sound
analysis that sees only the kernel. Applied to us: **no kernel-local analysis
can prove a tail mask is all-true** (and delete it), because the same kernel
binary is launched with `N` that are and are not multiples of `BLOCK`.

That is the reason the rewrite does not try to fold the mask. It changes only
its **representation**: the i1 vector becomes the scalar `B`, and `vl =
clamp(B)` is computed at run time. That is correct for every caller, so the
proposition does not apply. All the analysis needs is the *shape* (box), not
the *value* (all-true), and the shape is decided by the kernel alone.

Where Triton already transports a fact across the boundary (a certificate in
the paper's sense), we get the folded case for free:
- `tt.divisibility = 16` on pointer and integer arguments (in Inductor's
  `triton_meta['configs']`), and the specialization of arguments equal to 1;
- constexpr sizes: Inductor's `r0_numel = 896` is a constant in the kernel
  body, so the column bound is the constant 896, not an argument.

### 6.4 Worked example: Qwen2.5-0.5B RMSNorm (Inductor, `rsqrt_7`)

    xindex  = pid*XBLOCK + arange(0, XBLOCK)[:, None]     Range(0, pid*XBLOCK, 0, 1)
    xmask   = xindex < xnumel                             Box(xnumel - pid*XBLOCK, *)
    r0_index= arange(0, 1024)[None, :]                    Range(1, 0, 0, 1)
    r0_mask = r0_index < 896                              Box(*, 896)
    mask    = r0_mask & xmask                             Box(xnumel - pid*XBLOCK, 896)        by (4)
    sum     = tl.sum(where(mask, x*x, 0), 1)              masked reduction over Box(.., 896)

With `XBLOCK = 1`, the row bound is 1 for every program. The column bound is
896 of a 1024-wide block. On the K1 (VLEN 256), an LMUL=8 group holds 128
bf16 (i16) lanes or 64 f32 lanes, so `TRITON_VSETVL_CHUNK` emits 7 full
chunks (bf16) or 14 full chunks (f32) with `vl = VLMAX`, and skips the last
1 or 2 chunks entirely. There is no partial chunk, because 896 is a multiple
of both chunk sizes.

All 8 Inductor RMSNorm kernels of the vLLM flow (and the 9 of the
TorchInductor flow) have **this exact mask**. They differ only in how many
residual tensors are summed before the norm (3 to 6 loads), not in the mask.
