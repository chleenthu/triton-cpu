# Standalone repro of vLLM's attention-layer Triton kernels, as run by
# ../model.sh (Qwen2.5-0.5B, fp16, TRITON_ATTN backend, sm121):
#   reshape_and_cache_kernel_flash  write this step's K/V into the paged cache
#   kernel_unified_attention        attention (2D prefill / 3D split-KV)
#   reduce_segments                 combine 3D split-KV partials
#
#   python unified_attention_repro.py                 # real 128-token prefill
#                                                     #  + first 3D decode-warmup
#   python unified_attention_repro.py --case all      # every captured call, in order
#   python unified_attention_repro.py --list
#
# Kernel bodies = only the code paths that were compiled in model.sh (dead
# constexpr branches removed). The signature keeps the same runtime args as
# vLLM (incl. unused ones) so the TTIR is identical to
# ../triton_cache/{LEN53FFT..., NARPBJGB..., LH5DROKJ...}/ apart from #loc.
#
# Launch args are the exact kwargs vLLM passed, captured with
# capture_sitecustomize.py into captured/*.pt (tensors + scalars + constexprs
# + grid). The output is checked bit-for-bit against what vLLM produced.
#
# vLLM call chain:
#   Qwen2Attention.forward -> Attention.forward
#   -> torch.ops.vllm.unified_attention_with_output
#   -> TritonAttentionImpl.forward (v1/attention/backends/triton_attn.py)
#   -> unified_attention()        (v1/attention/ops/triton_unified_attention.py)
#   -> kernel_unified_attention[grid](...)  [+ reduce_segments[grid](...) in 3D]
# and, just before it in each layer:
#   Attention.forward -> torch.ops.vllm.unified_kv_cache_update
#   -> TritonAttentionImpl.do_kv_cache_update (triton_attn.py)
#   -> triton_reshape_and_cache_flash()  (v1/attention/ops/triton_reshape_and_cache_flash.py)
#   -> reshape_and_cache_kernel_flash[grid](...)
#
# "# L123" / "# H123" / "# R123" = line in vLLM's triton_unified_attention.py /
# triton_attention_helpers.py / triton_reshape_and_cache_flash.py.
import argparse
import glob
import os

import torch
import triton
import triton.language as tl

HERE = os.path.dirname(os.path.abspath(__file__))
CAPTURED = os.path.join(HERE, "captured")
# GPU if present, else CPU (triton-cpu backend)
DEV = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------
# helpers (triton_attention_helpers.py)
# ---------------------------------------------------------------------------
@triton.jit
def cdiv_fn(x, y):  # H22
    return (x + y - 1) // y


@triton.jit
def find_seq_idx(query_start_len_ptr, target_idx, num_seqs,  # H83
                 BLOCK_Q: tl.constexpr, use_q_block_mode: tl.constexpr):
    # binary search over cu_seqlens_q
    left: tl.int32 = 0
    right = num_seqs
    while left < right:
        mid = (left + right) // 2
        val = tl.load(query_start_len_ptr + mid)
        mid_val = val // BLOCK_Q + mid if use_q_block_mode else val
        if mid_val <= target_idx:
            left = mid + 1
        else:
            right = mid
    return left - 1


@triton.jit
def softmax_step(S, M, L):  # H462  online-softmax update
    m_j = tl.maximum(M, tl.max(S, axis=1))
    safe_m_j = tl.where(m_j > float("-inf"), m_j, 0.0)
    P = tl.exp(S - safe_m_j[:, None])
    l_j = tl.sum(P, axis=1)
    alpha = tl.exp(M - safe_m_j)
    L_new = L * alpha + l_j
    return m_j, L_new, P, alpha


# ---------------------------------------------------------------------------
# main kernel (L295)
# ---------------------------------------------------------------------------
@triton.jit
def kernel_unified_attention(
    output_ptr, query_ptr, key_cache_ptr, value_cache_ptr,
    block_tables_ptr, seq_lens_ptr,
    scale,
    k_scale, v_scale, out_scale, softcap,          # unused here; kept for same signature
    num_query_heads: tl.constexpr,
    num_queries_per_kv: tl.constexpr,
    block_table_stride: tl.int64,
    query_stride_0: tl.int64, query_stride_1: tl.int64,
    output_stride_0: tl.int64, output_stride_1: tl.int64,
    qq_bias_stride_0: tl.int64,                    # unused
    BLOCK_SIZE: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    HEAD_SIZE_PADDED: tl.constexpr,
    rswa_prefix_lens_ptr,                          # unused
    stride_k_cache_0: tl.int64, stride_k_cache_1: tl.int64,
    stride_k_cache_2: tl.int64, stride_k_cache_3: tl.constexpr,
    stride_v_cache_0: tl.int64, stride_v_cache_1: tl.int64,
    stride_v_cache_2: tl.int64, stride_v_cache_3: tl.constexpr,
    query_start_len_ptr,
    BLOCK_Q: tl.constexpr,
    num_seqs: tl.int32,
    BLOCK_M: tl.constexpr,
    NUM_SEGMENTS_PER_SEQ: tl.constexpr,
    IS_3D: tl.constexpr,
    segm_output_ptr=None, segm_max_ptr=None, segm_expsum_ptr=None,
):
    q_block_global_idx = tl.program_id(0)
    kv_head_idx = tl.program_id(1)
    segm_idx = tl.program_id(2) if IS_3D else 0

    # ---- which sequence / q-block am I (resolve_seq_and_query_len, H49) ----
    seq_idx = find_seq_idx(query_start_len_ptr, q_block_global_idx, num_seqs,
                           BLOCK_Q, True)                                   # H70
    q_block_start_idx = tl.load(query_start_len_ptr + seq_idx) // BLOCK_Q + seq_idx
    q_block_local_idx = q_block_global_idx - q_block_start_idx
    cur_batch_in_all_start_index = tl.load(query_start_len_ptr + seq_idx)
    cur_stop = tl.load(query_start_len_ptr + seq_idx + 1)
    cur_batch_query_len = cur_stop - cur_batch_in_all_start_index
    seq_len = tl.load(seq_lens_ptr + seq_idx)                               # H78

    if q_block_local_idx * BLOCK_Q >= cur_batch_query_len:                 # L435
        return

    if IS_3D:
        tiles_per_segment = cdiv_fn(seq_len, NUM_SEGMENTS_PER_SEQ * TILE_SIZE)  # L439
        if segm_idx * tiles_per_segment * TILE_SIZE >= seq_len:
            return
    else:
        tiles_per_segment = 0                                              # L443

    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_SIZE_PADDED)
    offs_t = tl.arange(0, TILE_SIZE)
    query_pos = q_block_local_idx * BLOCK_Q + offs_m // num_queries_per_kv  # L456

    query_offset_0 = cur_batch_in_all_start_index + query_pos
    query_offset_1 = kv_head_idx * num_queries_per_kv + offs_m % num_queries_per_kv
    query_offset = (query_offset_0[:, None] * query_stride_0
                    + query_offset_1[:, None] * query_stride_1
                    + offs_d[None, :])

    dim_mask = tl.where(offs_d < HEAD_SIZE, 1, 0).to(tl.int1)
    query_mask_0 = tl.where(query_pos < cur_batch_query_len, 1, 0).to(tl.int1)
    query_mask_1 = tl.where(query_offset_1 < num_query_heads, 1, 0).to(tl.int1)

    # Q : (BLOCK_M, HEAD_SIZE_PADDED)                                       L485
    Q = tl.load(query_ptr + query_offset,
                mask=dim_mask[None, :] & query_mask_0[:, None] & query_mask_1[:, None],
                other=0.0)

    block_table_offset = seq_idx * block_table_stride
    M = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)               # H133
    L = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_SIZE_PADDED], dtype=tl.float32)

    context_len = seq_len - cur_batch_query_len                            # L515

    # ---- tile-loop bounds (compute_tile_loop_bounds, H146; causal, no SWA) --
    max_seq_prefix_len = (context_len + q_block_local_idx * BLOCK_Q
                          + (BLOCK_M - 1) // num_queries_per_kv + 1)        # H191
    max_seq_prefix_len = tl.minimum(max_seq_prefix_len, seq_len)          # H204
    num_tiles = cdiv_fn(max_seq_prefix_len, TILE_SIZE)                     # H206
    if IS_3D:
        loop_lo = max(segm_idx * tiles_per_segment, 0)                     # H276
        loop_hi = min((segm_idx + 1) * tiles_per_segment, num_tiles)       # H277
    else:
        loop_lo = 0
        loop_hi = num_tiles

    for j in range(loop_lo, loop_hi):                                      # L541
        seq_offset = j * TILE_SIZE + offs_t
        tile_mask = seq_offset < max_seq_prefix_len

        physical_block_idx = tl.load(
            block_tables_ptr + block_table_offset + seq_offset // BLOCK_SIZE
        ).to(tl.int64)                                                     # L545

        v_offset = (physical_block_idx[:, None] * stride_v_cache_0         # L590
                    + kv_head_idx * stride_v_cache_2
                    + offs_d[None, :] * stride_v_cache_3
                    + (seq_offset % BLOCK_SIZE)[:, None] * stride_v_cache_1)
        k_offset = (physical_block_idx[None, :] * stride_k_cache_0
                    + kv_head_idx * stride_k_cache_2
                    + offs_d[:, None] * stride_k_cache_3
                    + (seq_offset % BLOCK_SIZE)[None, :] * stride_k_cache_1)
        # K : (HEAD_SIZE, TILE_SIZE)                                        L608
        K = tl.load(key_cache_ptr + k_offset,
                    mask=dim_mask[:, None] & tile_mask[None, :], other=0.0)
        # V : (TILE_SIZE, HEAD_SIZE)                                        L613
        V = tl.load(value_cache_ptr + v_offset,
                    mask=dim_mask[None, :] & tile_mask[:, None], other=0.0)
        K = K.to(Q.dtype)                                                  # L635 (_cast_kv_tile)
        V = V.to(Q.dtype)                                                  # L636

        # causal mask (compute_kv_seq_mask, H359)
        query_abs_pos = context_len + query_pos[:, None]
        seq_mask = seq_offset[None, :] <= query_abs_pos

        # S : (BLOCK_M, TILE_SIZE)
        S = tl.zeros(shape=(BLOCK_M, TILE_SIZE), dtype=tl.float32)
        S += scale * tl.dot(Q, K)                                          # L663
        S = tl.where(query_mask_1[:, None] & query_mask_0[:, None] & seq_mask,
                     S, float("-inf"))                                     # L668

        M, L, P, alpha = softmax_step(S, M, L)                             # L682
        acc = acc * alpha[:, None]
        acc += tl.dot(P.to(V.dtype), V)                                    # L712 (p_scale=1.0)

    # ---- epilogue -----------------------------------------------------------
    if IS_3D:
        # per-segment partial output; finalized by reduce_segments         L747
        segm_output_offset = (
            query_offset_0[:, None].to(tl.int64)
            * (num_query_heads * NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_PADDED)
            + query_offset_1[:, None] * (NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_PADDED)
            + segm_idx * HEAD_SIZE_PADDED
            + tl.arange(0, HEAD_SIZE_PADDED)[None, :])
        tl.store(segm_output_ptr + segm_output_offset, acc,
                 mask=dim_mask[None, :] & query_mask_0[:, None] & query_mask_1[:, None])
        # store_segm_reduce_scalars (H306)
        segm_offset = (query_offset_0.to(tl.int64) * (num_query_heads * NUM_SEGMENTS_PER_SEQ)
                       + query_offset_1 * NUM_SEGMENTS_PER_SEQ + segm_idx)
        tl.store(segm_max_ptr + segm_offset, M, mask=query_mask_0 & query_mask_1)     # H311
        tl.store(segm_expsum_ptr + segm_offset, L, mask=query_mask_0 & query_mask_1)  # H312
    else:
        acc = acc / L[:, None]                                             # L773
        output_offset = (query_offset_0[:, None] * output_stride_0         # L802
                         + query_offset_1[:, None] * output_stride_1
                         + offs_d[None, :])
        tl.store(output_ptr + output_offset, acc,
                 mask=dim_mask[None, :] & query_mask_0[:, None] & query_mask_1[:, None])


# ---------------------------------------------------------------------------
# 3D finalize: combine per-segment partials (L814)
# ---------------------------------------------------------------------------
@triton.jit
def reduce_segments(
    output_ptr, segm_output_ptr, segm_max_ptr, segm_expsum_ptr,
    seq_lens_ptr, num_seqs,
    num_query_heads: tl.constexpr,
    out_scale_inv,                                 # unused; kept for same signature
    output_stride_0: tl.int64, output_stride_1: tl.int64,
    block_table_stride: tl.int64,                  # unused
    TILE_SIZE: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    HEAD_SIZE_PADDED: tl.constexpr,
    query_start_len_ptr,
    BLOCK_Q: tl.constexpr,
    NUM_SEGMENTS_PER_SEQ: tl.constexpr,
):
    query_token_idx = tl.program_id(0)
    query_head_idx = tl.program_id(1)

    if query_token_idx >= tl.load(query_start_len_ptr + num_seqs):        # L841 (graph padding)
        return
    seq_idx = find_seq_idx(query_start_len_ptr, query_token_idx, num_seqs,
                           BLOCK_Q, False)
    seq_len = tl.load(seq_lens_ptr + seq_idx)
    if seq_len <= 0:
        return

    tiles_per_segment = cdiv_fn(seq_len, NUM_SEGMENTS_PER_SEQ * TILE_SIZE)
    act_num_segments = cdiv_fn(seq_len, tiles_per_segment * TILE_SIZE)
    segm_mask = tl.arange(0, NUM_SEGMENTS_PER_SEQ) < tl.full(
        [NUM_SEGMENTS_PER_SEQ], act_num_segments, dtype=tl.int32)
    dim_mask = tl.where(tl.arange(0, HEAD_SIZE_PADDED) < HEAD_SIZE, 1, 0).to(tl.int1)

    segm_offset = (query_token_idx.to(tl.int64) * (num_query_heads * NUM_SEGMENTS_PER_SEQ)
                   + query_head_idx * NUM_SEGMENTS_PER_SEQ
                   + tl.arange(0, NUM_SEGMENTS_PER_SEQ))
    segm_max = tl.load(segm_max_ptr + segm_offset, mask=segm_mask, other=float("-inf"))
    segm_expsum = tl.load(segm_expsum_ptr + segm_offset, mask=segm_mask, other=0.0)
    valid_segment = segm_mask & (segm_expsum > 0) & (segm_max != float("-inf"))
    segm_max = tl.where(valid_segment, segm_max, float("-inf"))
    overall_max = tl.max(segm_max)

    segment_scale = tl.where(valid_segment, tl.exp(segm_max - overall_max), 0.0)
    segm_expsum = segm_expsum * segment_scale
    overall_expsum = tl.sum(segm_expsum)

    segm_output_offset = (
        query_token_idx.to(tl.int64)
        * (num_query_heads * NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_PADDED)
        + query_head_idx * (NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_PADDED)
        + tl.arange(0, NUM_SEGMENTS_PER_SEQ)[:, None] * HEAD_SIZE_PADDED
        + tl.arange(0, HEAD_SIZE_PADDED)[None, :])
    segm_output = tl.load(segm_output_ptr + segm_output_offset,
                          mask=segm_mask[:, None] & dim_mask[None, :], other=0.0)
    segm_output *= segment_scale[:, None]
    acc_sum = tl.sum(segm_output, axis=0)
    acc = tl.where(overall_expsum == 0.0, 0.0, acc_sum / overall_expsum)

    output_offset = (query_token_idx * output_stride_0
                     + query_head_idx * output_stride_1
                     + tl.arange(0, HEAD_SIZE_PADDED))
    tl.store(output_ptr + output_offset, acc, mask=dim_mask)             # L911


# ---------------------------------------------------------------------------
# KV-cache write (triton_reshape_and_cache_flash.py, R33)
# 4D cache [num_blocks, block_size, num_heads, head_size]; no FP8, no
# head-major / interleaved-V layout.
# ---------------------------------------------------------------------------
@triton.jit
def reshape_and_cache_kernel_flash(
    key_ptr,          # [num_tokens, num_heads, head_size]
    value_ptr,        # [num_tokens, num_heads, head_size]
    key_cache_ptr,    # [num_blocks, block_size, num_heads, head_size]
    value_cache_ptr,  # [num_blocks, block_size, num_heads, head_size]
    slot_mapping_ptr, # [num_tokens] int64
    k_scale, v_scale,                              # unused (FP8 only); kept for same signature
    key_stride: tl.int64,
    value_stride: tl.int64,
    block_stride: tl.int64,
    head_stride: tl.int64,
    dim_stride_k: tl.int64, dim_stride_v: tl.int64,  # unused (head-major only)
    page_stride: tl.int64,
    num_heads: tl.constexpr,
    head_size: tl.constexpr,
    block_size: tl.constexpr,
    TILE_SIZE: tl.constexpr,
):
    # one program per token; tile = all heads x dims of that token's K/V row
    token_idx = tl.program_id(axis=0)
    slot_idx = tl.load(slot_mapping_ptr + token_idx).to(tl.int64)        # R63
    if slot_idx < 0:
        # Padding token that should be ignored.
        return

    block_idx = slot_idx // block_size                                   # R68
    block_offset = slot_idx % block_size

    tile_i = tl.program_id(axis=1)
    tile_offs = tl.arange(0, TILE_SIZE)
    tile_pos = tile_i * TILE_SIZE + tile_offs
    src_key_idx = token_idx * key_stride
    src_value_idx = token_idx * value_stride                             # R75

    # flat (head, dim) -> cache[block_idx, block_offset, head, dim]
    cur_head = tile_pos // head_size                                     # R109
    cur_dim = tile_pos % head_size
    tgt_idx = (block_idx * block_stride
               + block_offset * page_stride
               + cur_head * head_stride
               + cur_dim)                                                # R111

    # [TILE_SIZE]
    key_tile = tl.load(key_ptr + src_key_idx + tile_pos,
                       mask=tile_pos < (num_heads * head_size))          # R120
    # [TILE_SIZE]
    value_tile = tl.load(value_ptr + src_value_idx + tile_pos,
                         mask=tile_pos < (num_heads * head_size))        # R131

    tl.store(key_cache_ptr + tgt_idx, key_tile,
             mask=tile_pos < (num_heads * head_size))                    # R144
    tl.store(value_cache_ptr + tgt_idx, value_tile,
             mask=tile_pos < (num_heads * head_size))                    # R149
    return


KERNELS = {"kernel_unified_attention": kernel_unified_attention,
           "reduce_segments": reduce_segments,
           "reshape_and_cache_kernel_flash": reshape_and_cache_kernel_flash}
LAUNCH_OPTIONS = ("num_warps", "num_stages", "num_ctas", "maxnreg")

# The real 128-token prompt (KV write + 2D attention), and the first 3D call
# -- the one that compiled triton_cache/NARPBJGB... (3D only ran in vLLM's
# warmup dummy runs, since model.sh generates max_tokens=1) -- with the KV
# write that preceded it.
DEFAULT_CASES = [
    "reshape_and_cache_kernel_flash_t128",
    "kernel_unified_attention_2d_q128_seqlen128",
    "reshape_and_cache_kernel_flash_t1",
    "kernel_unified_attention_3d_q1_seqlen3",
    "reduce_segments_q1_seqlen3",
]


# ---------------------------------------------------------------------------
# replay captured vLLM launches
# ---------------------------------------------------------------------------
def load_case(name):
    """Rebuild vLLM's launch kwargs. Strided views (paged KV cache, the V slice
    of the fused qkv output) were saved as a raw storage span + shape/stride and
    are rebuilt with as_strided, so the kernel sees the same memory layout."""
    rec = torch.load(os.path.join(CAPTURED, name + ".pt"), weights_only=False)
    args, spans = {}, {}
    for k, v in rec["kwargs"].items():
        if isinstance(v, dict) and "storage" in v:
            spans[k] = v["storage"].to(DEV)
            v = torch.as_strided(spans[k], v["shape"], v["stride"], 0)
        elif isinstance(v, torch.Tensor):
            v = v.to(DEV)
        args[k] = v
    return rec, args, spans


def _view(x, meta=None):
    """Only the elements a (possibly strided) tensor actually covers. A saved
    raw span of the K cache also holds V's half of each block (vLLM interleaves
    K and V in one buffer), which must not be compared."""
    if isinstance(x, dict):
        meta, x = x, x["storage"]
    if meta is None:
        return x
    return torch.as_strided(x, meta["shape"], meta["stride"], 0)


def check_kv_chain(written, args, spans):
    """The cache slots reshape_and_cache just wrote must be exactly what the
    following attention launch read (vLLM captured attention's input after the
    write). Compares only the elements the write changed."""
    for k, (before, after) in written.items():
        if k not in args:
            continue
        cur = args[k].cpu()
        n = min(before.shape[0], cur.shape[0])          # common cache blocks
        changed = before[:n] != after[:n]
        same = torch.equal(after[:n][changed], cur[:n][changed])
        print(f"   {k} written by reshape_and_cache ({int(changed.sum())} elems): "
              f"{'matches' if same else 'DIFFERS from'} this kernel's input cache")


def run_case(name, prev_outputs):
    rec, args, spans = load_case(name)
    fn = KERNELS[rec["name"]]

    if rec["name"] == "kernel_unified_attention" and "kv_written" in prev_outputs:
        check_kv_chain(prev_outputs.pop("kv_written"), args, spans)

    # reduce_segments consumes the 3D kernel's segm_* outputs: chain them
    # if that kernel was replayed just before (else use vLLM's captured ones).
    if rec["name"] == "reduce_segments":
        for k in ("segm_output_ptr", "segm_max_ptr", "segm_expsum_ptr"):
            if k in prev_outputs:
                args[k] = prev_outputs[k]

    dropped = {k: v for k, v in args.items()
               if k not in fn.arg_names and k not in LAUNCH_OPTIONS}
    kw = {k: v for k, v in args.items() if k in fn.arg_names or k in LAUNCH_OPTIONS}
    kv_before = {k: args[k].cpu() for k in ("key_cache_ptr", "value_cache_ptr")
                 if rec["name"] == "reshape_and_cache_kernel_flash"}
    print(f"== {name}  grid={rec['grid']}")
    print("   args:", ", ".join(
        f"{k}={tuple(v.shape) if isinstance(v, torch.Tensor) else v}" for k, v in kw.items()))
    print("   dropped (dead in this config):", ", ".join(
        f"{k}={v}" for k, v in dropped.items() if not isinstance(v, torch.Tensor)))

    fn[rec["grid"]](**kw)
    if DEV == "cuda":
        torch.cuda.synchronize()

    ok = True
    for k, ref in rec["after"].items():
        got = kw[k].cpu()
        ref = _view(ref)
        same = torch.equal(got, ref)
        ok &= same
        diff = (got.float() - ref.float()).abs().max().item()
        print(f"   {k}: {'bit-exact' if same else f'max|diff|={diff:.3g}'} vs vLLM (GPU)")
    out = {k: kw[k] for k in rec["after"]}
    if kv_before:
        out["kv_written"] = {k: (kv_before[k], kw[k].cpu()) for k in kv_before}
    return ok, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", nargs="*", default=DEFAULT_CASES,
                    help="captured case names, or 'all'")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()

    allcases = sorted(os.path.basename(p)[:-3] for p in glob.glob(os.path.join(CAPTURED, "*.pt")))
    if a.list:
        print("\n".join(allcases))
        return
    if a.case == ["all"]:  # in vLLM's launch order (KV write -> attention -> reduce)
        order = os.path.join(CAPTURED, "ORDER.txt")
        cases = open(order).read().split() if os.path.exists(order) else allcases
    else:
        cases = a.case

    ok, prev = True, {}
    for c in cases:
        r, prev = run_case(c, prev)
        ok &= r
    print(f"device={DEV}:", "ALL BIT-EXACT vs vLLM" if ok else "not bit-exact vs vLLM GPU run (expected on CPU)")


if __name__ == "__main__":
    main()
