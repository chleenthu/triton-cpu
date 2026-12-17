# Capture the exact launch args of vLLM's attention-layer Triton kernels:
#   kernel_unified_attention, reduce_segments   (triton_unified_attention.py)
#   reshape_and_cache_kernel_flash              (triton_reshape_and_cache_flash.py)
# Active only when UA_CAPTURE_DIR is set. Loaded via PYTHONPATH (as
# sitecustomize.py) in every (spawned) python process.
import os
import sys

_DIR = os.environ.get("UA_CAPTURE_DIR")
_TARGETS = {
    "vllm.v1.attention.ops.triton_unified_attention":
        ("kernel_unified_attention", "reduce_segments"),
    "vllm.v1.attention.ops.triton_reshape_and_cache_flash":
        ("reshape_and_cache_kernel_flash",),
}
_CACHES = ("key_cache_ptr", "value_cache_ptr")
_OUTPUTS = ("output_ptr", "segm_output_ptr", "segm_max_ptr", "segm_expsum_ptr") + _CACHES
_MAX_PER_KERNEL = 20

if _DIR:
    import importlib.abc
    import importlib.util

    def _save_tensor(v, nblk=None):
        """Contiguous -> plain clone. Strided view (paged KV cache, or a K/V
        slice of the fused qkv output) -> raw storage span + shape/stride, so
        the replay sees exactly the same memory layout. nblk: keep only cache
        blocks [0, nblk)."""
        import torch
        shape = tuple(v.shape) if nblk is None else (nblk,) + tuple(v.shape[1:])
        if nblk is None and v.is_contiguous():
            return v.detach().clone().cpu()
        span = 1 + sum((n - 1) * s for n, s in zip(shape, v.stride()))
        flat = torch.as_strided(v, (span,), (1,), v.storage_offset())
        return {"storage": flat.detach().clone().cpu(), "shape": shape,
                "stride": tuple(v.stride())}

    def _num_blocks(kw):
        bt = kw.get("block_tables_ptr")
        if bt is not None:                                  # attention
            return int(bt.max().item()) + 1
        sm = kw.get("slot_mapping_ptr")                     # reshape_and_cache
        if sm is not None:
            # all-padding batches have slot -1 everywhere: keep >= 1 block
            return max(int(sm.max().item()), 0) // kw["block_size"] + 1
        return None

    def _key(name, kw):
        if name == "reshape_and_cache_kernel_flash":
            return name, f"_t{kw['key_ptr'].shape[0]}"
        q = kw.get("query_ptr", kw.get("output_ptr"))
        sl = "-".join(map(str, kw["seq_lens_ptr"].tolist()))
        mode = "" if kw.get("IS_3D") is None else ("_3d" if kw["IS_3D"] else "_2d")
        return name, f"{mode}_q{q.shape[0]}_seqlen{sl}"

    def _wrap(jf, name):
        orig_run = jf.run
        seen = set()

        def run(*args, grid, warmup, **kwargs):
            import torch
            key = _key(name, kwargs)
            first = not warmup and key not in seen and len(seen) < _MAX_PER_KERNEL
            if first:
                seen.add(key)
                assert not args, "expected keyword-only launch"
                g = grid(kwargs) if callable(grid) else grid
                rec = {"name": name, "grid": tuple(g), "kwargs": {}}
                nblk = _num_blocks(kwargs)
                for k, v in kwargs.items():
                    if isinstance(v, torch.Tensor):
                        rec["kwargs"][k] = _save_tensor(v, nblk if k in _CACHES else None)
                    else:
                        rec["kwargs"][k] = v
            ret = orig_run(*args, grid=grid, warmup=warmup, **kwargs)
            if first:
                torch.cuda.synchronize()
                outs = _OUTPUTS if name == "reshape_and_cache_kernel_flash" else _OUTPUTS[:4]
                rec["after"] = {k: _save_tensor(kwargs[k], nblk if k in _CACHES else None)
                                for k in outs if isinstance(kwargs.get(k), torch.Tensor)}
                os.makedirs(_DIR, exist_ok=True)
                path = os.path.join(_DIR, f"{key[0]}{key[1]}.pt")
                if not os.path.exists(path):
                    torch.save(rec, path)
                    print(f"[ua-capture] saved {path} pid={os.getpid()}", file=sys.stderr)
            return ret

        jf.run = run

    class _Loader(importlib.abc.Loader):
        def __init__(self, inner, kernels):
            self.inner, self.kernels = inner, kernels

        def create_module(self, spec):
            return self.inner.create_module(spec)

        def exec_module(self, module):
            self.inner.exec_module(module)
            for k in self.kernels:
                _wrap(getattr(module, k), k)

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname not in _TARGETS:
                return None
            sys.meta_path.remove(self)
            try:
                spec = importlib.util.find_spec(fullname)
            finally:
                sys.meta_path.insert(0, self)
            spec.loader = _Loader(spec.loader, _TARGETS[fullname])
            return spec

    sys.meta_path.insert(0, _Finder())
