"""Pinned host-memory tracer (ours, 2026-12-04). Loaded via PYTHONPATH=/diag in a diagnostic boot only.

After `torch` is imported, wraps the factory functions and Tensor.pin_memory so every pinned allocation of at least
PIN_TRACE_MIN_MB is logged with its Python stack to /pintrace/pins.<pid>.log. No effect on non-pinned calls.
"""
import importlib.abc, importlib.machinery, os, sys, traceback

MIN = int(os.environ.get("PIN_TRACE_MIN_MB", "128")) << 20


def _log(kind, t):
    try:
        n = t.numel() * t.element_size()
    except Exception:  # noqa: BLE001
        return
    if n < MIN:
        return
    stack = "".join(traceback.format_stack(limit=14)[:-2])
    with open(f"/pintrace/pins.{os.getpid()}.log", "a") as f:
        f.write(f"== {kind} {n / 2**30:.3f} GiB shape={tuple(t.shape)} dtype={t.dtype} pid={os.getpid()} "
                f"proc={sys.argv[:1]}\n{stack}\n")


def _patch(torch):
    for name in ("empty", "zeros", "ones", "full", "empty_strided", "empty_like", "zeros_like", "tensor", "arange"):
        orig = getattr(torch, name, None)
        if orig is None:
            continue

        def w(*a, __o=orig, __n=name, **k):
            out = __o(*a, **k)
            if k.get("pin_memory"):
                _log(f"torch.{__n}(pin_memory=True)", out)
            return out
        setattr(torch, name, w)
    orig_pin = torch.Tensor.pin_memory

    def pin(self, *a, **k):
        out = orig_pin(self, *a, **k)
        _log("Tensor.pin_memory()", out)
        return out
    torch.Tensor.pin_memory = pin


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != "torch":
            return None
        sys.meta_path.remove(self)
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        if spec is None:
            return None
        exec_module = spec.loader.exec_module

        def run(module):
            exec_module(module)
            try:
                _patch(module)
            except Exception as e:  # noqa: BLE001
                print(f"pintrace: patch failed {e!r}", file=sys.stderr)
        spec.loader.exec_module = run
        return spec


if os.environ.get("PIN_TRACE"):
    sys.meta_path.insert(0, _Finder())
