"""TorchFunctionMode watchers, on for a few sampled steps only: every torch call goes through Python
while they are on."""

import os
import sys

import torch
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode

HERE = os.path.dirname(os.path.abspath(__file__))


def user_path(filename: str, roots: list[str]) -> str | None:
    """`relpath` of a file in the user's own code (inside a root, outside site-packages and goodnight)."""
    f = os.path.abspath(filename)
    if "site-packages" in f or f.startswith(HERE):
        return None
    for root in roots:
        if f.startswith(root + os.sep):
            return os.path.relpath(f, root)
    return None


def user_frame(roots: list[str]) -> str | None:
    """The innermost frame of the current stack in the user's code, as `relpath:line`."""
    frame = sys._getframe(1)
    while frame is not None:
        rel = user_path(frame.f_code.co_filename, roots)
        if rel is not None:
            return f"{rel}:{frame.f_lineno}"
        frame = frame.f_back
    return None


def _bound(v) -> str:
    if v is None:
        return "inf"
    if isinstance(v, torch.Tensor):
        return f"{float(v):g}" if v.numel() == 1 else "a tensor bound"
    return f"{float(v):g}"


def _bounds(func, args, kwargs):
    rest = list(args[1:])
    if func is F.hardtanh:
        return (rest[0] if rest else kwargs.get("min_val", -1.0)), (rest[1] if len(rest) > 1 else kwargs.get("max_val", 1.0))
    name = getattr(func, "__name__", "")
    if name.startswith("clamp_min"):
        return (rest[0] if rest else kwargs.get("min")), None
    if name.startswith("clamp_max"):
        return None, (rest[0] if rest else kwargs.get("max"))
    lo = rest[0] if rest else kwargs.get("min")
    hi = rest[1] if len(rest) > 1 else kwargs.get("max")
    return lo, hi


CLAMPS = {torch.clamp, torch.clip, torch.clamp_min, torch.clamp_max, F.hardtanh,
          torch.Tensor.clamp, torch.Tensor.clip, torch.Tensor.clamp_, torch.Tensor.clip_,
          torch.Tensor.clamp_min, torch.Tensor.clamp_max}


class ClampWatch(TorchFunctionMode):
    """Per call site: how many elements fed to a clamp lay outside its bounds while gradients flowed."""

    def __init__(self, roots: list[str]):
        super().__init__()
        self.roots = roots
        self.sites: dict[str, dict] = {}

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func in CLAMPS and args and isinstance(args[0], torch.Tensor) and torch.is_grad_enabled() \
                and args[0].requires_grad and args[0].is_floating_point():
            self._measure(func, args, kwargs)  # before the call: clamp_ changes its input
        return func(*args, **kwargs)

    def _measure(self, func, args, kwargs):
        x = args[0].detach()
        lo, hi = _bounds(func, args, kwargs)
        out = torch.zeros_like(x, dtype=torch.bool)
        if lo is not None:
            out |= x < lo
        if hi is not None:
            out |= x > hi
        where = user_frame(self.roots) or "<unknown>"
        site = self.sites.setdefault(where, {"op": getattr(func, "__name__", str(func)), "saturated": 0,
                                             "elements": 0, "bounds": f"[{_bound(lo) if lo is not None else '-inf'}, {_bound(hi)}]"})
        site["saturated"] += int(out.sum())
        site["elements"] += x.numel()
