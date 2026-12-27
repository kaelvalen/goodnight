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
        self.fp16: dict[tuple, torch.Tensor] = {}  # (where, op) -> max |value|, kept on device: no sync per op

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func in CLAMPS and args and isinstance(args[0], torch.Tensor) and torch.is_grad_enabled() \
                and args[0].requires_grad and args[0].is_floating_point():
            self._measure(func, args, kwargs)  # before the call: clamp_ changes its input
        out = func(*args, **kwargs)
        if isinstance(out, torch.Tensor) and out.dtype == torch.float16 and out.numel():
            a = out.detach().abs()
            # finite values below the largest float16 only: masks hold -inf or finfo(float16).min, and a real
            # overflow is inf, which the non-finite checks own
            m = torch.where(a < 65504, a, torch.zeros((), dtype=a.dtype, device=a.device)).amax().float()
            key = (user_frame(self.roots) or "<unknown>", getattr(func, "__name__", str(func)))
            old = self.fp16.get(key)
            self.fp16[key] = m if old is None else torch.maximum(old, m.to(old.device))
        return out

    def fp16_rows(self) -> list[dict]:
        rows = [{"where": w, "op": op, "max": float(m)} for (w, op), m in self.fp16.items()]
        return [r for r in rows if r["max"] == r["max"]]  # nan: the NaN checks own it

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


# ops that place inf on purpose (attention masks, fills): an inf from them is not a birth
INF_OK = {"masked_fill", "masked_fill_", "fill_", "full", "full_like", "where", "index_fill", "index_fill_",
          "new_full", "scatter", "scatter_", "masked_scatter", "masked_scatter_"}

# allocations whose values are whatever the memory held: a stale NaN there is not a birth (every nn.Linear does this)
UNFILLED = {"empty", "empty_like", "empty_permuted", "empty_strided", "new_empty", "new_empty_strided", "resize_"}


def _tensors(obj):
    if isinstance(obj, torch.Tensor):
        yield obj
    elif isinstance(obj, (list, tuple)):
        for o in obj:
            yield from _tensors(o)
    elif isinstance(obj, dict):
        for o in obj.values():
            yield from _tensors(o)


def _floats(obj):
    if isinstance(obj, float):
        yield obj
    elif isinstance(obj, (list, tuple)):
        for o in obj:
            yield from _floats(o)
    elif isinstance(obj, dict):
        for o in obj.values():
            yield from _floats(o)


def _has(test, obj) -> bool:
    return any(t.is_floating_point() and t.numel() and bool(test(t).any()) for t in _tensors(obj))


def _had(test, args, kwargs) -> bool:
    """Inputs held the value already: in a tensor, or as a Python float (torch.tensor([nan]))."""
    return _has(test, (args, kwargs)) or any(bool(test(torch.tensor(f))) for f in _floats((args, kwargs)))


class NanWatch(TorchFunctionMode):
    """The first torch call whose output holds NaN (or inf) while none of its inputs did."""

    def __init__(self, roots: list[str], step_of):
        super().__init__()
        self.roots, self.step_of = roots, step_of
        self.origin: dict | None = None
        self.first_inf: dict | None = None

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        name = getattr(func, "__name__", str(func))
        inplace = name.endswith("_") and not name.startswith("_")
        before = (_had(torch.isnan, args, kwargs), _had(torch.isinf, args, kwargs)) if inplace else None
        out = func(*args, **kwargs)
        if name in UNFILLED:
            return out
        from .instruments import StopProbe
        if self.origin is None and _has(torch.isnan, out):
            had_nan = before[0] if before else _had(torch.isnan, args, kwargs)
            if not had_nan:
                self.origin = self._record("nan", name)
                raise StopProbe()
        if self.first_inf is None and name not in INF_OK and _has(torch.isinf, out):
            had_inf = before[1] if before else _had(torch.isinf, args, kwargs)
            if not had_inf:
                self.first_inf = self._record("inf", name)
        return out

    def _record(self, kind, op):
        return {"kind": kind, "op": op, "where": user_frame(self.roots), "step": self.step_of(), "phase": "forward"}
