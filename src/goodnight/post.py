"""Measurements made in the baseline process after its last step, on the live model and data."""

import random
import time

import torch
from torch.utils.data import IterableDataset

from .thresholds import LEAK_MIN_ELEMENTS

MAX_CHANNELS = 1024
MAX_ELEMENTS = 1_000_000


def channel_dim(t: torch.Tensor) -> int | None:
    """Dim 1 for 3+ dims (channels first), the last dim for 2 dims, none below."""
    return 1 if t.dim() >= 3 else (1 if t.dim() == 2 else None)


def channel_minmax(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    d = channel_dim(t)
    if d is None:
        return None
    flat = t.detach().transpose(0, d).reshape(t.shape[d], -1)
    return flat.amin(1), flat.amax(1)


def channel_ranges(t: torch.Tensor) -> tuple[list[float], list[float]]:
    mm = channel_minmax(t)
    return ([], []) if mm is None else (mm[0].tolist(), mm[1].tolist())


def leak(inputs: dict[str, torch.Tensor], target: torch.Tensor) -> list[dict] | dict:
    if any(x.shape == target.shape and torch.equal(x, target) for x in inputs.values()):
        return {"skipped": "target is the input"}
    b = target.shape[0]
    y = target.detach().reshape(b, -1).cpu().double()  # MPS has no float64
    rows = []
    for name, x in inputs.items():
        if x.dim() < 2 or x.shape[0] != b:
            continue
        for c in range(min(x.shape[1], MAX_CHANNELS)):
            xc = x[:, c].detach().reshape(b, -1).cpu().double()
            if xc.shape[1] != y.shape[1] or xc.numel() < LEAK_MIN_ELEMENTS:
                continue
            r2 = _r2(xc.flatten()[:MAX_ELEMENTS], y.flatten()[:MAX_ELEMENTS])
            if r2 is not None:
                rows.append({"arg": name, "channel": c, "r2": r2})
    return rows


def _r2(x: torch.Tensor, y: torch.Tensor) -> float | None:
    """R^2 of the least-squares fit y = a x + b."""
    xm, ym = x - x.mean(), y - y.mean()
    sxx, syy = (xm * xm).sum(), (ym * ym).sum()
    if sxx == 0 or syy == 0:
        return None
    sxy = (xm * ym).sum()
    return float((sxy * sxy) / (sxx * syy))  # for a 1-D linear fit, R^2 is the squared correlation


def _floats(out) -> list[torch.Tensor]:
    if isinstance(out, torch.Tensor):
        return [out.detach().float().flatten()] if out.is_floating_point() else []
    if isinstance(out, dict):
        return [t for v in out.values() for t in _floats(v)]
    if isinstance(out, (list, tuple)):
        return [t for v in out for t in _floats(v)]
    return [t for v in vars(out).values() for t in _floats(v)] if hasattr(out, "__dict__") else []


def _flat(out) -> torch.Tensor | None:
    parts = _floats(out)
    return torch.cat([p.to(parts[0].device) for p in parts]) if parts else None


def train_eval(root: torch.nn.Module, args: tuple, kwargs: dict, modes: list[bool] | None = None) -> dict:
    """modes: each module's training flag during training; BatchNorm the user froze with .eval() stays frozen."""
    dropouts = [m for m in root.modules() if isinstance(m, torch.nn.modules.dropout._DropoutNd)]
    with torch.no_grad():
        root.eval()
        ev = _flat(root(*args, **kwargs))
        if modes is None:
            root.train()
        else:
            for m, t in zip(root.modules(), modes):
                m.training = t
        for m in dropouts:
            m.eval()
        tr1, tr2 = _flat(root(*args, **kwargs)), _flat(root(*args, **kwargs))
    if ev is None or tr1 is None or ev.shape != tr1.shape:
        return {"skipped": "model output has no comparable floating tensors"}
    if not (bool(torch.isfinite(ev).all()) and bool(torch.isfinite(tr1).all())):
        return {"skipped": "model output is not finite"}
    if (tr1 - tr2).norm() > 1e-6 * (tr1.norm() + 1e-12):
        return {"skipped": "train mode output is random"}
    batch = next((t.shape[0] for t in [*args, *kwargs.values()] if isinstance(t, torch.Tensor) and t.dim()), None)
    norms = sum(isinstance(m, torch.nn.modules.batchnorm._BatchNorm) for m in root.modules())
    return {"rel_diff": float((tr1 - ev).norm() / (ev.norm() + 1e-12)), "batch": batch, "batchnorm": norms}


def _nonfinite(sample) -> bool:
    if isinstance(sample, torch.Tensor):
        return sample.is_floating_point() and not bool(torch.isfinite(sample).all())
    if type(sample).__module__ == "numpy" and hasattr(sample, "dtype"):
        return _nonfinite(torch.as_tensor(sample))
    if isinstance(sample, dict):
        return any(_nonfinite(v) for v in sample.values())
    if isinstance(sample, (list, tuple)):
        return any(_nonfinite(v) for v in sample)
    return isinstance(sample, float) and (sample != sample or sample in (float("inf"), float("-inf")))


def tail(dataset, n: int, seconds: float) -> dict:
    if isinstance(dataset, IterableDataset) or not hasattr(dataset, "__getitem__"):
        return {"skipped": "iterable dataset"}
    try:
        size = len(dataset)
    except TypeError:
        return {"skipped": "dataset has no length"}
    last = list(range(max(0, size - 8), size))
    rest = [i for i in random.Random(0).sample(range(size), min(size, n)) if i not in last]
    indices = (last + rest)[:n]
    out = {"checked": 0, "errors": [], "nonfinite": []}
    t0 = time.perf_counter()
    for i in indices:
        if time.perf_counter() - t0 > seconds:
            break
        out["checked"] += 1
        try:
            sample = dataset[i]
        except Exception as e:  # noqa: BLE001  the user's loading code failing is the finding
            out["errors"].append({"index": i, "type": type(e).__name__, "message": str(e).splitlines()[0] if str(e) else ""})
            continue
        if _nonfinite(sample):
            out["nonfinite"].append(i)
    return out
