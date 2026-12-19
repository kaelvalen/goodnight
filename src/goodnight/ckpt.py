"""Load a checkpoint the script just saved and compare it with the model in memory."""

import pickle

import torch

from .thresholds import CKPT_MATCH_MIN_OVERLAP

PREFIXES = ("module.", "_orig_mod.")


def _strip(key: str) -> str:
    changed = True
    while changed:
        changed = False
        for p in PREFIXES:
            if key.startswith(p):
                key, changed = key[len(p):], True
    return key


def _is_state_dict(obj) -> bool:
    return isinstance(obj, dict) and bool(obj) and all(
        isinstance(v, torch.Tensor) or str(k).endswith("_extra_state") for k, v in obj.items())


def _candidates(obj) -> list[tuple[str, dict]]:
    if isinstance(obj, torch.nn.Module):
        return [("", obj.state_dict())]
    if _is_state_dict(obj):
        return [("", obj)]
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, torch.nn.Module):
                v = v.state_dict()
            if _is_state_dict(v):
                out.append((f"key '{k}'", v))
    return out


def _load(path: str, kind: str):
    if kind == "safetensors":
        from safetensors.torch import load_file
        return load_file(path, device="cpu"), False
    try:
        return torch.load(path, map_location="cpu", weights_only=True), False
    except pickle.UnpicklingError as e:
        if "weights_only" not in str(e) and "Weights only" not in str(e):
            raise
    # written seconds ago by the user's own script in this probe: the same trust as running the script
    return torch.load(path, map_location="cpu", weights_only=False), True


def _shape(t) -> str:
    return "(" + ", ".join(map(str, t.shape)) + ")"


def roundtrip(path: str, kind: str, roots: list[torch.nn.Module]) -> dict:
    row = {"path": path, "ok": True, "error": None, "full_unpickle": False, "matched": None,
           "missing": [], "unexpected": [], "mismatched": []}
    try:
        obj, row["full_unpickle"] = _load(path, kind)
    except Exception as e:  # noqa: BLE001  a checkpoint that does not load is the finding
        row["ok"], row["error"] = False, f"{type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}"
        return row
    models = [(type(r).__name__, {_strip(k): v for k, v in r.state_dict().items()})
              for r in roots if next(r.parameters(), None) is not None]
    best = None  # (has_problem, overlap, label, report)
    for label, sd in _candidates(obj):
        saved = {_strip(k): v for k, v in sd.items() if isinstance(v, torch.Tensor)}
        for name, model in models:
            overlap = len(saved.keys() & model.keys()) / max(1, len(model))
            if overlap < CKPT_MATCH_MIN_OVERLAP:
                continue
            report = {
                "matched": f"{name} ({label})" if label else name,
                "missing": sorted(model.keys() - saved.keys()),
                "unexpected": sorted(saved.keys() - model.keys()),
                "mismatched": [f"{k}: saved {_shape(saved[k])}, model {_shape(model[k])}"
                               for k in sorted(saved.keys() & model.keys()) if saved[k].shape != model[k].shape],
            }
            problem = bool(report["missing"] or report["mismatched"])
            key = (problem, overlap)
            if best is None or key > best[0]:
                best = (key, report)
    if best is not None:
        row.update(best[1])
    return row
