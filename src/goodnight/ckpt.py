"""Load a checkpoint the script just saved and compare it with the model in memory."""

import pickle
import re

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


def _prefixes(saved: dict, model: dict) -> list[str]:
    """"" plus every prefix under which the model's keys appear in the saved dict: the model goodnight
    sees can be a submodule (model.rollout() calls self.net() directly) of the one that was saved."""
    out = [""]
    for mk in list(model)[:8]:
        for sk in saved:
            if sk.endswith("." + mk):
                p = sk[: -len(mk)]
                if p not in out:
                    out.append(p)
    return out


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
        whole = {_strip(k): v for k, v in sd.items() if isinstance(v, torch.Tensor)}
        fit = None  # the model (and prefix) this saved dict belongs to: a clean match first, then the largest overlap
        for name, model in models:
            for prefix in _prefixes(whole, model):
                saved = {k[len(prefix):]: v for k, v in whole.items() if k.startswith(prefix)}
                overlap = len(saved.keys() & model.keys()) / max(1, len(model))
                if overlap < CKPT_MATCH_MIN_OVERLAP:
                    continue
                where = ", ".join(x for x in (label, f"under '{prefix}'" if prefix else "") if x)
                report = {
                    "matched": f"{name} ({where})" if where else name,
                    "missing": sorted(model.keys() - saved.keys()),
                    "unexpected": sorted(saved.keys() - model.keys()),
                    "mismatched": [f"{k}: saved {_shape(saved[k])}, model {_shape(model[k])}"
                                   for k in sorted(saved.keys() & model.keys()) if saved[k].shape != model[k].shape],
                }
                problem = bool(report["missing"] or report["mismatched"])
                if fit is None or (not problem, overlap) > (not fit[0][0], fit[0][1]):
                    fit = ((problem, overlap), report)
        # across saved dicts a problem wins: a correct "model" entry must not hide a broken "ema"
        if fit is not None and (best is None or fit[0] > best[0]):
            best = fit
    if best is not None:
        row.update(best[1])
    return row


def read(path: str):
    """A --from-checkpoint file, which may come from anywhere: tensors only, never the unpickler."""
    if path.endswith(".safetensors"):
        return _load(path, "safetensors")[0]
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError as e:
        found = re.search(r"GLOBAL ([\w.]+)", str(e))
        what = f" such as {found.group(1)}" if found else ""
        raise ValueError(f"goodnight loads weights only from --from-checkpoint, and this file holds pickled "
                         f"objects{what}; save the model's state_dict alone and pass that file") from None


def load_into(obj, model: torch.nn.Module) -> str | None:
    """Load the saved dict that matches `model` cleanly (every key, every shape); its label, or None."""
    real = model.state_dict()
    mine = {_strip(k): k for k in real}
    for label, sd in _candidates(obj):
        whole = {_strip(k): v for k, v in sd.items() if isinstance(v, torch.Tensor)}
        for prefix in _prefixes(whole, {k: None for k in mine}):
            saved = {k[len(prefix):]: v for k, v in whole.items() if k.startswith(prefix)}
            if mine.keys() <= saved.keys() and all(saved[k].shape == real[mine[k]].shape for k in mine):
                model.load_state_dict({mine[k]: saved[k] for k in mine})
                where = ", ".join(x for x in (label, f"under '{prefix}'" if prefix else "") if x)
                return f"{type(model).__name__} ({where})" if where else type(model).__name__
    return None
