"""Frameworks that own the training loop: the run's length comes from their Trainer."""

import math
import sys

_TRAINERS = {"transformers.trainer": "HF Trainer", "lightning.pytorch.trainer.trainer": "Lightning Trainer",
             "pytorch_lightning.trainer.trainer": "Lightning Trainer"}


def _kind(obj) -> str | None:
    for cls in type(obj).__mro__:
        if cls.__name__ == "Trainer" and cls.__module__ in _TRAINERS:
            return _TRAINERS[cls.__module__]
    return None


def _total(trainer, kind: str) -> int | None:
    if kind == "HF Trainer":
        n = getattr(getattr(trainer, "state", None), "max_steps", 0)  # set before the loop starts
    else:
        n = trainer.estimated_stepping_batches  # inf when neither max_steps nor max_epochs bounds the run
    return int(n) if n and math.isfinite(n) and n > 0 else None


def total_from_stack() -> tuple[int, str] | None:
    """Called inside the first optimizer step: the Trainer running the loop is a local of a caller frame
    (HF's training loop runs as a Trainer method; Lightning's loops hold `.trainer`)."""
    f = sys._getframe(1)
    while f is not None:
        for name in ("self", "trainer"):
            obj = f.f_locals.get(name)
            if obj is None:
                continue
            for o in (obj, getattr(obj, "trainer", None) if type(obj).__module__.startswith(("lightning", "pytorch_lightning")) else None):
                kind = _kind(o) if o is not None else None
                if kind:
                    try:
                        total = _total(o, kind)
                    except Exception:  # noqa: BLE001  a framework's own property failing is not the script's problem
                        total = None
                    return (total, kind) if total else None
        f = f.f_back
    return None
