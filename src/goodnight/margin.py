"""LR margin: after a few normal steps, drive the learning rate to a multiple of the schedule's peak."""

import math

import torch.optim.optimizer as optimizer_hooks

from .thresholds import LR_DIVERGE_RATIO


def _get(group) -> float:
    return float(group["lr"])


def _set(group, value: float) -> None:
    if hasattr(group["lr"], "fill_"):  # a tensor LR (capturable or fused optimizers): keep the same tensor
        group["lr"].fill_(value)
    else:
        group["lr"] = value


class MarginDriver:
    """Steps [0, normal): the user's schedule. Then `ramp` steps going linearly from the scheduled LR to
    mult x peak, then `hold` steps there. The user's value goes back right after every step, so their
    scheduler, recursive ones included, never sees ours. peak None: each group's own LR is its peak."""

    def __init__(self, mult: float, peak: list[float] | None, normal: int, ramp: int, hold: int):
        self.mult, self.peak, self.normal, self.ramp, self.hold = mult, peak, normal, ramp, hold
        self.k = 0
        self.applied: list[list[float]] = []
        self._saved: list[float] = []
        self._handles: list = []

    def _pre(self, optimizer, args, kwargs):
        groups = optimizer.param_groups
        self._saved = [_get(g) for g in groups]
        i = self.k - self.normal
        if i >= 0:
            frac = min(1.0, (i + 1) / self.ramp)
            for n, g in enumerate(groups):
                user = self._saved[n]
                peak = self.peak[n] if self.peak and n < len(self.peak) else user
                _set(g, user + frac * (self.mult * peak - user))
        self.applied.append([_get(g) for g in groups])

    def _post(self, optimizer, args, kwargs):
        for g, v in zip(optimizer.param_groups, self._saved):
            _set(g, v)
        self.k += 1

    def install(self) -> None:
        self._handles = [optimizer_hooks.register_optimizer_step_pre_hook(self._pre),
                         optimizer_hooks.register_optimizer_step_post_hook(self._post)]

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []


def _median(xs: list[float]) -> float:
    s = sorted(xs)
    return s[len(s) // 2]


def diverged(pre: list[float], losses: list[float | None], ramp: int) -> tuple[bool, str | None]:
    """pre: losses of the last normal steps; losses: of the ramp and hold steps, in order."""
    for i, x in enumerate(losses):
        if x is not None and not math.isfinite(x):
            where = f"ramp step {i + 1}" if i < ramp else f"hold step {i - ramp + 1}"
            return True, f"loss became {x} at {where}"
    held = [x for x in losses[ramp:] if x is not None][-10:]
    base = [x for x in pre if x is not None]
    if held and base and _median(held) > LR_DIVERGE_RATIO * _median(base):
        return True, f"loss rose from {_median(base):.3g} to {_median(held):.3g}"
    return False, None
