"""LR margin: after a few normal steps, drive the learning rate to a multiple of the schedule's peak."""

import copy
import math
import random
import sys

import torch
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

    def _phase(self) -> tuple[float, int] | None:
        """(multiplier, step within the ramp and hold) of the coming step, or None for a normal step."""
        i = self.k - self.normal
        return (self.mult, i) if i >= 0 else None

    def _pre(self, optimizer, args, kwargs):
        groups = optimizer.param_groups
        self._saved = [_get(g) for g in groups]
        phase = self._phase()
        if phase is not None:
            mult, i = phase
            frac = min(1.0, (i + 1) / self.ramp)
            for n, g in enumerate(groups):
                user = self._saved[n]
                peak = self.peak[n] if self.peak and n < len(self.peak) else user
                _set(g, user + frac * (mult * peak - user))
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


def _clone(obj):
    if isinstance(obj, torch.Tensor):
        return obj.detach().to("cpu", copy=True)
    if isinstance(obj, dict):
        return {k: _clone(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_clone(v) for v in obj)
    return copy.deepcopy(obj)


class SnapshotDriver(MarginDriver):
    """One run for every multiplier: after the normal steps, a snapshot of the models, the optimizer,
    the schedulers, the GradScalers and the RNGs; after each multiplier's ramp and hold, all of it goes
    back. `objects()` gives (models, schedulers, scalers) as the run knows them at that moment."""

    def __init__(self, mults: list[float], peak: list[float] | None, normal: int, ramp: int, hold: int):
        super().__init__(mults[0], peak, normal, ramp, hold)
        self.mults = list(mults)
        self.objects = lambda: ([], [], [])
        self.done = 0  # branches run and undone
        self._snap = None

    def _phase(self):
        i = self.k - self.normal
        if i < 0:
            return None
        b, j = divmod(i, self.ramp + self.hold)
        return (self.mults[b], j) if b < len(self.mults) else None

    def _post(self, optimizer, args, kwargs):
        super()._post(optimizer, args, kwargs)
        i = self.k - self.normal
        if i == 0:
            self._take(optimizer)
        elif i > 0 and i % (self.ramp + self.hold) == 0 and i // (self.ramp + self.hold) <= len(self.mults):
            self._put_back()
            self.done += 1

    def _take(self, optimizer):
        models, scheds, scalers = self.objects()
        rng = {"torch": torch.get_rng_state(), "random": random.getstate()}
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            rng["cuda"] = torch.cuda.get_rng_state_all()
        if "numpy" in sys.modules:
            rng["numpy"] = sys.modules["numpy"].random.get_state()
        sd = optimizer.state_dict()
        # state to the CPU (it can be large); param_groups stay where they are: a capturable Adam's tensor LR lives on the GPU
        self._snap = {"opt": optimizer, "opt_state": {"state": _clone(sd["state"]), "param_groups": copy.deepcopy(sd["param_groups"])},
                      "models": [(m, _clone(m.state_dict())) for m in models],
                      "scheds": [(s, copy.deepcopy(s.state_dict())) for s in scheds],
                      "scalers": [(s, copy.deepcopy(s.state_dict())) for s in scalers], "rng": rng}

    def _put_back(self):
        snap = self._snap
        for m, sd in snap["models"]:
            m.load_state_dict(sd)
        # fresh copies every time: load_state_dict may keep the tensors it is given, and the next branch needs them
        snap["opt"].load_state_dict({"state": _clone(snap["opt_state"]["state"]),  # moved back to the parameters' device
                                     "param_groups": copy.deepcopy(snap["opt_state"]["param_groups"])})
        for s, sd in snap["scheds"]:
            s.load_state_dict(copy.deepcopy(sd))
        for s, sd in snap["scalers"]:
            s.load_state_dict(copy.deepcopy(sd))
        rng = snap["rng"]
        torch.set_rng_state(rng["torch"])
        random.setstate(rng["random"])
        if "cuda" in rng:
            torch.cuda.set_rng_state_all(rng["cuda"])
        if "numpy" in rng:
            sys.modules["numpy"].random.set_state(rng["numpy"])
        for m, _ in snap["models"]:
            for p in m.parameters():
                p.grad = None
        for g in snap["opt"].param_groups:
            for p in g["params"]:
                p.grad = None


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
    # a rise of (ratio - 1) times the loss's size: the same test for negative losses (NLL, flows)
    if held and base and _median(held) - _median(base) > (LR_DIVERGE_RATIO - 1) * abs(_median(base)):
        return True, f"loss rose from {_median(base):.3g} to {_median(held):.3g}"
    return False, None
