"""The user's learning-rate schedule: how long the run is and where the learning rate peaks."""

import copy
import warnings

import torch
from torch.optim import lr_scheduler as S

from .thresholds import SCHED_HORIZON


class SchedulerTap:
    """Finds the schedulers the script builds and counts how often they step."""

    def __init__(self):
        self.schedulers: list = []
        self.sched_steps = 0
        self._restore: list = []

    def install(self) -> None:
        tap = self
        # SequentialLR and ChainedScheduler do not call LRScheduler.__init__: wrapped on their own
        for cls in (S.LRScheduler, S.ReduceLROnPlateau, S.SequentialLR, S.ChainedScheduler):
            real_init, real_step = cls.__init__, cls.step

            def gn_init(sched, *args, _real=real_init, **kwargs):
                _real(sched, *args, **kwargs)
                if sched in tap.schedulers:  # a subclass whose __init__ calls its parent's
                    return
                # SequentialLR and ChainedScheduler build their children first: keep the outermost one
                inner = getattr(sched, "_schedulers", ())
                tap.schedulers = [s for s in tap.schedulers if s not in inner] + [sched]

            def gn_step(sched, *args, _real=real_step, **kwargs):
                if tap.schedulers and sched is tap.schedulers[-1]:
                    tap.sched_steps += 1
                return _real(sched, *args, **kwargs)

            cls.__init__, cls.step = gn_init, gn_step
            self._restore += [(cls, "__init__", real_init), (cls, "step", real_step)]

    def remove(self) -> None:
        for cls, name, real in self._restore:
            setattr(cls, name, real)
        self._restore = []


def total_steps(sched) -> tuple[int | None, str | None]:
    """Length of the schedule in scheduler steps, when the scheduler knows it."""
    if isinstance(sched, S.OneCycleLR):
        return int(sched.total_steps), "OneCycleLR"
    if isinstance(sched, S.CosineAnnealingLR):
        return int(sched.T_max), "CosineAnnealingLR T_max"
    if isinstance(sched, S.SequentialLR):
        last, src = total_steps(sched._schedulers[-1])
        return (sched._milestones[-1] + last, f"SequentialLR, {src}") if last is not None else (None, None)
    return None, None


def peak(sched, horizon: int) -> tuple[list[float], int]:
    """Per-group peak LRs and the scheduler step where group 0 peaks, from a copy stepped on a dummy optimizer."""
    opt = sched.optimizer
    now = [float(g["lr"]) for g in opt.param_groups]
    try:
        dummy = torch.optim.SGD([{**{k: v for k, v in g.items() if k != "params"},
                                  "params": [torch.zeros(1, requires_grad=True)]} for g in opt.param_groups])
        twin = copy.deepcopy(sched, {id(opt): dummy})
        best, at = now, 0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for s in range(1, horizon + 1):
                twin.step()
                lrs = [float(g["lr"]) for g in dummy.param_groups]
                if lrs[0] > best[0]:
                    best, at = lrs, s
        return best, at
    except Exception:  # noqa: BLE001  a scheduler that cannot be copied: its current LR is all we know
        return now, 0


def describe(tap: SchedulerTap, opt_steps: int, train_len: int | None, cli_total: int | None,
             lr_changed: bool = False, external: tuple[int, str] | None = None) -> dict:
    out = _describe(tap, opt_steps, train_len, cli_total, lr_changed)
    if out["total"] is None and external and not out["unread"]:
        out["total"], out["total_from"] = external  # a framework's Trainer (HF, Lightning): optimizer steps
    return out


def _describe(tap: SchedulerTap, opt_steps: int, train_len: int | None, cli_total: int | None,
              lr_changed: bool) -> dict:
    """measures["schedule"]: positions and totals in optimizer steps. "unread": the learning rate changes
    in a way goodnight cannot read ahead (several schedulers, or set by hand)."""
    out = {"kind": None, "sched_steps": tap.sched_steps, "opt_per_sched": None, "per": None, "total": cli_total,
           "total_from": "--steps" if cli_total else None, "peak": None, "peak_at": None, "lr_now": None,
           "unread": None}
    steppable = [s for s in tap.schedulers if not isinstance(s, S.ReduceLROnPlateau)]
    if len(steppable) > 1:
        out["kind"], out["unread"] = "several", "the script builds several schedulers"
        return out
    if not steppable:
        if lr_changed:
            out["unread"] = "the learning rate changes without a scheduler (set by hand)"
        return out
    sched = steppable[-1]
    out["kind"] = type(sched).__name__
    out["lr_now"] = [float(g["lr"]) for g in sched.optimizer.param_groups]
    if tap.sched_steps >= 2:
        r = opt_steps / tap.sched_steps
        # the probe stops right after the last optimizer step, before the script's scheduler.step()
        if train_len and r > 1.5 and abs(r - train_len) <= 0.1 * train_len:
            out["per"], out["opt_per_sched"] = "epoch", train_len  # stepped at each end of a short epoch
        else:
            out["per"], out["opt_per_sched"] = "step", round(r) if r >= 0.9 and abs(r - round(r)) < 0.1 * round(r) else r
    elif lr_changed and tap.sched_steps == 0:  # the LR moved while the scheduler did not: something else sets it
        out["unread"] = "the learning rate changes without its scheduler stepping (set by hand)"
        return out
    elif train_len:
        out["per"], out["opt_per_sched"] = "epoch", train_len  # stepped at most once in the baseline: per epoch
    sched_total, src = total_steps(sched)
    if cli_total is None and sched_total is not None and out["opt_per_sched"]:
        out["total"], out["total_from"] = round(sched_total * out["opt_per_sched"]), src
    remaining = sched_total - sched.last_epoch if sched_total is not None else SCHED_HORIZON
    lrs, at = peak(sched, max(0, min(remaining, SCHED_HORIZON)))
    out["peak"] = lrs
    out["peak_at"] = round((sched.last_epoch + at) * (out["opt_per_sched"] or 1))
    return out
