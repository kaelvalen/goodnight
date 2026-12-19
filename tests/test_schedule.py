import math

import torch
from torch.optim import lr_scheduler as S

from goodnight.schedule import SchedulerTap, describe, peak, total_steps


def opt2():
    m = torch.nn.Linear(4, 4)
    return torch.optim.AdamW([{"params": [m.weight], "lr": 1e-3}, {"params": [m.bias], "lr": 1e-2}])


def test_peak_warmup_cosine():
    opt = opt2()
    warm, total = 100, 1000
    sched = S.LambdaLR(opt, lambda s: s / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / (total - warm))))
    lrs, at = peak(sched, total)
    assert [round(x, 9) for x in lrs] == [1e-3, 1e-2] and at == 100
    assert sched.last_epoch == 0 and [g["lr"] for g in opt.param_groups] == [0.0, 0.0]


def test_total_steps_sources():
    assert total_steps(S.OneCycleLR(opt2(), max_lr=0.1, total_steps=500)) == (500, "OneCycleLR")
    assert total_steps(S.CosineAnnealingLR(opt2(), T_max=40)) == (40, "CosineAnnealingLR T_max")
    o = opt2()
    seq = S.SequentialLR(o, [S.LinearLR(o, total_iters=10), S.CosineAnnealingLR(o, T_max=90)], milestones=[10])
    assert total_steps(seq)[0] == 100
    assert total_steps(S.LambdaLR(opt2(), lambda s: 1.0)) == (None, None)


def test_schedule_per_epoch():
    tap = SchedulerTap()
    tap.install()
    try:
        opt = opt2()
        sched = S.CosineAnnealingLR(opt, T_max=30)
        for _ in range(50):  # the baseline's 50 optimizer steps, inside the first of 100-batch epochs
            opt.step()
    finally:
        tap.remove()
    d = describe(tap, opt_steps=50, train_len=100, cli_total=None)
    assert (d["per"], d["opt_per_sched"], d["total"], d["total_from"], d["peak_at"]) == \
        ("epoch", 100, 3000, "CosineAnnealingLR T_max", 0)
    assert d["kind"] == "CosineAnnealingLR" and d["peak"] == [1e-3, 1e-2] and d["sched_steps"] == 0
    assert describe(tap, opt_steps=50, train_len=100, cli_total=20000)["total"] == 20000


def test_schedule_per_step_and_none():
    tap = SchedulerTap()
    tap.install()
    try:
        opt = opt2()
        sched = S.OneCycleLR(opt, max_lr=[0.1, 0.2], total_steps=1000)
        for i in range(50):
            opt.step()
            if i < 49:  # goodnight stops the probe after the 50th optimizer step
                sched.step()
    finally:
        tap.remove()
    d = describe(tap, opt_steps=50, train_len=None, cli_total=None)
    assert (d["per"], d["opt_per_sched"], d["total"], d["total_from"]) == ("step", 1.0, 1000, "OneCycleLR")
    assert abs(d["peak"][0] - 0.1) < 1e-9 and 250 <= d["peak_at"] <= 300
    empty = SchedulerTap()
    d = describe(empty, opt_steps=50, train_len=10, cli_total=None)
    assert d["kind"] is None and d["total"] is None and d["peak"] is None


def test_sequential_is_one_schedule():
    tap = SchedulerTap()
    tap.install()
    try:
        o = opt2()
        seq = S.SequentialLR(o, [S.LinearLR(o, start_factor=0.1, total_iters=10), S.CosineAnnealingLR(o, T_max=90)],
                             milestones=[10])
        for _ in range(5):
            o.step()
            seq.step()
    finally:
        tap.remove()
    d = describe(tap, opt_steps=5, train_len=None, cli_total=None)
    assert d["kind"] == "SequentialLR" and d["sched_steps"] == 5 and d["total"] == 100 and d["peak_at"] == 10


def test_schedule_per_short_epoch():
    """Epochs shorter than the baseline (NCAMGP: 16 batches, T_max=epochs): stepped 3 times in 50 steps."""
    tap = SchedulerTap()
    tap.install()
    try:
        opt = opt2()
        sched = S.CosineAnnealingLR(opt, T_max=90)
        for i in range(1, 51):
            opt.step()
            if i % 16 == 0:
                sched.step()
    finally:
        tap.remove()
    d = describe(tap, opt_steps=50, train_len=16, cli_total=None)
    assert (d["per"], d["opt_per_sched"], d["total"], d["peak_at"]) == ("epoch", 16, 1440, 48)


def test_schedule_unread():
    """Two schedulers stepped by hand (warmup, then cosine), or an LR set by hand: no total, no peak."""
    tap = SchedulerTap()
    tap.install()
    try:
        opt = opt2()
        warm = S.LinearLR(opt, start_factor=0.01, total_iters=500)
        cos = S.CosineAnnealingLR(opt, T_max=20000)
        for i in range(50):
            opt.step()
            (warm if i < 500 else cos).step()
    finally:
        tap.remove()
    d = describe(tap, opt_steps=50, train_len=None, cli_total=None, lr_changed=True)
    assert (d["kind"], d["total"], d["peak"]) == ("several", None, None) and d["unread"]
    empty = SchedulerTap()
    d = describe(empty, opt_steps=50, train_len=10, cli_total=None, lr_changed=True)
    assert d["unread"] == "the learning rate changes without a scheduler (set by hand)"
    assert describe(empty, opt_steps=50, train_len=10, cli_total=None)["unread"] is None
