import copy
import math

import pytest
import torch

from goodnight.checks import margin_findings
from goodnight.margin import MarginDriver, SnapshotDriver, diverged
from goodnight.session import margin_mode


def test_driver_ramps_and_restores():
    torch.manual_seed(0)
    w, b = torch.nn.Parameter(torch.randn(4)), torch.nn.Parameter(torch.randn(4))
    lr_head = torch.tensor(1e-3)
    opt = torch.optim.Adam([{"params": [w], "lr": 1e-5}, {"params": [b], "lr": lr_head}], foreach=False)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=100)
    twin_opt = torch.optim.SGD([{"params": [torch.zeros(1, requires_grad=True)], "lr": 1e-5},
                                {"params": [torch.zeros(1, requires_grad=True)], "lr": 1e-3}])
    twin = torch.optim.lr_scheduler.CosineAnnealingLR(twin_opt, T_max=100)
    driver = MarginDriver(2.0, [1e-5, 1e-3], normal=2, ramp=4, hold=3)
    driver.install()
    try:
        for _ in range(9):
            (w.sum() + b.sum()).backward()
            opt.step()
            sched.step()
            twin_opt.step()
            twin.step()
            assert [float(g["lr"]) for g in opt.param_groups] == pytest.approx([g["lr"] for g in twin_opt.param_groups])
    finally:
        driver.remove()
    assert opt.param_groups[1]["lr"] is lr_head
    applied = driver.applied
    assert applied[0] == pytest.approx([1e-5, 1e-3]) and applied[1][0] < 1.01e-5  # normal steps: the schedule's own
    assert applied[5] == pytest.approx([2e-5, 2e-3]) and applied[8] == pytest.approx([2e-5, 2e-3])
    assert applied[2][1] < applied[3][1] < applied[4][1] < applied[5][1]


def test_diverged():
    pre = [1.0, 0.9, 1.1, 1.0, 0.95]
    ok, why = diverged(pre, [1.0] * 20 + [3.6] * 10, ramp=20)
    assert ok and why == "loss rose from 1 to 3.6"
    ok, why = diverged(pre, [1.0] * 6 + [math.nan], ramp=20)
    assert ok and why == "loss became nan at ramp step 7"
    ok, why = diverged(pre, [1.0] * 22 + [math.inf], ramp=20)
    assert ok and why == "loss became inf at hold step 3"
    assert diverged(pre, [1.0 + 0.3 * (-1) ** i for i in range(50)], ramp=20) == (False, None)
    nll = [-2.98] * 5  # a Gaussian NLL: negative, and falling is good
    assert diverged(nll, [-3.02] * 50, ramp=20) == (False, None)
    ok, why = diverged(nll, [-2.98] * 20 + [7.0] * 30, ramp=20)
    assert ok and why == "loss rose from -2.98 to 7"


def branch(mult, bad, reason="loss rose from 1 to 9"):
    return {"mult": mult, "mode": "replay", "diverged": bad, "reason": reason if bad else None}


def test_margin_judgement():
    sched = {"kind": "LambdaLR", "peak": [0.3], "peak_at": 2000}
    [f] = margin_findings([branch(0.25, False), branch(1.0, False), branch(2.0, True)], sched)
    assert (f.level, f.id) == ("WARN", "lr_margin") and f.title == "Thin learning-rate margin: stable at the peak, diverges at 2x"
    assert "peak learning rate 0.3, reached at step 2000" in f.evidence and "at 2x: loss rose from 1 to 9" in f.evidence
    [f] = margin_findings([branch(0.25, False), branch(1.0, True)], sched)
    assert f.title == "Training diverges at the schedule's peak learning rate"
    [f] = margin_findings([branch(0.25, True)], sched)
    assert (f.level, f.id) == ("UNSEEN", "lr_margin_inconclusive")
    assert margin_findings([branch(m, False) for m in (0.25, 1.0, 2.0)], sched) == []
    [f] = margin_findings([branch(2.0, True)], {"kind": None, "peak": None})
    assert f.title == "Thin learning-rate margin: stable at its learning rate, diverges at 2x"


def _loop(n, driver=None):
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=50)
    if driver is not None:
        driver.objects = lambda: ([model], [sched], [])
        driver.install()
    try:
        for _ in range(n):
            x = torch.randn(16, 4)
            loss = model(x).pow(2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    finally:
        if driver is not None:
            driver.remove()
    return model, opt, sched


def test_snapshot_restores():
    driver = SnapshotDriver([0.25, 2.0], None, normal=2, ramp=2, hold=2)
    model, opt, sched = _loop(2 + 2 * 4, driver)
    rng = torch.rand(1)
    ref_model, ref_opt, ref_sched = _loop(2)
    assert torch.equal(rng, torch.rand(1))
    assert driver.done == 2 and len(driver.applied) == 10
    for a, b in zip(model.parameters(), ref_model.parameters()):
        assert torch.equal(a, b)
    for pa, pb in zip(model.parameters(), ref_model.parameters()):
        sa, sb = opt.state[pa], ref_opt.state[pb]
        assert all(torch.equal(sa[k], sb[k]) for k in ("exp_avg", "exp_avg_sq", "step"))
    assert sched.last_epoch == ref_sched.last_epoch and opt.param_groups[0]["lr"] == ref_opt.param_groups[0]["lr"]
    assert all(p.grad is None for p in model.parameters())


def test_mode_choice():
    assert margin_mode(startup=120, step_s=0.5, remaining=300) == "snapshot"
    assert margin_mode(startup=2, step_s=0.5, remaining=300) == "replay"
    assert margin_mode(startup=280, step_s=0.5, remaining=300) is None


def test_stalled_scaler_is_divergence():
    from goodnight.runner import _branches
    steps = [{"loss": 1.0}] * 15  # 10 normal steps, then the scale collapsed after 5 ramp steps
    [b] = _branches([2.0], steps, {"status": "ok", "error": None}, "replay", stalled=True)
    assert b["diverged"] and "GradScaler skipped every optimizer step after step 15" in b["reason"]
    assert _branches([2.0], steps, {"status": "ok", "error": None}, "replay") == []


def test_recorder_stops_a_stalled_scaler():
    from goodnight.instruments import Recorder, StopProbe
    w = torch.nn.Parameter(torch.ones(4))
    opt = torch.optim.SGD([w], lr=0.1)
    scaler = torch.amp.GradScaler("cpu")
    rec = Recorder(100, None, None, ())
    rec.stall_limit = 5
    with pytest.raises(StopProbe):
        with rec:
            for _ in range(50):
                opt.zero_grad()
                scaler.scale((w * float("inf")).sum()).backward()
                scaler.step(opt)
                scaler.update()
    assert rec.stalled and rec.steps == []


def test_inconclusive_hint_knows_the_checkpoint():
    [f] = margin_findings([branch(0.25, True)], {"kind": "LambdaLR", "peak": [0.3], "peak_at": 2000}, from_checkpoint=True)
    assert "even a quarter of the peak learning rate diverged from the checkpoint's weights" in f.title
    assert not any("--from-checkpoint" in e for e in f.evidence)


def run(mult, pre, held):
    """A branch that did not diverge: 20 ramp steps, then 30 held at `held`."""
    return {"mult": mult, "mode": "replay", "diverged": False, "reason": None, "pre": [pre] * 5, "pre_loss": pre,
            "losses": [pre] * 20 + [held] * 30}


def test_a_branch_stuck_at_chance_while_a_quarter_learns_is_a_warning():
    # broken_lr_collapse.py: 0.25x falls from 4.29 to 3.15, 1x and 2x stay at ln 64 = 4.16 all night
    sched = {"kind": "LambdaLR", "peak": [0.06], "peak_at": 1000}
    [f] = margin_findings([run(0.25, 4.29, 3.15), run(1.0, 4.29, 4.12), run(2.0, 4.29, 4.16)], sched, classes=64)
    assert (f.level, f.id) == ("WARN", "lr_margin") and f.title == "Training stalls at the schedule's peak learning rate"
    assert "at 1x: the loss stays at 4.12 while at 0.25x it falls to 3.15" in f.evidence
    assert "4.12 is chance level for 64 classes (ln 64 = 4.16)" in f.evidence


def test_a_stall_at_2x_only_is_a_thin_margin():
    sched = {"kind": "LambdaLR", "peak": [0.03], "peak_at": 1000}
    [f] = margin_findings([run(0.25, 4.3, 3.3), run(1.0, 4.3, 3.0), run(2.0, 4.3, 4.1)], sched)
    assert f.title == "Thin learning-rate margin: stable at the peak, stalls at 2x"
    assert not any("chance level" in e for e in f.evidence)


def test_slower_but_real_progress_is_not_a_stall():
    # healthy_transformer_warmup.py: 2x makes 0.63 of the quarter's progress, and the full run is fine
    sched = {"kind": "LambdaLR", "peak": [0.02], "peak_at": 1000}
    assert margin_findings([run(0.25, 4.33, 3.47), run(1.0, 4.33, 3.19), run(2.0, 4.33, 3.79)], sched, classes=64) == []
    # a quarter that barely learned gives nothing to compare with
    assert margin_findings([run(0.25, 4.33, 4.0), run(1.0, 4.33, 4.33)], sched) == []
