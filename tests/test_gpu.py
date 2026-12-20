"""What the CPU corpus cannot show. Runs with `pytest -m gpu` on a CUDA machine."""
import json
import os
import subprocess
import sys

import pytest
import torch

pytestmark = pytest.mark.gpu


def _goodnight(script, *options):
    env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
    proc = subprocess.run([sys.executable, "-m", "goodnight.cli", *options, str(script)], cwd=script.parent, env=env,
                          capture_output=True, text=True, timeout=600)
    return proc, json.loads((script.parent / "goodnight-report.json").read_text())


def _ids(rep, *levels):
    return [f["id"] for f in rep["findings"] if f["level"] in levels]


def test_amp_scaler_calibration_is_quiet(script):
    proc, rep = _goodnight(script("gpu_amp_scaler.py"))
    assert proc.returncode == 0 and not _ids(rep, "FAIL", "WARN"), proc.stdout


def test_fp16_causal_mask_is_not_near_the_limit(script):
    proc, rep = _goodnight(script("gpu_fp16_mask.py"))
    assert proc.returncode == 0 and not _ids(rep, "FAIL", "WARN"), proc.stdout


def test_cuda_memory_leak(script):
    proc, rep = _goodnight(script("gpu_memory_leak.py"), "--steps", "100000")
    # no DataLoader, so no epoch length: the same finding as a WARN with the epoch caveat (memory_grows)
    assert {"memory_runs_out", "memory_grows"} & set(_ids(rep, "FAIL", "WARN")), proc.stdout
    assert rep["probes"]["baseline"]["memory"]["kind"] == "cuda"


def test_snapshot_keeps_a_capturable_lr_on_its_device():
    from goodnight.margin import SnapshotDriver
    torch.manual_seed(0)
    model = torch.nn.Linear(4, 1).cuda()
    opt = torch.optim.Adam(model.parameters(), lr=torch.tensor(1e-3, device="cuda"), capturable=True)
    driver = SnapshotDriver([0.25, 2.0], None, normal=2, ramp=2, hold=2)
    driver.objects = lambda: ([model], [], [])
    driver.install()
    try:
        for _ in range(2 + 2 * 4 + 2):
            loss = model(torch.randn(8, 4, device="cuda")).pow(2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    finally:
        driver.remove()
    assert driver.done == 2
    lr = opt.param_groups[0]["lr"]
    assert isinstance(lr, torch.Tensor) and lr.device.type == "cuda", lr
