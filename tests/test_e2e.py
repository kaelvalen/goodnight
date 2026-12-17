import json

import pytest
from conftest import run_goodnight

from goodnight.cli import parse_budget


def test_healthy_is_safe(script):
    proc, rep = run_goodnight(str(script("healthy_loop.py")))
    assert proc.returncode == 0 and rep["verdict"] == "Safe to sleep."
    assert proc.stdout.rstrip().endswith("Safe to sleep.")
    assert "Checked 50 optimizer steps" in proc.stdout and rep["checked"]["steps"] == 50


@pytest.mark.parametrize("name,fid,needle", [
    ("dead_head.py", "dead_param", "head.weight"),
    ("detached_encoder.py", "dead_param", "enc."),
    ("nan_loss.py", "nonfinite", "step 5"),
    ("crash_at_step3.py", "crash", "crash_at_step3.py:"),
])
def test_failures(script, name, fid, needle):
    proc, rep = run_goodnight(str(script(name)))
    assert proc.returncode == 1 and rep["verdict"] == "Don't go to bed yet."
    f = next(f for f in rep["findings"] if f["id"] == fid)
    assert needle in json.dumps(f)


def test_old_files_byte_identical(script):
    s = script("overwrite_ckpt.py")
    d = s.parent
    (d / "ckpt").mkdir()
    (d / "ckpt/latest.pt").write_bytes(b"real run")
    (d / "ckpt/old.pt").write_bytes(b"old")
    (d / "train.log").write_text("yesterday\n")
    before = {p: p.read_bytes() for p in d.rglob("*") if p.is_file()}
    proc, rep = run_goodnight(str(s))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert {p: p.read_bytes() for p in before} == before
    assert not (d / "ckpt/tmp.pt").exists()
    assert rep["protected"]["redirected"] >= 1 and rep["protected"]["skipped_deletes"] == 1


def test_chdir_relative_save(script):
    s = script("chdir_save.py")
    (s.parent / "out").mkdir()
    (s.parent / "out/model.pt").write_bytes(b"keep")
    proc, _ = run_goodnight(str(s))
    assert proc.returncode == 0 and (s.parent / "out/model.pt").read_bytes() == b"keep"


def test_backstop_catches_a_hole(script):
    s = script("raw_os_write.py")
    (s.parent / "notes.txt").write_text("mine")
    proc, rep = run_goodnight(str(s))
    assert proc.returncode == 2 and "notes.txt" in rep["goodnight_error"]
    assert rep["verdict"] == "goodnight could not check this run."


def test_hub_upload_blocked(script, fakes_on_path):
    s = script("hub_upload.py")
    proc, rep = run_goodnight(str(s))
    assert not (s.parent / "UPLOADED").exists()
    assert any(f["id"] == "upload_blocked" for f in rep["findings"]) and proc.returncode == 0


def test_script_args_untouched(script):
    proc, _ = run_goodnight(str(script("echo_args.py")), "--budget", "3", "--lr", "1e-3")
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_nothing_checked_is_not_safe(script):  # anti-goal: no false comfort
    proc, rep = run_goodnight(str(script("no_optimizer.py")))
    assert proc.returncode == 2 and rep["verdict"] == "goodnight could not check this run."


def test_parse_budget():
    assert [parse_budget(s) for s in ("90s", "8m", "1h", "45")] == [90, 480, 3600, 45]
