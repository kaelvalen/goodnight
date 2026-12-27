import json
import os
import subprocess
import sys
from pathlib import Path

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
    ("nograd_encoder.py", "dead_param", "enc."),
    ("nan_loss.py", "nonfinite", "step 5"),
    ("crash_at_step3.py", "crash", "crash_at_step3.py:"),
])
def test_failures(script, name, fid, needle):
    proc, rep = run_goodnight(str(script(name)))
    assert proc.returncode == 1 and rep["verdict"] == "Don't go to bed yet."
    f = next(f for f in rep["findings"] if f["id"] == fid)
    assert needle in json.dumps(f)


def test_unused_pooler_warns_and_sleeps(script):
    proc, rep = run_goodnight(str(script("unused_pooler.py")))
    assert proc.returncode == 0 and rep["verdict"] == "Safe to sleep."
    [f] = [f for f in rep["findings"] if f["id"].startswith("dead_param")]
    assert f["id"] == "dead_param_unused" and "pooler.0.weight" in json.dumps(f)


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


# final review fixes

def test_blocked_before_first_step_is_not_safe(script, fakes_on_path):
    proc, rep = run_goodnight(str(script("hub_before_training.py")))
    assert proc.returncode == 2 and rep["verdict"] == "goodnight could not check this run."


def test_shutil_copy_into_new_and_existing_paths(script):
    s = script("copy_config.py")
    d = s.parent
    (d / "config.yaml").write_text("lr: 1\n")
    (d / "secret.key").write_text("key")
    os.chmod(d / "secret.key", 0o600)
    st = (d / "secret.key").stat()
    proc, rep = run_goodnight(str(s))
    assert proc.returncode == 0, proc.stdout
    after = (d / "secret.key").stat()
    assert (d / "secret.key").read_text() == "key"
    assert (after.st_mode, after.st_mtime_ns) == (st.st_mode, st.st_mtime_ns)
    assert not (d / "out" / "config.yaml").exists()


def test_new_dirs_and_markers_do_not_stay(script):
    s = script("dirs_and_marker.py")
    d = s.parent
    (d / "runs" / "run_old").mkdir(parents=True)
    (d / "runs" / "run_old" / "w.pt").write_bytes(b"w")
    proc, _ = run_goodnight(str(s))
    assert proc.returncode == 0, proc.stdout
    assert not (d / "DONE").exists() and not (d / "runs" / "run_new").exists()
    assert (d / "runs" / "run_old" / "w.pt").read_bytes() == b"w"


def test_archive_module_writers_are_redirected(script):
    s = script("archive_writers.py")
    d = s.parent
    (d / "config.yaml").write_text("lr: 1\n")
    proc, _ = run_goodnight(str(s))
    assert proc.returncode == 0, proc.stdout
    assert (d / "config.yaml").read_text() == "lr: 1\n" and not (d / "snapshot.xz").exists()


def test_a_script_sees_its_own_redirected_checkpoint(script):
    s = script("checks_own_checkpoint.py")
    proc, rep = run_goodnight(str(s))
    assert proc.returncode == 0 and not any(f["id"] == "crash" for f in rep["findings"]), proc.stdout
    assert not (s.parent / "last.pt").exists()


def test_rmtree_keeps_an_old_file_the_script_rewrote(script):
    s = script("rewrite_then_rmtree.py")
    old = s.parent / "runs" / "old"
    old.mkdir(parents=True)
    (old / "w.pt").write_bytes(b"yesterday")
    proc, _ = run_goodnight(str(s))
    assert (old / "w.pt").read_bytes() == b"yesterday", proc.stdout


def test_experiment_trackers_stay_local(script, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://tracking.example:5000")
    proc, rep = run_goodnight(str(script("trackers_local.py")))
    assert proc.returncode == 0 and not any(f["id"] == "crash" for f in rep["findings"]), proc.stdout


def test_python_floor_is_311():  # 3.10 is end of life and its pathlib bypasses the sandbox
    import tomllib
    from pathlib import Path
    meta = tomllib.loads((Path(__file__).parent.parent / "pyproject.toml").read_text())
    assert meta["project"]["requires-python"] == ">=3.11"


def test_budget_without_value(tmp_path):
    import subprocess
    import sys
    proc = subprocess.run([sys.executable, "-m", "goodnight.cli", "--budget"], capture_output=True, text=True)
    assert proc.returncode == 2 and "--budget needs a value, like 8m" in proc.stderr


@pytest.mark.parametrize("name,fid", [("broken_init_logits.py", "initial_loss"), ("broken_slow_loader.py", "loader_bottleneck")])
def test_task2_warnings(script, name, fid):
    proc, rep = run_goodnight(str(script(name)))
    assert fid in [f["id"] for f in rep["findings"] if f["level"] == "WARN"], proc.stdout


@pytest.mark.parametrize("name", ["healthy_classifier.py", "healthy_dict_batches.py"])
def test_task2_healthy(script, name):
    proc, rep = run_goodnight(str(script(name)))
    assert proc.returncode == 0 and not [f for f in rep["findings"] if f["level"] in ("FAIL", "WARN")], proc.stdout
    assert rep["probes"]["baseline"]["loss_fn"]["fn"] == "cross_entropy"


@pytest.mark.parametrize("name,level,fid", [("broken_leak_channel.py", "WARN", "leak"),
                                            ("broken_zero_channel.py", "WARN", "constant_input"),
                                            ("broken_tail_sample.py", "WARN", "tail_nonfinite"),
                                            ("broken_bn_tiny_batch.py", "WARN", "train_eval")])
def test_task3_findings(script, name, level, fid):
    proc, rep = run_goodnight(str(script(name)))
    assert fid in [f["id"] for f in rep["findings"] if f["level"] == level], proc.stdout


@pytest.mark.parametrize("name", ["healthy_autoencoder.py", "healthy_bn_dropout.py"])
def test_task3_healthy(script, name):
    proc, rep = run_goodnight(str(script(name)))
    assert proc.returncode == 0 and not [f for f in rep["findings"] if f["level"] in ("FAIL", "WARN")], proc.stdout


def test_clamp_line(script):
    proc, rep = run_goodnight(str(script("broken_clamp_grad.py")))
    [f] = [f for f in rep["findings"] if f["id"] == "clamp_saturates"]
    assert f["where"].startswith("broken_clamp_grad.py:") and "so their gradient is zero" in f["evidence"][0]
    assert "outside [0, 1]" in f["evidence"][0]


@pytest.mark.parametrize("name", ["healthy_masked_attention.py", "healthy_compile.py"])
def test_task4_healthy(script, name):
    proc, rep = run_goodnight(str(script(name)))
    assert proc.returncode == 0 and not [f for f in rep["findings"] if f["level"] in ("FAIL", "WARN")], proc.stdout


def test_epoch_end_crash(script):
    proc, rep = run_goodnight(str(script("broken_epoch_end_crash.py")))
    [f] = [f for f in rep["findings"] if f["id"] == "crash"]
    assert f["title"].startswith("The script crashed at the end of an epoch: KeyError") and f["where"].endswith(":21")


def test_ckpt_mismatch(script):
    proc, rep = run_goodnight(str(script("broken_ckpt_mismatch.py")))
    [f] = [f for f in rep["findings"] if f["id"] == "ckpt_mismatch"]
    assert f["level"] == "FAIL" and any("body.weight: saved (32, 16), model (64, 16)" in e for e in f["evidence"])


def test_healthy_epochs_ckpt(script):
    s = script("healthy_epochs_ckpt.py")
    (s.parent / "checkpoints").mkdir()
    (s.parent / "checkpoints" / "last.pt").write_bytes(b"old run")
    proc, rep = run_goodnight(str(s))
    assert proc.returncode == 0 and not [f for f in rep["findings"] if f["level"] in ("FAIL", "WARN")], proc.stdout
    se = rep["probes"]["short_epoch"]
    assert se["epochs"] == 2 and len(se["roundtrip"]) == 1 and se["roundtrip"][0]["ok"]
    assert (s.parent / "checkpoints" / "last.pt").read_bytes() == b"old run"


@pytest.mark.parametrize("name,fid", [("healthy_rare_ckpt.py", "no_checkpoint"), ("healthy_cycle_loader.py", "no_epoch_boundary")])
def test_short_epoch_unseen(script, name, fid):
    proc, rep = run_goodnight(str(script(name)))
    assert proc.returncode == 0 and fid in [f["id"] for f in rep["findings"] if f["level"] == "UNSEEN"], proc.stdout
    assert not [f for f in rep["findings"] if f["level"] in ("FAIL", "WARN")], proc.stdout


def test_cannot_overfit(script):
    proc, rep = run_goodnight(str(script("broken_cannot_overfit.py")))
    assert "cannot_overfit" in [f["id"] for f in rep["findings"] if f["level"] == "WARN"], proc.stdout


@pytest.mark.parametrize("name,unseen", [("healthy_warmup.py", "overfit_not_applicable"), ("healthy_classifier.py", None),
                                         ("healthy_loop.py", "overfit_not_applicable"), ("healthy_cycle_loader.py", None)])
def test_overfit_healthy(script, name, unseen):
    proc, rep = run_goodnight(str(script(name)))
    assert not [f for f in rep["findings"] if f["level"] in ("FAIL", "WARN")], proc.stdout
    if unseen:
        assert unseen in [f["id"] for f in rep["findings"] if f["level"] == "UNSEEN"], proc.stdout


def test_cli_steps():
    from goodnight.cli import _parse
    target, _, _ = _parse(["--steps", "20000", "train.py", "--lr", "3"])
    assert target.steps == 20000 and target.args == ["--lr", "3"]
    for bad in (["--steps"], ["--steps", "lots", "train.py"]):
        proc = subprocess.run([sys.executable, "-m", "goodnight.cli", *bad], capture_output=True, text=True)
        assert proc.returncode == 2 and "--steps needs a whole number, like 20000" in proc.stderr


@pytest.mark.parametrize("name,level,fid", [("broken_memory_leak.py", "FAIL", "memory_runs_out"),
                                            ("broken_scaler_falling.py", "WARN", "scaler_falling"),
                                            ("broken_fp16_activation.py", "WARN", "fp16_near_limit")])
def test_slopes(script, name, level, fid):
    proc, rep = run_goodnight(str(script(name)))
    assert fid in [f["id"] for f in rep["findings"] if f["level"] == level], proc.stdout
    if fid == "fp16_near_limit":
        [f] = [f for f in rep["findings"] if f["id"] == fid]
        assert f["where"].endswith(":13"), f


def test_amp_that_settles_is_quiet(script):
    proc, rep = run_goodnight(str(script("healthy_amp_settles.py")))
    assert not [f for f in rep["findings"] if f["level"] in ("FAIL", "WARN")], proc.stdout
    assert any(r[2] < r[1] for r in rep["probes"]["baseline"]["scaler"]), rep["probes"]["baseline"]["scaler"][:5]


def test_step_gated_listed(script):
    proc, rep = run_goodnight(str(script("broken_step_gated.py")))
    [f] = [f for f in rep["findings"] if f["id"] == "step_gated"]
    assert f["level"] == "UNSEEN" and f["where"] == "broken_step_gated.py:16" and "if it > 1500:" in f["title"], f
    proc, rep = run_goodnight(str(script("healthy_classifier.py")))
    assert "step_gated" not in [f["id"] for f in rep["findings"]], proc.stdout


def test_work_at_risk_e2e(script):
    proc, rep = run_goodnight(str(script("broken_no_checkpoint_long.py")))
    assert "work_at_risk" in [f["id"] for f in rep["findings"] if f["level"] == "WARN"], proc.stdout
    assert "The full run: 10000000 steps (OneCycleLR), about" in proc.stdout
    proc, rep = run_goodnight(str(script("healthy_onecycle_ckpt.py")))
    assert not [f for f in rep["findings"] if f["level"] in ("FAIL", "WARN")], proc.stdout
    assert rep["forecast"]["ckpt_every_s"] and rep["forecast"]["eta_s"] > 1800, rep["forecast"]


def test_lr_margin_e2e(script):
    proc, rep = run_goodnight(str(script("broken_lr_peak.py")))
    [f] = [f for f in rep["findings"] if f["id"] == "lr_margin"]
    assert f["level"] == "WARN" and f["title"] == "Training diverges at the schedule's peak learning rate", proc.stdout
    assert "peak learning rate 0.3, reached at step 1999" in f["evidence"], f
    for name in ("healthy_param_groups.py", "healthy_warmup.py"):
        proc, rep = run_goodnight(str(script(name)))
        assert not [f for f in rep["findings"] if f["level"] in ("FAIL", "WARN")], proc.stdout
        assert "LR margin 2x" in rep["checked"]["probes"], proc.stdout


def test_cli_from_checkpoint(tmp_path):
    proc = subprocess.run([sys.executable, "-m", "goodnight.cli", "--from-checkpoint", str(tmp_path / "nope.pt"),
                           "train.py"], capture_output=True, text=True)
    assert proc.returncode == 2 and "--from-checkpoint: no such file" in proc.stderr


def test_margin_snapshot_when_startup_is_slow(script):
    from goodnight.session import Target, run_session
    s = script("healthy_slow_startup.py")
    # no DataLoader: only the margin follows the baseline. ~70 s left: three 25 s replays (90 s) do not fit, one run does
    rep = run_session(Target(s, None, [], s.parent), budget_s=100)
    levels = {f.id: f.level for f in rep.findings}
    assert levels.get("lr_margin_snapshot") == "UNSEEN", rep.findings
    assert not [f for f in rep.findings if f.level in ("FAIL", "WARN")], rep.findings
    assert [b["mult"] for b in rep.probes["lr_margin_snapshot"]["branches"]] == [0.25, 1.0, 2.0]


def test_margin_from_checkpoint(script, tmp_path):
    import torch

    from goodnight.session import Target, run_session
    s = script("broken_lr_peak.py")
    torch.manual_seed(1)
    model = torch.nn.Linear(16, 1)  # trained at a safe rate: the run's weights after warmup
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    x = torch.randn(4096, 16) * 3
    y = x @ torch.randn(16, 1)
    for _ in range(300):
        loss = torch.nn.functional.mse_loss(model(x[:64]), y[:64])
        opt.zero_grad()
        loss.backward()
        opt.step()
    torch.save({"model": model.state_dict(), "step": 2000}, tmp_path / "step2000.pt")
    rep = run_session(Target(s, None, [], s.parent, from_checkpoint=str(tmp_path / "step2000.pt")), budget_s=480)
    [f] = [f for f in rep.findings if f.id == "lr_margin"]
    assert f.level == "WARN", rep.findings
    modes = {b["mode"] for k, m in rep.probes.items() if k.startswith("lr_margin") for b in m["branches"]}
    assert modes == {"checkpoint"}
    torch.save({"model": torch.nn.Linear(8, 1).state_dict()}, tmp_path / "other.pt")
    rep = run_session(Target(s, None, [], s.parent, from_checkpoint=str(tmp_path / "other.pt")), budget_s=480)
    assert "holds no state dict that matches the model" in (rep.goodnight_error or ""), rep.goodnight_error


def test_step_gated_listed_when_compiled(script):
    proc, rep = run_goodnight(str(script("broken_step_gated_compiled.py")))
    assert "step_gated" in [f["id"] for f in rep["findings"]], proc.stdout


def test_runs_with_project_venv(script):
    s = script("healthy_classifier.py")
    (s.parent / ".venv").symlink_to(Path(sys.executable).parent.parent)  # a project venv that holds torch
    venv = s.parent / ".venv/bin"
    env = os.environ | {"CUDA_VISIBLE_DEVICES": ""}
    env.pop("VIRTUAL_ENV", None)
    proc = subprocess.run([sys.executable, "-m", "goodnight.cli", s.name], cwd=s.parent, env=env,
                          capture_output=True, text=True, timeout=600)
    rep = json.loads((s.parent / "goodnight-report.json").read_text())
    assert proc.returncode == 0 and rep["checked"]["python"] == str(venv / "python"), proc.stdout + proc.stderr
    assert f"Python: {venv / 'python'}" in proc.stdout


def test_custom_loop_with_batch(script):
    proc, rep = run_goodnight(str(script("healthy_custom_batch.py")))
    assert not [f for f in rep["findings"] if f["level"] in ("FAIL", "WARN")], proc.stdout
    assert "overfit one batch" in rep["checked"]["probes"], proc.stdout
    proc, rep = run_goodnight(str(script("broken_leak_custom.py")))
    [f] = [f for f in rep["findings"] if f["id"] == "leak"]
    assert "7" in f["title"], f


def test_check_api_under_plain_python(script):
    s = script("healthy_check_api.py")
    env = os.environ | {"CUDA_VISIBLE_DEVICES": "", "GOODNIGHT_BUDGET": "3m"}
    proc = subprocess.run([sys.executable, s.name], cwd=s.parent, env=env, capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0 and proc.stdout.rstrip().endswith("Safe to sleep."), proc.stdout + proc.stderr
    assert (s.parent / "goodnight-report.json").exists()


def test_move_then_chmod(script):
    s = script("move_then_chmod.py")
    proc, rep = run_goodnight(str(s))
    assert proc.returncode == 0 and not [f for f in rep["findings"] if f["level"] == "FAIL"], proc.stdout
    assert not (s.parent / "ckpts/model.ckpt").exists()


def test_silenced_warning(script):
    s = script("broken_leak_custom.py")
    (s.parent / ".git").mkdir()
    (s.parent / "goodnight.toml").write_text('ignore = [{ id = "leak", reason = "the leak is the test" }]\n')
    proc, rep = run_goodnight(str(s))
    assert not [f for f in rep["findings"] if f["id"] == "leak"] and [f["id"] for f in rep["silenced"]] == ["leak"]
    assert "Silenced by goodnight.toml: 1 (leak)" in proc.stdout, proc.stdout


def test_installed_tool_env_does_not_leak_into_probes(script, tmp_path):
    """goodnight installed in its own environment (uv tool, pipx) with a torch of its own: the probes must
    import only goodnight from there, and the project's torch."""
    import shutil as sh
    tool = tmp_path / "toolenv-site"
    sh.copytree(Path(__file__).parent.parent / "src/goodnight", tool / "goodnight")
    (tool / "torch").mkdir()
    (tool / "torch/__init__.py").write_text("raise ImportError('the tool environment torch')\n")
    s = script("healthy_custom_batch.py")
    code = (f"import sys; sys.path.insert(0, {str(tool)!r}); from goodnight.cli import main; "
            f"sys.exit(main(['--budget', '90s', '--python', sys.executable, {str(s)!r}]))")
    proc = subprocess.run([sys.executable, "-c", code], cwd=s.parent, capture_output=True, text=True, timeout=300,
                          env=os.environ | {"CUDA_VISIBLE_DEVICES": ""})
    assert proc.returncode == 0 and "tool environment torch" not in proc.stdout, proc.stdout + proc.stderr


def test_check_api_stops_the_script_on_a_fail(script):
    s = script("nan_check_api.py")
    env = os.environ | {"CUDA_VISIBLE_DEVICES": "", "GOODNIGHT_BUDGET": "90s"}
    proc = subprocess.run([sys.executable, s.name], cwd=s.parent, env=env, capture_output=True, text=True, timeout=600)
    assert proc.returncode == 1 and "Don't go to bed yet." in proc.stdout, proc.stdout + proc.stderr
    assert "THE LONG RUN STARTS" not in proc.stdout
