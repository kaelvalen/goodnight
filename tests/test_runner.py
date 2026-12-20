import torch
from conftest import spec_for

from goodnight.launch import run_probe


def test_healthy_runs_50_steps(script, tmp_path):
    r = run_probe(spec_for(script("healthy_loop.py"), tmp_path), 120)
    assert r["status"] == "done" and len(r["steps"]) == 50 and r["startup_s"] > 0


def test_crash_points_at_user_line(script, tmp_path):
    r = run_probe(spec_for(script("crash_at_step3.py"), tmp_path), 120)
    assert r["status"] == "crashed" and r["error"]["type"] == "KeyError"
    assert r["error"]["where"].startswith("crash_at_step3.py:") and len(r["steps"]) == 3
    assert "runpy" not in r["error"]["tail"] and 'config["lr_scale"]' in r["error"]["tail"]


def test_except_exception_does_not_swallow_stop(script, tmp_path):
    r = run_probe(spec_for(script("swallows_exceptions.py"), tmp_path), 120)
    assert r["status"] == "done" and len(r["steps"]) == 50


def test_sibling_import(script, tmp_path):
    assert run_probe(spec_for(script("sibling_import/train.py"), tmp_path), 120)["status"] == "done"


def test_finishes_before_n_steps(script, tmp_path):
    r = run_probe(spec_for(script("short_dataset.py"), tmp_path), 120)
    assert r["status"] == "finished" and len(r["steps"]) == 10


def test_dataloader_workers(script, tmp_path):
    r = run_probe(spec_for(script("workers.py"), tmp_path), 120)
    assert r["status"] == "done" and len(r["steps"]) == 50


def test_timeout_keeps_the_steps_it_saw(script, tmp_path):
    r = run_probe(spec_for(script("endless.py"), tmp_path, steps=10_000_000), 8)
    assert r["status"] == "timeout" and len(r["steps"]) > 0


def test_exception_in_cleanup_after_stop(script, tmp_path):
    r = run_probe(spec_for(script("finally_raises.py"), tmp_path), 120)
    assert r["status"] == "done" and r["error"]["during_stop"] is True and r["error"]["type"] == "OSError"


def test_grad_scaler_loss_is_unscaled(script, tmp_path):
    r = run_probe(spec_for(script("healthy_amp_scaler.py"), tmp_path), 120)
    printed = [float(line.split("=", 1)[1]) for line in (tmp_path / "gn" / "baseline.log").read_text().splitlines()
               if line.startswith("loss=")]
    recorded = [s["loss"] for s in r["steps"]]
    assert len(recorded) == 50
    assert all(abs(a - b) <= 1e-4 * abs(b) for a, b in zip(recorded, printed))


def test_roundtrip_skips_files_that_are_not_checkpoints(tmp_path):
    from goodnight.runner import _roundtrips
    data = tmp_path / "train.bin"
    data.write_bytes(bytes(4096))  # np.arange(...).tofile(): raw tokens, not a checkpoint
    model = torch.nn.Linear(2, 2)
    ck = tmp_path / "model.pt"
    torch.save(model.state_dict(), ck)
    saves = [{"real": str(p), "target": str(p), "kind": "torch", "step": 0, "sniff": True} for p in (data, ck)]
    rows = _roundtrips(saves, [model])
    assert [r["path"] for r in rows] == [str(ck)] and rows[0]["ok"], rows
