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
