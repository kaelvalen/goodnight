import pytest
from conftest import run_goodnight, spec_for

from goodnight.launch import run_probe
from goodnight.session import Target, run_session


def test_sampled_steps_only(script, tmp_path):
    r = run_probe(spec_for(script("broken_clamp_grad.py"), tmp_path), 120)
    assert r["measures"]["clamp_steps"] == 3 and r["measures"]["compiled"] is False


def test_compiled_baseline_skips_samples(script, tmp_path):
    r = run_probe(spec_for(script("healthy_compile.py"), tmp_path), 120)
    assert r["measures"]["compiled"] is True and r["measures"]["clamps"] == {"skipped": "compiled"}


def test_session_runs_eager_probe_for_compiled(script):
    proc, rep = run_goodnight(str(script("broken_clamp_compiled.py")))
    [f] = [f for f in rep["findings"] if f["id"] == "clamp_saturates"]
    assert f["level"] == "WARN" and f["where"].startswith("broken_clamp_compiled.py:")
    assert "clamp check without torch.compile" in rep["checked"]["probes"]


def test_budget_skips_later_probes(script):
    s = script("healthy_compile.py")
    rep = run_session(Target(s, None, [], s.parent), budget_s=20)  # under 20 s left: never enough
    [f] = [f for f in rep.findings if f.id == "budget"]
    assert f.level == "UNSEEN" and "clamp check without torch.compile" in f.title
    assert rep.checked["steps"] == 50


def test_crashed_baseline_skips_probes(script):
    s = script("crash_compiled.py")
    rep = run_session(Target(s, None, [], s.parent), budget_s=120)
    assert "Other probes were not run because the baseline crashed" in [f.title for f in rep.findings]
