import pytest
from conftest import run_goodnight, spec_for

from goodnight.launch import run_probe
from goodnight.session import Target, run_session


def test_sampled_steps_only(script, tmp_path):
    r = run_probe(spec_for(script("broken_clamp_grad.py"), tmp_path), 120)
    assert r["measures"]["clamp_steps"] == 3 and r["measures"]["compiled"] is False


def test_compiling_a_helper_is_not_compiled_until_it_runs(script, tmp_path):
    r = run_probe(spec_for(script("compiled_helper_unused.py"), tmp_path), 120)
    assert r["status"] == "done" and r["measures"]["compiled"] is False
    r = run_probe(spec_for(script("compiled_helper_used.py"), tmp_path / "used"), 120)
    assert r["status"] == "done" and r["measures"]["compiled"] is True


def test_fullgraph_model_is_not_recompiled_by_goodnight(script, tmp_path):
    # a hook that reads a value changing every step makes dynamo recompile; fullgraph=True then fails
    r = run_probe(spec_for(script("healthy_r_fullgraph.py"), tmp_path), 120)
    assert r["status"] == "done", r.get("error")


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
    assert "run_length_unknown" not in [f.id for f in rep.findings]  # a run that crashes has no length to know


def test_backward_origin(script, tmp_path):
    s = script("broken_sqrt_backward.py")
    spec = spec_for(s, tmp_path, steps=1) | {"probe": "nan_origin", "env": {"TORCHDYNAMO_DISABLE": "1"}}
    r = run_probe(spec, 120)
    line = next(i for i, l in enumerate(s.read_text().splitlines(), 1) if "torch.sqrt" in l)
    assert r["measures"]["origin"] == {"kind": "nan", "phase": "backward", "op": "SqrtBackward0",
                                       "where": f"broken_sqrt_backward.py:{line}", "step": 0}


@pytest.mark.parametrize("name,needle", [("broken_unbounded_exp.py", "y.sum(0"), ("nan_loss.py", "torch.log")])
def test_nonfinite_points_at_line(script, name, needle):
    s = script(name)
    line = next(i for i, l in enumerate(s.read_text().splitlines(), 1) if needle in l)
    proc, rep = run_goodnight(str(s))
    [f] = [f for f in rep["findings"] if f["id"] == "nonfinite"]
    assert any(f"{name}:{line}" in e for e in f["evidence"]), f


def test_overfit_is_skipped_while_warmup_outlasts_it(script):
    proc, rep = run_goodnight(str(script("healthy_warmup.py")))
    [f] = [f for f in rep["findings"] if f["id"] == "overfit_not_applicable"]
    assert "warms up until step 1000" in f["title"], proc.stdout
    assert "overfit one batch" not in rep["checked"]["probes"]


def test_lr_margin_runs_before_overfit(script):
    proc, rep = run_goodnight(str(script("healthy_compile.py")))
    probes = rep["checked"]["probes"]
    margin = next(i for i, p in enumerate(probes) if p.startswith("LR margin"))
    assert margin < probes.index("overfit one batch"), probes
