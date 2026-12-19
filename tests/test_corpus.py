"""Release gate: every healthy script gives no FAIL and no WARN; every broken script gives the finding
named on its first line (`# expect: <id>`). Slow: run with `pytest -m slow`."""

import pytest
from conftest import SCRIPTS, run_goodnight

HEALTHY = sorted(p.name for p in SCRIPTS.glob("healthy_*.py"))
EXTRA = sorted((SCRIPTS.parent.parent / "tools" / "calibration_extra").glob("*.py"))
BROKEN = sorted(p.name for p in SCRIPTS.glob("broken_*.py"))


@pytest.mark.slow
@pytest.mark.parametrize("name", HEALTHY)
def test_healthy_is_quiet(script, name):
    proc, rep = run_goodnight(str(script(name)))
    loud = [f for f in rep["findings"] if f["level"] in ("FAIL", "WARN")]
    assert proc.returncode == 0 and not loud, proc.stdout


@pytest.mark.slow
@pytest.mark.parametrize("name", BROKEN)
def test_broken_is_caught(script, name):
    expect = (SCRIPTS / name).read_text().splitlines()[0].removeprefix("# expect:").strip()
    proc, rep = run_goodnight(str(script(name)))
    assert expect in [f["id"] for f in rep["findings"]], proc.stdout  # step_gated is UNSEEN


@pytest.mark.slow
@pytest.mark.parametrize("path", EXTRA, ids=lambda p: p.name)
def test_calibration_extra_is_quiet(tmp_path, path):
    import shutil
    shutil.copy(path, tmp_path / path.name)
    proc, rep = run_goodnight(str(tmp_path / path.name))
    loud = [f for f in rep["findings"] if f["level"] in ("FAIL", "WARN")]
    assert proc.returncode == 0 and not loud, proc.stdout
