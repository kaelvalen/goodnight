import json

from goodnight.findings import Finding
from goodnight.report import Report, exit_code, render_text, verdict, write_files


def test_verdict_and_exit_code():
    fail = Finding("FAIL", "crash", "The script crashed: KeyError: 'x'", where="train.py:42")
    unseen = Finding("UNSEEN", "probe_timeout", "Baseline did not reach 50 steps in 480s")
    assert verdict(Report("t.py", [unseen], {})) == "Safe to sleep."
    assert exit_code(Report("t.py", [unseen], {})) == 0
    assert verdict(Report("t.py", [fail, unseen], {})) == "Don't go to bed yet."
    assert exit_code(Report("t.py", [fail], {})) == 1
    broken = Report("t.py", [fail], {}, goodnight_error="ckpt/latest.pt changed during a probe")
    assert verdict(broken) == "goodnight could not check this run."
    assert exit_code(broken) == 2


def test_a_warning_is_not_safe_to_sleep():
    # an agent reads the last line and the exit code: a measured risk must not say "Safe to sleep."
    warn = Finding("WARN", "lr_margin", "Thin learning-rate margin")
    unseen = Finding("UNSEEN", "probe_timeout", "Baseline did not reach 50 steps in 480s")
    assert verdict(Report("t.py", [warn, unseen], {})) == "Sleep at your own risk: 1 warning."
    assert verdict(Report("t.py", [warn, warn], {})) == "Sleep at your own risk: 2 warnings."
    assert exit_code(Report("t.py", [warn, unseen], {})) == 3
    fail = Finding("FAIL", "crash", "The script crashed")
    assert verdict(Report("t.py", [fail, warn], {})) == "Don't go to bed yet."
    assert exit_code(Report("t.py", [fail, warn], {})) == 1


def test_render_text_orders_sections_and_ends_with_verdict():
    r = Report("t.py", [Finding("UNSEEN", "a", "seen nothing"), Finding("FAIL", "b", "bad", ("step 3",), "t.py:9")],
               {"redirected": 2, "skipped_deletes": 1, "blocked_uploads": 0})
    text = render_text(r)
    assert text.index("FAIL") < text.index("UNSEEN")
    assert "t.py:9" in text and "step 3" in text
    assert "2 writes redirected, 1 delete skipped" in text
    assert text.rstrip().endswith("Don't go to bed yet.")


def test_checked_line_before_verdict():
    r = Report("t.py", [], {}, checked={"steps": 50, "wall_s": 125.2, "startup_s": 12.3,
                                        "probes": ["baseline", "short epoch"]})
    lines = render_text(r).rstrip().splitlines()
    assert lines[-2:] == ["Checked 50 optimizer steps in 2m05s (startup 12s); probes: baseline, short epoch.",
                          "Safe to sleep."]


def test_write_files(tmp_path):
    md, js = write_files(Report("t.py", [Finding("FAIL", "b", "bad")], {}), tmp_path)
    assert json.loads(js.read_text())["verdict"] == "Don't go to bed yet."
    assert "bad" in md.read_text()


def test_report_eta():
    r = Report("train.py", [], checked={"steps": 50, "wall_s": 61.0, "startup_s": 3.0, "probes": ["baseline"]},
               forecast={"total": 20000, "total_from": "OneCycleLR", "step_s": 1.2, "eta_s": 24000.0, "ckpt_every_s": None})
    text = render_text(r).splitlines()
    assert text[-2] == "The full run: 20000 steps (OneCycleLR), about 6h40m." and text[-1] == "Safe to sleep."


def test_report_silenced_lines(tmp_path):
    silenced = [Finding("WARN", "grad_dead", "x"), Finding("UNSEEN", "no_checkpoint", "y"), Finding("WARN", "grad_dead", "z")]
    r = Report("t.py", [], {}, checked={"steps": 50, "wall_s": 60.0, "startup_s": 1.0},
               silenced=silenced, refused=[{"id": "crash"}], config="pyproject.toml")
    text = render_text(r)
    assert "Silenced by pyproject.toml: 3 (grad_dead, no_checkpoint)" in text
    assert "pyproject.toml asks to silence crash, a FAIL: goodnight does not silence facts" in text
    assert text.index("Silenced by") < text.index("Checked")
    _, js = write_files(r, tmp_path)
    data = json.loads(js.read_text())
    assert [f["id"] for f in data["silenced"]] == ["grad_dead", "no_checkpoint", "grad_dead"]
    assert data["refused"] == [{"id": "crash"}]
