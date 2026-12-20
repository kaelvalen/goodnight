import os
import stat
import sys
from pathlib import Path

from goodnight.interpreter import check, find
from goodnight.session import Target


def fake_venv(root: Path) -> str:
    (root / ".venv/bin").mkdir(parents=True)
    py = root / ".venv/bin/python"
    py.symlink_to(sys.executable)
    return str(py)


def shell(path: Path, body: str) -> str:
    path.write_text("#!/bin/sh\n" + body + "\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path)


def test_find_order(tmp_path, monkeypatch):
    proj = tmp_path / "proj"
    (proj / "src").mkdir(parents=True)
    venv = fake_venv(proj)
    target = Target(proj / "src/train.py", None, [], proj)
    monkeypatch.delenv("VIRTUAL_ENV", raising=False)
    assert find(target, None) == (venv, ".venv next to the script")
    other = tmp_path / "other"
    other_py = fake_venv(other)
    monkeypatch.setenv("VIRTUAL_ENV", str(other / ".venv"))
    assert find(target, None) == (other_py, "VIRTUAL_ENV")
    assert find(target, "/opt/py/bin/python") == ("/opt/py/bin/python", "--python")
    monkeypatch.delenv("VIRTUAL_ENV")
    bare = Target(tmp_path / "bare/train.py", None, [], tmp_path / "bare")
    (tmp_path / "bare").mkdir()
    assert find(bare, None) == (sys.executable, "goodnight's own")
    conda = tmp_path / "conda/envs/ml"
    (conda / "bin").mkdir(parents=True)
    (conda / "bin/python").write_text("")
    monkeypatch.setenv("CONDA_PREFIX", str(conda))
    assert find(bare, None) == (str(conda / "bin/python"), "CONDA_PREFIX")
    assert find(target, None) == (venv, ".venv next to the script")  # a project's own .venv still comes first


def test_check_errors(tmp_path):
    assert check(sys.executable, "goodnight's own") is None
    missing = str(tmp_path / "nope/python")
    assert check(missing, "--python") == (f"goodnight runs your script with {missing} (--python), which does not "
                                          "exist; pass --python PATH to choose another")
    old = shell(tmp_path / "old", "echo 3.10")
    assert "which is Python 3.10; goodnight needs 3.11 or newer" in check(old, ".venv next to the script")
    notorch = shell(tmp_path / "notorch", "echo 3.12; echo \"ModuleNotFoundError: No module named 'torch'\" >&2; exit 1")
    assert check(notorch, "VIRTUAL_ENV").endswith(
        "which cannot import torch: ModuleNotFoundError: No module named 'torch'; pass --python PATH to choose another")
