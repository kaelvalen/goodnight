import subprocess
import sys

import pytest

from goodnight import config
from goodnight.findings import Finding


def test_load_walks_up(tmp_path):
    (tmp_path / "pyproject.toml").write_text('[tool.goodnight]\nignore = [{ id = "leak" }]\n')  # above the repo
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    (repo / "pyproject.toml").write_text('[project]\nname = "x"\n\n[tool.goodnight]\n'
                                         'ignore = [{ id = "grad_dead", where = "train.py:40", reason = "frozen on purpose" }]\n')
    src = repo / "src"
    src.mkdir()
    assert config.load(src) == ([{"id": "grad_dead", "where": "train.py:40", "reason": "frozen on purpose"}],
                                repo / "pyproject.toml")
    (repo / "pyproject.toml").write_text('[project]\nname = "x"\n')  # no table here, and the walk stops at .git
    assert config.load(src) == ([], None)
    (src / "goodnight.toml").write_text('ignore = [{ id = "leak" }]\n')
    assert config.load(src) == ([{"id": "leak"}], src / "goodnight.toml")


def test_load_errors_name_the_file(tmp_path):
    (tmp_path / ".git").mkdir()
    (tmp_path / "goodnight.toml").write_text("ignore = [{ id = \n")
    with pytest.raises(config.ConfigError, match="goodnight.toml"):
        config.load(tmp_path)
    (tmp_path / "goodnight.toml").write_text('ignore = [{ where = "a.py" }]\n')
    with pytest.raises(config.ConfigError, match="goodnight.toml.*id"):
        config.load(tmp_path)


def test_apply():
    w = Finding("WARN", "grad_dead", "a", where="src/train.py:40")
    w_other = Finding("WARN", "grad_dead", "b", where="src/mytrain.py:40")
    u = Finding("UNSEEN", "no_checkpoint", "c")
    f = Finding("FAIL", "crash", "d", where="src/train.py:40")
    rules = [{"id": "grad_dead", "where": "train.py:40"}, {"id": "no_checkpoint"}, {"id": "crash"}]
    kept, silenced, refused = config.apply([w, w_other, u, f], rules)
    assert kept == [w_other, f] and silenced == [w, u] and refused == [{"id": "crash"}]
    assert config.apply([w], [{"id": "grad_dead", "where": "src/train.py"}])[1] == [w]  # the line is optional
    assert config.apply([w], [{"id": "grad_dead", "where": "train.py:4"}])[1] == []


def test_bad_config_exits_2(tmp_path):
    (tmp_path / ".git").mkdir()
    (tmp_path / "goodnight.toml").write_text("ignore = [\n")
    (tmp_path / "t.py").write_text("print('never runs')\n")
    proc = subprocess.run([sys.executable, "-m", "goodnight.cli", "t.py"], cwd=tmp_path, capture_output=True,
                          text=True, timeout=120)
    assert proc.returncode == 2 and "goodnight.toml" in proc.stdout + proc.stderr, proc.stdout + proc.stderr
    assert "never runs" not in proc.stdout


def test_where_from_the_project_root(tmp_path):
    w = Finding("WARN", "clamp_saturates", "a", where="clamp_grad.py:14")  # relative to the script's folder
    rule = {"id": "clamp_saturates", "where": "src/clamp_grad.py:14"}  # relative to pyproject.toml
    assert config.apply([w], [rule], tmp_path, tmp_path / "src")[1] == [w]
    assert config.apply([w], [{"id": "clamp_saturates", "where": "other/clamp_grad.py:14"}], tmp_path, tmp_path / "src")[1] == []
