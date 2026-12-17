import time

from goodnight.sandbox import Policy, changed_files, is_protected, redirect_path, snapshot_tree


def test_redirect_policy(tmp_path):
    p = Policy(tmp_path / "gn", time.time_ns(), (tmp_path / "cache",))
    assert redirect_path(tmp_path / "gn" / "x.pt", p) is None
    assert redirect_path(tmp_path / "cache" / "hub" / "m.bin", p) is None
    target = redirect_path(tmp_path / "run" / "ckpt.pt", p)
    assert target == tmp_path / "gn" / "redirect" / str(tmp_path / "run" / "ckpt.pt").lstrip("/")


def test_is_protected(tmp_path):
    old = tmp_path / "old.pt"
    old.write_bytes(b"1")
    p = Policy(tmp_path / "gn", time.time_ns() + 1, ())
    assert is_protected(old, p)
    assert not is_protected(tmp_path / "missing.pt", p)


def test_snapshot_and_changed_files(tmp_path):
    (tmp_path / "a").write_text("1")
    (tmp_path / "b").write_text("2")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "HEAD").write_text("x")
    before = snapshot_tree(tmp_path, ())
    assert str(tmp_path / ".git" / "HEAD") not in before
    (tmp_path / "a").write_text("changed")
    (tmp_path / "b").unlink()
    (tmp_path / "c").write_text("new")
    assert changed_files(before, snapshot_tree(tmp_path, ())) == [str(tmp_path / "a"), str(tmp_path / "b")]
