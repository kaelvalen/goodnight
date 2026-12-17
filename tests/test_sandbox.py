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


def test_shared_dirs_are_never_watched(tmp_path, monkeypatch):
    from pathlib import Path

    from goodnight.sandbox import watchable
    from goodnight.session import Target, _backstop_roots
    monkeypatch.setenv("HOME", str(tmp_path))
    assert not watchable(str(tmp_path)) and not watchable("/") and not watchable("/tmp")
    assert watchable(str(tmp_path / "project"))
    t = Target(tmp_path / "train.py", None, [], tmp_path)
    assert _backstop_roots(t) == []   # a script in $HOME itself: never walk all of $HOME


def test_compile_caches_are_exempt(monkeypatch):
    import getpass
    import os
    import shutil
    from pathlib import Path

    from goodnight.sandbox import default_exempt
    monkeypatch.setattr(getpass, "getuser", lambda: "gn-test-fresh")
    inductor = Path("/tmp/torchinductor_gn-test-fresh")
    shutil.rmtree(inductor, ignore_errors=True)
    try:
        roots = default_exempt()
        assert inductor in roots and inductor.is_dir() and (inductor.stat().st_mode & 0o777) == 0o700
        assert Path.home() / ".triton" in roots
    finally:
        shutil.rmtree(inductor, ignore_errors=True)
