"""Sandbox behaviour inside a real probe (install() patches the whole process, so it runs there)."""

import os
from pathlib import Path

from conftest import spec_for

from goodnight.launch import run_probe
from goodnight.sandbox import default_exempt

FAKES = str(Path(__file__).parent / "fakes")


def test_hub_write_calls_blocked_reads_allowed(script, tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", FAKES)
    s = script("hub_calls.py")
    r = run_probe(spec_for(s, tmp_path), 120)
    assert not (s.parent / "REPO_CREATED").exists()
    assert r["status"] == "crashed" and r["error"]["type"] == "Blocked" and len(r["steps"]) == 5
    assert r["side_effects"]["blocked"] == ["create_repo"]


def test_old_directory_is_not_renamed(script, tmp_path):
    s = script("rename_old_dir.py")
    (s.parent / "ckpt-old").mkdir()
    (s.parent / "ckpt-old" / "w.pt").write_bytes(b"weights")
    r = run_probe(spec_for(s, tmp_path), 120)
    assert (s.parent / "ckpt-old" / "w.pt").read_bytes() == b"weights"
    assert not (s.parent / "ckpt-renamed").exists()
    assert str(s.parent / "ckpt-old") in r["side_effects"]["skipped"] and r["status"] == "done"


def test_foreign_inductor_symlink_is_not_trusted(tmp_path, monkeypatch):
    monkeypatch.setattr("getpass.getuser", lambda: "gn-test-user")
    link = Path("/tmp/torchinductor_gn-test-user")
    if link.is_symlink():
        link.unlink()
    os.symlink(tmp_path, link)
    try:
        assert link not in default_exempt()
    finally:
        link.unlink()


def test_tempfile_first_use_inside_probe_does_not_deadlock(script, tmp_path):
    r = run_probe(spec_for(script("tempdir_first.py"), tmp_path), 30)
    assert r["status"] == "done", r["status"]


def test_repository_push_blocked(script, tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", str(FAKES))
    s = script("hub_repository.py")
    r = run_probe(spec_for(s, tmp_path), 120)
    assert r["error"]["type"] == "Blocked" and not (s.parent / "UPLOADED").exists()
