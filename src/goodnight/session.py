"""One goodnight run: snapshot the user's files, run the probes, check nothing changed, build the report."""

import os
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from .checks import analyze_baseline
from .launch import run_probe
from .report import Report
from .sandbox import changed_files, default_exempt, snapshot_dir, snapshot_tree, watchable

BASELINE_STEPS = 50


@dataclass
class Target:
    script: Path | None
    module: str | None
    args: list[str]
    cwd: Path

    def label(self) -> str:
        return str(self.script) if self.script else f"-m {self.module}"


def _backstop_roots(target: Target) -> list[Path]:
    roots = [target.script.resolve().parent] if target.script else []
    cwd = target.cwd.resolve()
    if not any(cwd.is_relative_to(r) for r in roots):
        roots.append(cwd)
    # $HOME, / or /tmp itself would mean walking everything other programs write to
    return [r for r in roots if watchable(str(r))]


def _remove_empty_dirs(created: list[str]) -> None:
    """Directories the probe made in the user's tree and left empty (writes went to the temp dir)."""
    for d in sorted(set(created), key=lambda p: p.count("/"), reverse=True):
        try:
            os.rmdir(d)
        except OSError:  # not empty or already gone: leave it
            pass


def run_session(target: Target, budget_s: float, steps: int = BASELINE_STEPS) -> Report:
    exempt = default_exempt()
    roots = _backstop_roots(target)
    before: dict = {}
    for r in roots:
        before.update(snapshot_tree(r, exempt))
    tmpdir = Path(tempfile.mkdtemp(prefix="goodnight-"))
    try:
        spec = {
            "target": {"script": str(target.script) if target.script else None, "module": target.module,
                       "args": list(target.args), "cwd": str(target.cwd)},
            "probe": "baseline",
            "steps": steps,
            "tmpdir": str(tmpdir),
            "session_start_ns": time.time_ns(),
            "result": str(tmpdir / "baseline.json"),
        }
        result = run_probe(spec, timeout_s=budget_s)
        findings = analyze_baseline(result)
        error = None
        if not result["steps"] and not any(f.level == "FAIL" for f in findings):
            error = "goodnight saw no optimizer step, so nothing was checked."

        after: dict = {}
        for r in roots:
            after.update(snapshot_tree(r, exempt))
        changed = changed_files(before, after)
        side = result.get("side_effects") or {}
        for directory, snap in (side.get("watched") or {}).items():
            changed += changed_files(snap, snapshot_dir(directory))
        changed = sorted(set(changed))
        if changed:
            shown = ", ".join(changed[:10]) + (f" and {len(changed) - 10} more" if len(changed) > 10 else "")
            error = ("These files existed before goodnight started and changed while it ran; goodnight "
                     f"promises to leave them alone, so treat this run as unchecked: {shown}")
        _remove_empty_dirs(side.get("created_dirs") or [])

        protected = {"redirected": len(side.get("redirected") or {}),
                     "skipped_deletes": len(side.get("skipped") or []),
                     "blocked_uploads": len(side.get("blocked") or [])}
        checked = {"steps": len(result["steps"]), "wall_s": result.get("wall_s") or 0.0,
                   "startup_s": result.get("startup_s")}
        return Report(target.label(), findings, protected, error, checked,
                      {"baseline": result.get("measures") or {}})
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
