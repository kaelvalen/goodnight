"""One goodnight run: snapshot the user's files, run the probes, check nothing changed, build the report."""

import os
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from . import thresholds as T
from .checks import analyze
from .findings import Finding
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


@dataclass
class Probe:
    name: str
    label: str
    applies: Callable[[dict], bool | str]  # a string is the UNSEEN reason it does not apply
    steps: Callable[[dict], int]
    env: dict = field(default_factory=dict)


EAGER = {"TORCHDYNAMO_DISABLE": "1"}

# after the baseline, in order of value
PROBES: list[Probe] = [
    Probe("eager", "clamp check without torch.compile", lambda b: bool((b.get("measures") or {}).get("compiled")),
          lambda b: max(T.CLAMP_SAMPLE_STEPS) + 1, EAGER),
]


def _spec(target: Target, probe: str, steps: int, tmpdir: Path, env: dict | None = None) -> dict:
    d = tmpdir / probe
    return {"target": {"script": str(target.script) if target.script else None, "module": target.module,
                       "args": list(target.args), "cwd": str(target.cwd)},
            "probe": probe, "steps": steps, "tmpdir": str(d), "session_start_ns": time.time_ns(),
            "result": str(d / "result.json"), "env": env or {}}


def _same_crash(a: Finding, b: Finding) -> bool:
    return a.id == b.id == "crash" and a.where == b.where and a.title.split(": ", 1)[-1] == b.title.split(": ", 1)[-1]


def run_session(target: Target, budget_s: float, steps: int = BASELINE_STEPS) -> Report:
    t0 = time.monotonic()
    exempt = default_exempt()
    roots = _backstop_roots(target)
    before: dict = {}
    for r in roots:
        before.update(snapshot_tree(r, exempt))
    tmpdir = Path(tempfile.mkdtemp(prefix="goodnight-"))
    try:
        base = run_probe(_spec(target, "baseline", steps, tmpdir), timeout_s=budget_s)
        results = [base]
        findings = analyze(base)
        error = None
        if not base["steps"] and not any(f.level == "FAIL" for f in findings):
            error = "goodnight saw no optimizer step, so nothing was checked."
        ran = ["baseline"]
        crashed = base["status"] == "crashed"
        skipped_budget, skipped_crash = [], []
        startup = base.get("startup_s") or 0.0
        for probe in PROBES if base["steps"] else []:
            applies = probe.applies(base)
            if applies is False:
                continue
            if isinstance(applies, str):
                findings.append(Finding("UNSEEN", f"{probe.name}_not_applicable", f"{probe.label}: {applies}"))
                continue
            if crashed:
                skipped_crash.append(probe.label)
                continue
            remaining = budget_s - (time.monotonic() - t0)
            if remaining < 1.2 * startup + 20:
                skipped_budget.append(probe.label)
                continue
            res = run_probe(_spec(target, probe.name, probe.steps(base), tmpdir, probe.env), timeout_s=remaining)
            results.append(res)
            ran.append(probe.label)
            for f in analyze(res):
                if not any(_same_crash(f, g) for g in findings):
                    findings.append(f)
        if skipped_crash:
            findings.append(Finding("UNSEEN", "probes_skipped", "Other probes were not run because the baseline crashed",
                                    tuple(skipped_crash)))
        if skipped_budget:
            findings.append(Finding("UNSEEN", "budget", f"Not run, the budget ran out: {', '.join(skipped_budget)}",
                                    ("give goodnight more time with --budget",)))
        findings.sort(key=lambda f: ("FAIL", "WARN", "UNSEEN").index(f.level))

        after: dict = {}
        for r in roots:
            after.update(snapshot_tree(r, exempt))
        changed = changed_files(before, after)
        sides = [res.get("side_effects") or {} for res in results]
        for side in sides:
            for directory, snap in (side.get("watched") or {}).items():
                changed += changed_files(snap, snapshot_dir(directory))
        changed = sorted(set(changed))
        if changed:
            shown = ", ".join(changed[:10]) + (f" and {len(changed) - 10} more" if len(changed) > 10 else "")
            error = ("These files existed before goodnight started and changed while it ran; goodnight "
                     f"promises to leave them alone, so treat this run as unchecked: {shown}")
        for side in sides:
            _remove_empty_dirs(side.get("created_dirs") or [])

        protected = {"redirected": sum(len(s.get("redirected") or {}) for s in sides),
                     "skipped_deletes": sum(len(s.get("skipped") or []) for s in sides),
                     "blocked_uploads": sum(len(s.get("blocked") or []) for s in sides)}
        checked = {"steps": len(base["steps"]), "wall_s": time.monotonic() - t0,
                   "startup_s": base.get("startup_s"), "probes": ran}
        return Report(target.label(), findings, protected, error, checked,
                      {res["probe"]: res.get("measures") or {} for res in results})
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
