"""One goodnight run: snapshot the user's files, run the probes, check nothing changed, build the report."""

import dataclasses
import math
import os
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from . import thresholds as T
from .checks import analyze, margin_findings, step_seconds
from .coverage import step_gated
from .forecast import disk, forecast, judge
from .findings import Finding
from .config import ConfigError
from .config import apply as apply_config
from .config import load as load_config
from .interpreter import check as check_python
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
    steps: int | None = None  # --steps: the full run's optimizer steps
    from_checkpoint: str | None = None  # --from-checkpoint: LR margin from these weights, not fresh ones
    python: str | None = None  # the interpreter that runs the probes; None: goodnight's own
    python_how: str = "goodnight's own"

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

def _overfit_applies(b: dict) -> bool | str:
    m = b.get("measures") or {}
    if not (m.get("loader") or m.get("api_batch")):
        return "needs a DataLoader, or goodnight.batch(x, y) in your loop"
    if len({s["opt"] for s in b.get("steps") or []}) > 1:
        return "the script has several optimizers"
    sched = m.get("schedule") or {}
    if sched.get("kind") and (sched.get("peak_at") or 0) > T.OVERFIT_STEPS:
        # its 200 steps would all run at a rising learning rate: inconclusive, and it costs the LR margin its budget
        return f"the learning rate warms up until step {sched['peak_at']}, past the probe's {T.OVERFIT_STEPS} steps"
    return True


def _first_bad(b: dict) -> int | None:
    for s in b.get("steps") or []:
        if s["nonfinite"] or (s["loss"] is not None and not math.isfinite(s["loss"])):
            return s["i"]
    return None


LATE_PROBES = {"overfit"}  # run after the LR margin
# after the baseline, in order of value
PROBES: list[Probe] = [
    Probe("nan_origin", "NaN origin", lambda b: _first_bad(b) is not None, lambda b: _first_bad(b) + 1, EAGER),
    Probe("eager", "clamp check without torch.compile", lambda b: bool((b.get("measures") or {}).get("compiled")),
          lambda b: max(T.CLAMP_SAMPLE_STEPS) + 1, EAGER),
    Probe("short_epoch", "short epoch",
          lambda b: True if (b.get("measures") or {}).get("loader") else "needs a DataLoader to cut epochs short",
          lambda b: T.SHORT_EPOCH_MAX_STEPS),
    Probe("overfit", "overfit one batch", lambda b: _overfit_applies(b), lambda b: T.OVERFIT_STEPS),
]


def _spec(target: Target, probe: str, steps: int, tmpdir: Path, env: dict | None = None) -> dict:
    d = tmpdir / probe
    return {"target": {"script": str(target.script) if target.script else None, "module": target.module,
                       "args": list(target.args), "cwd": str(target.cwd)},
            "probe": probe, "steps": steps, "tmpdir": str(d), "session_start_ns": time.time_ns(),
            "result": str(d / "result.json"), "env": env or {}, "total_steps": target.steps,
            "python": target.python or sys.executable}


def _with_origin(f: Finding, m: dict) -> Finding:
    origin, inf = m.get("origin"), m.get("first_inf")
    lines = []
    if origin:
        how = f"in the backward of {origin['op']}" if origin["phase"] == "backward" else origin["op"]
        lines.append(f"first NaN at {origin['where'] or 'an unknown line'}: {how}, step {origin['step']}")
    if inf and (not origin or inf["step"] <= origin["step"]):
        lines.append(f"the first inf before it: {inf['where'] or 'an unknown line'}: {inf['op']} gave inf at step {inf['step']}")
    if not lines:
        lines.append("goodnight re-ran the script with every torch call checked and did not find where it started "
                     "(it may depend on randomness)")
    where = (origin or {}).get("where") or (inf or {}).get("where") or f.where
    return dataclasses.replace(f, evidence=f.evidence + tuple(lines), where=where)


def _same_crash(a: Finding, b: Finding) -> bool:
    # the same error type at the same line; messages differ between probes (shapes, epoch numbers)
    def kind(f: Finding) -> str:
        return f.title.split(": ", 2)[1] if f.title.count(": ") >= 2 else f.title
    return a.id == b.id == "crash" and a.where == b.where and kind(a) == kind(b)


def _free_bytes(path: str) -> int | None:
    p = Path(path)
    while not p.exists() and p != p.parent:
        p = p.parent
    try:
        return shutil.disk_usage(p).free
    except OSError:
        return None


def _forecast(base: dict, results: list[dict]) -> tuple[dict, dict | None]:
    m = base.get("measures") or {}
    schedule = m.get("schedule") or {}
    train_len = m.get("train_len")
    short_res = next((r for r in results if r["probe"] == "short_epoch"), None)
    short = None
    if short_res:
        short = {"saves": (short_res.get("side_effects") or {}).get("saves") or [],
                 "epochs": (short_res.get("measures") or {}).get("epochs") or 0}
    fc = forecast(base.get("steps") or [], (base.get("side_effects") or {}).get("saves") or [], short,
                  schedule, train_len)
    dsk = None
    if short and short["saves"] and schedule.get("total") and train_len:
        dsk = disk(short["saves"], short["epochs"], schedule["total"] / train_len, _free_bytes(short["saves"][0]["real"]))
    return fc, dsk


def margin_mode(startup: float, step_s: float, remaining: float, branches: int = len(T.LR_MULTS)) -> str | None:
    """replay: one fresh run per multiplier; snapshot: one run, state put back between multipliers."""
    span = T.LR_RAMP_STEPS + T.LR_HOLD_STEPS
    if branches * (startup + (T.LR_NORMAL_STEPS + span) * step_s) * 1.2 <= remaining:
        return "replay"
    if startup + (T.LR_NORMAL_STEPS + branches * span) * step_s <= remaining:
        return "snapshot"
    return None


def probe_timeout(remaining: float, startup: float, steps: int, step_s: float | None) -> float:
    """A probe gets twice what it should take, so one stuck probe cannot eat the whole budget."""
    return min(remaining, 2 * (startup + steps * (step_s or 0.0)) + 30)


def _margin(target: Target, base: dict, tmpdir: Path, t0: float, budget_s: float, startup: float,
            results: list, ran: list, skipped_budget: list) -> tuple[list[Finding], str | None]:
    """Findings, and goodnight's own error when --from-checkpoint matched no model."""
    opts = {s["opt"] for s in base["steps"]}
    if len(opts) > 1:
        return [Finding("UNSEEN", "lr_margin_not_applicable", "LR margin: the script has several optimizers")], None
    if all(s.get("lr") is None for s in base["steps"]):
        return [Finding("UNSEEN", "lr_margin_not_applicable", "LR margin: no learning rate seen")], None
    schedule = (base.get("measures") or {}).get("schedule") or {}
    if schedule.get("unread"):
        return [Finding("UNSEEN", "lr_margin_not_applicable",
                        f"LR margin: {schedule['unread']}, so the peak learning rate is unknown",
                        ("try goodnight --from-checkpoint with a checkpoint saved at the peak",))], None
    scheduled = bool(schedule.get("kind")) and bool(schedule.get("peak"))
    mults = list(T.LR_MULTS) if scheduled else [2.0]  # without a scheduler the baseline already ran at 1x
    step_s = step_seconds(base["steps"]) or 0.0
    span = T.LR_RAMP_STEPS + T.LR_HOLD_STEPS
    mode = margin_mode(startup, step_s, budget_s - (time.monotonic() - t0), len(mults))
    if mode is None:
        skipped_budget.append("LR margin")
        return [], None
    runs = [[m] for m in mults] if mode == "replay" or len(mults) == 1 else [mults]
    branches, out = [], []
    for run in runs:
        remaining = budget_s - (time.monotonic() - t0)
        steps = T.LR_NORMAL_STEPS + len(run) * span
        key = f"lr_margin_{run[0]:g}" if len(run) == 1 else "lr_margin_snapshot"
        spec = _spec(target, key, steps, tmpdir)
        spec |= {"probe": "lr_margin", "mults": run, "peak": schedule.get("peak") if scheduled else None,
                 "mode": "checkpoint" if target.from_checkpoint else ("replay" if len(run) == 1 else "snapshot"),
                 "from_checkpoint": target.from_checkpoint}
        res = run_probe(spec, timeout_s=probe_timeout(remaining, startup, steps, step_s))
        res["key"] = key
        results.append(res)
        m = res.get("measures") or {}
        if target.from_checkpoint:
            fc = m.get("from_checkpoint") or {}
            if fc.get("error") or not fc.get("loaded"):
                why = f" ({fc['error']})" if fc.get("error") else ""
                return [], f"--from-checkpoint: {target.from_checkpoint} holds no state dict that matches the model{why}"
        ran.append(f"LR margin {run[0]:g}x" if len(run) == 1 else
                   "LR margin " + ", ".join(f"{x:g}x" for x in run) + " (snapshots)")
        got = m.get("branches") or []
        branches += got
        if len(run) > 1:
            out.append(Finding("UNSEEN", "lr_margin_snapshot",
                               "The LR margin used one run with snapshots: state outside torch objects (counters in "
                               "your code, a pool in a plain list, the data loader position) was not restored "
                               "between branches"))
        if len(got) < len(run) or any(b["diverged"] for b in got):
            break
    if not any(b["diverged"] for b in branches) and len(branches) < len(mults):
        missing = ", ".join(f"{m:g}x" for m in mults[len(branches):])
        out.append(Finding("UNSEEN", "lr_margin_incomplete",
                           f"LR margin: not finished at {missing} (the probe stopped before its last step)",
                           ("give goodnight more time with --budget",)))
    lf = (base.get("measures") or {}).get("loss_fn") or {}
    classes = lf.get("classes") if lf.get("fn") == "cross_entropy" and not lf.get("smoothing") else None
    return margin_findings(branches, schedule, bool(target.from_checkpoint), classes) + out, None


def _step_gated(results: list[dict], target: Target) -> list[Finding]:
    counts: dict[str, dict[int, int]] = {}
    for res in results:
        for path, lines in ((res.get("measures") or {}).get("coverage") or {}).items():
            mine = counts.setdefault(path, {})
            for line, n in lines.items():
                mine[int(line)] = mine.get(int(line), 0) + n
    if results and all((res.get("measures") or {}).get("coverage_unavailable") for res in results):
        return [Finding("UNSEEN", "coverage_unavailable",
                        "Code that never ran: not checked, another tool (coverage.py or a debugger) holds Python's line monitoring")]
    items = step_gated(counts)
    measured = [res.get("measures") or {} for res in results if (res.get("measures") or {}).get("coverage") is not None]
    if not items and measured and all(m.get("coverage_stopped") for m in measured):
        return [Finding("UNSEEN", "step_gated_unseen",
                        "Code that never ran: not checked, line counting stops when the script compiles")]
    if not items:
        return []
    base = target.script.resolve().parent if target.script else target.cwd.resolve()

    def rel(p):
        try:
            return str(Path(p).relative_to(base))
        except ValueError:
            return p

    first = items[0]
    return [Finding("UNSEEN", "step_gated", f"Code that never ran in {first['hits']} iterations: {first['test']}",
                    tuple(f"{rel(i['file'])}:{i['line']} {i['test']} also never ran" for i in items[1:T.COVERAGE_MAX_LISTED])
                    + ((f"and {len(items) - T.COVERAGE_MAX_LISTED} more",) if len(items) > T.COVERAGE_MAX_LISTED else ()),
                    f"{rel(first['file'])}:{first['line']}")]


def _shown(path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        return str(path.relative_to(Path.cwd()))
    except ValueError:
        return str(path)


def run_session(target: Target, budget_s: float, steps: int = BASELINE_STEPS) -> Report:
    t0 = time.monotonic()
    if target.python and (err := check_python(target.python, target.python_how)):
        return Report(target.label(), [], goodnight_error=err)
    try:
        rules, config_path = load_config(target.script.resolve().parent if target.script else target.cwd.resolve())
    except ConfigError as e:
        return Report(target.label(), [], goodnight_error=str(e))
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
        def probe_run(probe: Probe) -> None:
            nonlocal findings
            applies = probe.applies(base)
            if applies is False:
                return
            if isinstance(applies, str):
                findings.append(Finding("UNSEEN", f"{probe.name}_not_applicable", f"{probe.label}: {applies}"))
                return
            if crashed:
                skipped_crash.append(probe.label)
                return
            remaining = budget_s - (time.monotonic() - t0)
            if remaining < 1.2 * startup + 20:
                skipped_budget.append(probe.label)
                return
            res = run_probe(_spec(target, probe.name, probe.steps(base), tmpdir, probe.env),
                            timeout_s=probe_timeout(remaining, startup, probe.steps(base), step_seconds(base["steps"])))
            results.append(res)
            ran.append(probe.label)
            if probe.name == "nan_origin":
                findings = [_with_origin(f, res.get("measures") or {}) if f.id == "nonfinite" else f for f in findings]
                return
            for f in analyze(res):
                if not any(_same_crash(f, g) for g in findings):
                    findings.append(f)

        # the LR margin before overfit: on a long run a learning rate that breaks at the peak costs the most
        for probe in [p for p in PROBES if p.name not in LATE_PROBES] if base["steps"] else []:
            probe_run(probe)
        if base["steps"] and not crashed:
            more, error_margin = _margin(target, base, tmpdir, t0, budget_s, startup, results, ran, skipped_budget)
            findings += more
            error = error or error_margin
        for probe in [p for p in PROBES if p.name in LATE_PROBES] if base["steps"] else []:
            probe_run(probe)
        findings += _step_gated(results, target)
        fc, dsk = _forecast(base, results)
        if not crashed:  # a run that crashes has no length, and nothing at risk to lose
            findings += judge(fc, dsk)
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

        # distinct files: every probe reruns the script and meets the same files again
        protected = {"redirected": len(set().union(*(s.get("redirected") or {} for s in sides))),
                     "skipped_deletes": len(set().union(*(s.get("skipped") or [] for s in sides))),
                     "blocked_uploads": len(set().union(*(s.get("blocked") or [] for s in sides)))}
        checked = {"steps": len(base["steps"]), "wall_s": time.monotonic() - t0,
                   "startup_s": base.get("startup_s"), "probes": ran}
        if target.python and os.path.abspath(target.python) != os.path.abspath(sys.executable):  # a venv is its path
            checked["python"] = target.python
        findings, silenced, refused = apply_config(
            findings, rules, config_path.parent if config_path else None,
            target.script.resolve().parent if target.script else target.cwd.resolve())
        return Report(target.label(), findings, protected, error, checked,
                      {res.get("key", res["probe"]): res.get("measures") or {} for res in results}, fc,
                      silenced, refused, _shown(config_path))
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
