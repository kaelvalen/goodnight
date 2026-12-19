"""Turn a baseline probe result into findings. Only facts here: every FAIL is something that happened."""

import math
from collections import defaultdict

from .findings import Finding

MIN_RECORDS_FOR_DEAD = 3


def _finite(x) -> bool:
    return x is None or math.isfinite(x)


def _crash(result: dict) -> list[Finding]:
    status, error = result["status"], result.get("error")
    if status == "timeout":
        return [Finding("UNSEEN", "probe_timeout",
                        f"The baseline ran out of time after {len(result['steps'])} steps; later steps were not checked")]
    if error and error.get("during_stop"):
        return [Finding("UNSEEN", "cleanup_raised",
                        f"The script's cleanup code raised after goodnight stopped it: {error['type']}: {error['message']}",
                        (), error.get("where"))]
    if status != "crashed" or not error:
        return []
    if error["type"] == "Blocked":
        return [Finding("UNSEEN", "upload_blocked",
                        "The script writes to the Hugging Face Hub; goodnight blocked it, so the code after that call was not tested",
                        (error["message"],), error.get("where"))]
    tail = tuple(line for line in (error.get("tail") or "").splitlines() if line.strip())[-6:]
    return [Finding("FAIL", "crash", f"The script crashed: {error['type']}: {error['message']}", tail, error.get("where"))]


def _nonfinite(steps: list[dict]) -> list[Finding]:
    for s in steps:
        if not _finite(s["loss"]):
            return [Finding("FAIL", "nonfinite", f"The loss became {s['loss']} at step {s['i']}",
                            (f"last finite loss: {_last_finite_loss(steps, s['i'])}",))]
        if s["nonfinite"]:
            names = ", ".join(s["nonfinite"][:5]) + (" ..." if len(s["nonfinite"]) > 5 else "")
            return [Finding("FAIL", "nonfinite", f"Non-finite gradient at step {s['i']} in {names}",
                            (f"loss at that step: {s['loss']}",))]
    return []


def _last_finite_loss(steps: list[dict], before: int):
    finite = [s["loss"] for s in steps if s["i"] < before and s["loss"] is not None and math.isfinite(s["loss"])]
    return finite[-1] if finite else "none"


def _dead(steps: list[dict]) -> list[Finding]:
    by_opt: dict[int, list[dict]] = defaultdict(list)
    for s in steps:
        by_opt[s["opt"]].append(s)
    dead: list[str] = []
    short: list[int] = []
    for records in by_opt.values():
        if len(records) < MIN_RECORDS_FOR_DEAD:
            short.append(len(records))
            continue
        names = {n for r in records for n in (*r["grads"], *r["none_grads"])}
        for n in sorted(names):
            if all(n in r["none_grads"] or (n in r["grads"] and r["grads"][n][1] == 1.0) for r in records):
                dead.append(n)
    out = [Finding("UNSEEN", "dead_param_short",
                   f"The dead-parameter check needs {MIN_RECORDS_FOR_DEAD} steps per optimizer and saw {min(short)}")
           ] if short else []
    if not dead:
        return out
    n = len(dead)
    return out + [Finding("FAIL", "dead_param",
                    f"{n} trainable parameter{'s' if n > 1 else ''} never got a gradient in {len(steps)} steps",
                    tuple(dead[:20]) + ((f"... and {n - 20} more",) if n > 20 else ()))]


def analyze_baseline(result: dict) -> list[Finding]:
    steps = result.get("steps") or []
    findings = _crash(result) + _nonfinite(steps) + _dead(steps)
    if not steps and result["status"] in ("done", "finished"):
        findings.append(Finding("UNSEEN", "no_steps", "goodnight saw no optimizer step; nothing was checked"))
    return findings
