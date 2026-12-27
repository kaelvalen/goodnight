import json
from dataclasses import dataclass, field
from pathlib import Path

from .findings import Finding, duration

SAFE = "Safe to sleep."
NOT_SAFE = "Don't go to bed yet."
NOT_CHECKED = "goodnight could not check this run."
LEVELS = ("FAIL", "WARN", "UNSEEN")


@dataclass
class Report:
    target: str
    findings: list[Finding]
    protected: dict[str, int] = field(default_factory=dict)
    goodnight_error: str | None = None
    checked: dict | None = None  # steps, wall_s, startup_s of the baseline: what the verdict rests on
    probes: dict[str, dict] = field(default_factory=dict)  # raw measures per probe, for calibration
    forecast: dict | None = None  # the full run: total, total_from, step_s, eta_s, ckpt_every_s
    silenced: list[Finding] = field(default_factory=list)  # by the owner's ignore rules
    refused: list[dict] = field(default_factory=list)  # ignore rules that name a FAIL
    config: str | None = None  # the file the rules came from


def verdict(r: Report) -> str:
    if r.goodnight_error:
        return NOT_CHECKED
    if any(f.level == "FAIL" for f in r.findings):
        return NOT_SAFE
    warns = sum(f.level == "WARN" for f in r.findings)
    return f"Sleep at your own risk: {_count(warns, 'warning', 'warnings')}." if warns else SAFE


def exit_code(r: Report) -> int:
    """0 safe, 1 a FAIL, 2 goodnight could not check, 3 warnings only (silence a deliberate one in the config)."""
    if r.goodnight_error:
        return 2
    if any(f.level == "FAIL" for f in r.findings):
        return 1
    return 3 if any(f.level == "WARN" for f in r.findings) else 0


def _count(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


def _duration(s: float) -> str:
    return duration(s)


def _protection_line(p: dict[str, int]) -> str | None:
    parts = [_count(n, one, many) for n, one, many in (
        (p.get("redirected", 0), "write redirected", "writes redirected"),
        (p.get("skipped_deletes", 0), "delete skipped", "deletes skipped"),
        (p.get("blocked_uploads", 0), "upload blocked", "uploads blocked"),
    ) if n]
    return "goodnight protected your files: " + ", ".join(parts) if parts else None


def render_text(r: Report) -> str:
    lines = [f"goodnight: {r.target}", ""]
    for level in LEVELS:
        group = [f for f in r.findings if f.level == level]
        if not group:
            continue
        lines.append(level)
        for f in group:
            lines.append(f"  {f.title}")
            if f.where:
                lines.append(f"    at {f.where}")
            lines.extend(f"    {e}" for e in f.evidence)
        lines.append("")
    if r.goodnight_error:
        lines += [r.goodnight_error, ""]
    if (p := _protection_line(r.protected)):
        lines += [p, ""]
    if r.silenced:
        ids = ", ".join(dict.fromkeys(f.id for f in r.silenced))
        lines.append(f"Silenced by {r.config}: {len(r.silenced)} ({ids})")
    lines += [f"{r.config} asks to silence {rule['id']}, a FAIL: goodnight does not silence facts" for rule in r.refused]
    if r.checked and r.checked.get("steps"):
        c = r.checked
        startup = f" (startup {_duration(c['startup_s'])})" if c.get("startup_s") is not None else ""
        probes = f"; probes: {', '.join(c['probes'])}" if c.get("probes") else ""
        probes += f"; Python: {c['python']}" if c.get("python") else ""
        lines.append(f"Checked {_count(c['steps'], 'optimizer step', 'optimizer steps')} in {_duration(c['wall_s'])}"
                     f"{startup}{probes}.")
    fc = r.forecast or {}
    if fc.get("eta_s"):
        lines.append(f"The full run: {fc['total']} steps ({fc['total_from']}), about {duration(fc['eta_s'])}.")
    lines.append(verdict(r))
    return "\n".join(lines) + "\n"


def write_files(r: Report, directory: Path) -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    md = directory / "goodnight-report.md"
    js = directory / "goodnight-report.json"
    md.write_text("# goodnight report\n\n```\n" + render_text(r) + "```\n")
    js.write_text(json.dumps({
        "target": r.target,
        "verdict": verdict(r),
        "exit_code": exit_code(r),
        "findings": [f.to_dict() for f in r.findings],
        "protected": r.protected,
        "goodnight_error": r.goodnight_error,
        "checked": r.checked,
        "probes": r.probes,
        "forecast": r.forecast,
        "silenced": [f.to_dict() for f in r.silenced],
        "refused": r.refused,
    }, indent=2) + "\n")
    return md, js
