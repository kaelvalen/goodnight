"""Run goodnight on every healthy_*/broken_* test script and tools/calibration_extra/*.py (all healthy),
then print, for each threshold, the raw metric per script: the healthy maximum must stay below the
threshold and the broken minimum above it. Usage: uv run python tools/calibrate.py"""

import json
import math
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from goodnight import thresholds as T  # noqa: E402

SCRIPTS = sorted(ROOT.glob("tests/scripts/healthy_*.py")) + sorted(ROOT.glob("tests/scripts/broken_*.py")) \
    + sorted(ROOT.glob("tools/calibration_extra/*.py"))


def run(script: Path, work: Path) -> dict:
    d = work / script.stem
    d.mkdir()
    shutil.copy(script, d / script.name)
    env = {"CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin"} | {k: v for k, v in __import__("os").environ.items()
                                                                    if k in ("HOME", "PATH", "USER", "TMPDIR")}
    subprocess.run([sys.executable, "-m", "goodnight.cli", "--report-dir", str(d), script.name], cwd=d, env=env,
                   capture_output=True, timeout=900)
    return json.loads((d / "goodnight-report.json").read_text())


def metrics(rep: dict) -> dict:
    p = rep.get("probes", {})
    b = p.get("baseline", {})
    out = {}
    lf = b.get("loss_fn") or {}
    if lf.get("fn") == "cross_entropy" and lf.get("classes") and not lf.get("smoothing") and lf.get("first") is not None:
        c = math.log(lf["classes"])
        out["initial_loss_ratio"] = lf["first"] / c
        out["initial_loss_excess"] = lf["first"] - c
    ld = b.get("loader")
    if ld:
        w, s = ld["wait_s"][T.LOADER_SKIP_FIRST:], ld["step_s"][T.LOADER_SKIP_FIRST:]
        if s and sum(s) > 0:
            out["loader_share"] = sum(w) / sum(s)
            out["loader_wait"] = sum(w) / len(w)
    inp = b.get("inputs") or {}
    if inp.get("constant"):
        out["constant_channels"] = len(inp["constant"])
    if isinstance(b.get("leak"), list) and b["leak"]:
        out["leak_r2"] = max(r["r2"] for r in b["leak"])
    if isinstance(b.get("train_eval"), dict) and "rel_diff" in b["train_eval"]:
        out["train_eval"] = b["train_eval"]["rel_diff"]
    for probe in ("baseline", "eager"):
        if isinstance(p.get(probe, {}).get("clamps"), list) and p[probe]["clamps"]:
            out["clamp_sat"] = max(r["sat"] for r in p[probe]["clamps"])
    of = p.get("overfit", {}).get("overfit")
    if of and of["start"] > 0 and not p["overfit"].get("lr_rising"):
        out["overfit_ratio"] = of["end"] / of["start"]
    out["findings"] = [f"{f['level']}:{f['id']}" for f in rep["findings"] if f["level"] != "UNSEEN"]
    return out


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        with ThreadPoolExecutor(4) as pool:
            reports = dict(zip(SCRIPTS, pool.map(lambda s: run(s, Path(tmp)), SCRIPTS)))
    rows = {s: metrics(r) for s, r in reports.items()}
    keys = sorted({k for m in rows.values() for k in m if k != "findings"})
    for k in keys:
        print(f"\n{k}")
        for s, m in sorted(rows.items(), key=lambda kv: kv[1].get(k, -1)):
            if k in m:
                kind = "broken " if s.name.startswith("broken_") else "healthy"
                print(f"  {kind}  {m[k]:10.4f}  {s.relative_to(ROOT)}")
    print("\nfindings")
    for s, m in rows.items():
        print(f"  {s.relative_to(ROOT)}: {', '.join(m['findings']) or '-'}")


if __name__ == "__main__":
    main()
