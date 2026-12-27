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
from goodnight.trends import fit_line  # noqa: E402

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
    mem = b.get("memory") or {}
    series = [r for r in mem.get("series") or [] if r[0] >= T.MEM_SKIP_STEPS]
    if len(series) >= 3:
        slope, _, r2 = fit_line([r[0] for r in series], [r[1] for r in series])
        out["mem_growth_mb"] = (series[-1][1] - series[0][1]) / 2**20
        out["mem_r2"] = r2
        out["mem_slope_mb"] = slope / 2**20
    late = [r for r in b.get("scaler") or [] if r[0] >= T.SCALER_SKIP_STEPS]
    if late:
        out["scaler_drops"] = sum(1 for r in late if r[2] < r[1])
    if b.get("fp16_max"):
        out["fp16_max"] = max(r["max"] for r in b["fp16_max"])
    for key, m in p.items():
        for br in (m.get("branches") or []) if key.startswith("lr_margin") else []:
            held = [x for x in br["losses"][T.LR_RAMP_STEPS:] if x is not None and math.isfinite(x)][-10:]
            if br["pre_loss"] and held:
                out[f"margin_ratio_{br['mult']:g}x"] = sorted(held)[len(held) // 2] / br["pre_loss"]
    by = {}  # mult -> (pre median, held median), across the replay probes or one snapshot probe
    for key, m in p.items():
        for br in (m.get("branches") or []) if key.startswith("lr_margin") else []:
            held = [x for x in br["losses"][T.LR_RAMP_STEPS:] if x is not None and math.isfinite(x)][-10:]
            pre = [x for x in br.get("pre") or [br["pre_loss"]] if x is not None]
            if held and pre and not br["diverged"]:
                by[br["mult"]] = (sorted(pre)[len(pre) // 2], sorted(held)[len(held) // 2])
    if 0.25 in by:
        pre, held = by[0.25]
        out["margin_learned_0.25x"] = (pre - held) / abs(pre) if pre else 0.0
        for mult in (1.0, 2.0):
            if mult in by and pre - held > 0:
                out[f"margin_progress_{mult:g}x"] = (by[mult][0] - by[mult][1]) / (pre - held)
    gated = [f for f in rep["findings"] if f["id"] == "step_gated"]
    if gated:
        out["step_gated"] = len(gated[0]["evidence"])
    if (rep.get("forecast") or {}).get("eta_s"):
        out["eta_h"] = rep["forecast"]["eta_s"] / 3600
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
