"""goodnight demo: six scripts that would each ruin a night, checked the way goodnight checks yours."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
# each script, and the finding that is its real problem
SCRIPTS = {"unbounded_exp.py": "nonfinite", "clamp_grad.py": "clamp_saturates", "leak_channel.py": "leak",
           "ckpt_mismatch.py": "ckpt_mismatch", "lr_peak.py": "lr_margin", "step_gated.py": "step_gated"}


def _story(name: str) -> str:
    return (HERE / name).read_text().splitlines()[0].strip('"')


def _check(folder: Path, name: str) -> tuple[str, bool]:
    work = folder / name.removesuffix(".py")
    work.mkdir()
    shutil.copy(HERE / name, work / name)
    proc = subprocess.run([sys.executable, "-m", "goodnight.cli", "--budget", "2m", "--python", sys.executable, name],
                          cwd=work, env=os.environ | {"CUDA_VISIBLE_DEVICES": ""}, capture_output=True, text=True)
    report = work / "goodnight-report.json"
    ids = [f["id"] for f in json.loads(report.read_text())["findings"]] if report.exists() else []
    return proc.stdout or proc.stderr, SCRIPTS[name] in ids


def run() -> int:
    print(f"goodnight demo: checking {len(SCRIPTS)} broken training scripts on the CPU\n", flush=True)
    folder = Path(tempfile.mkdtemp(prefix="goodnight-demo-"))
    try:
        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(lambda n: _check(folder, n), SCRIPTS))
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    for name, (text, _) in zip(SCRIPTS, results):
        print(f"{name}: {_story(name)}\n")
        print("  " + text.rstrip().replace("\n", "\n  ") + "\n")
    missed = [name for name, (_, caught) in zip(SCRIPTS, results) if not caught]
    if missed:
        print(f"goodnight missed {', '.join(missed)}: please report this, it is a bug")
        return 2
    print(f"goodnight caught {len(SCRIPTS)} of {len(SCRIPTS)}")
    return 0
