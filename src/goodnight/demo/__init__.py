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
# code gated on a step no probe reaches cannot be run, only listed (UNSEEN): the verdict stays "Safe to sleep."
LISTED_ONLY = {"step_gated.py"}


def _story(name: str) -> str:
    return (HERE / name).read_text().splitlines()[0].strip('"')


def _check(folder: Path, name: str) -> tuple[str, bool]:
    """The report's text, and whether goodnight did what it can for this script: stop the run on its
    real problem (a FAIL or a WARN, any verdict but "Safe to sleep."), or list it when it cannot run it."""
    work = folder / name.removesuffix(".py")
    work.mkdir()
    shutil.copy(HERE / name, work / name)
    proc = subprocess.run([sys.executable, "-m", "goodnight.cli", "--budget", "2m", "--python", sys.executable, name],
                          cwd=work, env=os.environ | {"CUDA_VISIBLE_DEVICES": ""}, capture_output=True, text=True)
    report = work / "goodnight-report.json"
    data = json.loads(report.read_text()) if report.exists() else {"findings": [], "exit_code": 2}
    found = SCRIPTS[name] in [f["id"] for f in data["findings"]]
    stopped = data["exit_code"] in (1, 3)
    return proc.stdout or proc.stderr, found and (stopped or name in LISTED_ONLY)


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
    listed = ", ".join(sorted(LISTED_ONLY))
    print(f"goodnight stopped {len(SCRIPTS) - len(LISTED_ONLY)} of {len(SCRIPTS)} runs before bed, "
          f"and listed the code it could not reach in {listed}")
    return 0
