"""Start a probe subprocess and wait for it within its time share."""

import json
import os
import signal
import subprocess
import sys
from pathlib import Path

GRACE_S = 10


def run_probe(spec: dict, timeout_s: float) -> dict:
    tmpdir = Path(spec["tmpdir"])
    tmpdir.mkdir(parents=True, exist_ok=True)
    probe = spec["probe"]
    spec_path = tmpdir / f"{probe}.spec.json"
    spec_path.write_text(json.dumps(spec))
    result_path = Path(spec["result"])
    log_path = tmpdir / f"{probe}.log"
    # goodnight on the path of the project's interpreter, which need not have it installed; only goodnight:
    # its parent folder is a whole site-packages when goodnight is a tool install (pipx, uv tool), torch included
    only = tmpdir / "pythonpath"
    if not (only / "goodnight").exists():
        only.mkdir(exist_ok=True)
        (only / "goodnight").symlink_to(Path(__file__).resolve().parent, target_is_directory=True)
    path = os.pathsep.join(p for p in (str(only), os.environ.get("PYTHONPATH")) if p)
    # experiment trackers stay local: a probe is not a run, and the real run's dashboard must not fill with them
    trackers = {"WANDB_MODE": "disabled", "MLFLOW_TRACKING_URI": (tmpdir / "mlruns").as_uri(),
                "COMET_START_ONLINE": "false", "COMET_OFFLINE_DIRECTORY": str(tmpdir / "comet")}
    env = os.environ | trackers | {"GOODNIGHT_PROBE": probe, "PYTHONDONTWRITEBYTECODE": "1",
                                   "PYTHONPATH": path} | spec.get("env", {})
    with open(log_path, "wb") as log:
        proc = subprocess.Popen([spec.get("python") or sys.executable, "-m", "goodnight.runner", str(spec_path)],
                                cwd=spec["target"]["cwd"], env=env, stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        timed_out = False
        try:
            proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            proc.send_signal(signal.SIGTERM)  # the runner writes the steps it has, then exits
            try:
                proc.wait(timeout=GRACE_S)
            except subprocess.TimeoutExpired:
                pass
        try:  # data loader workers and anything else the script started
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
    if result_path.exists():
        result = json.loads(result_path.read_text())
        if timed_out:
            result["status"] = "timeout"
        return result
    tail = "\n".join(log_path.read_text(errors="replace").splitlines()[-20:])
    return {"probe": probe, "status": "timeout" if timed_out else "crashed", "startup_s": None,
            "wall_s": timeout_s if timed_out else 0.0, "steps": [],
            "error": None if timed_out else {"type": "ProcessDied", "message": f"exit code {proc.returncode}",
                                             "where": None, "tail": tail},
            "side_effects": None}
