"""Which Python runs the probes: the project's own, so its packages are there (goodnight itself may be
installed with uv tool or pipx, in an environment without the project's dependencies)."""

import os
import subprocess
import sys
from pathlib import Path

OWN = "goodnight's own"


def _venv_python(folder: Path) -> str | None:
    for name in (".venv", "venv"):
        py = folder / name / "bin" / "python"
        if py.exists():
            return str(py)
    return None


def find(target, cli_python: str | None) -> tuple[str, str]:
    """(interpreter, how it was chosen)."""
    if cli_python:
        return cli_python, "--python"
    active = os.environ.get("VIRTUAL_ENV")
    if active and (Path(active) / "bin" / "python").exists():
        return str(Path(active) / "bin" / "python"), "VIRTUAL_ENV"
    cwd = Path(target.cwd).resolve()
    start = Path(target.script).resolve().parent if target.script else cwd
    folders = [start]
    if start.is_relative_to(cwd):  # up to the working directory, never above it (a ~/.venv is not the project's)
        folders = [p for p in [start, *start.parents] if p.is_relative_to(cwd)]
    elif cwd not in folders:
        folders.append(cwd)
    for folder in folders:
        py = _venv_python(folder)
        if py:
            return py, ".venv next to the script"
    conda = os.environ.get("CONDA_PREFIX")  # an active conda env, with goodnight installed elsewhere (pipx, uv tool)
    if conda and (Path(conda) / "bin" / "python").exists() and Path(conda).resolve() != Path(sys.prefix).resolve():
        return str(Path(conda) / "bin" / "python"), "CONDA_PREFIX"
    return sys.executable, OWN


def check(python: str, how: str) -> str | None:
    """goodnight's error text when `python` cannot run the probes, else None."""
    def error(reason: str) -> str:
        return f"goodnight runs your script with {python} ({how}), which {reason}; pass --python PATH to choose another"

    if not os.path.exists(python):
        return error("does not exist")
    try:
        proc = subprocess.run([python, "-c", "import sys; print('%d.%d' % sys.version_info[:2]); import torch"],
                              capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired) as e:
        return error(f"could not be started ({type(e).__name__})")
    version = (proc.stdout.strip().splitlines() or [""])[0]
    try:
        major, minor = map(int, version.split("."))
    except ValueError:
        return error(f"did not report its version ({version or 'no output'})")
    if (major, minor) < (3, 11):
        return error(f"is Python {major}.{minor}; goodnight needs 3.11 or newer")
    if proc.returncode != 0:
        last = (proc.stderr.strip().splitlines() or ["unknown error"])[-1]
        return error(f"cannot import torch: {last}")
    return None
