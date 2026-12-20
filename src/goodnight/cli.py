"""goodnight [--budget 8m] [--report-dir DIR] (SCRIPT | -m MODULE) [ARGS...]"""

import re
import dataclasses
import os
import sys
from pathlib import Path

from .report import exit_code, render_text, write_files
from .interpreter import find
from .session import Target, run_session

USAGE = """usage: goodnight [--budget 8m] [--steps N] [--from-checkpoint PATH] [--python PATH] [--report-dir DIR] (SCRIPT | -m MODULE) [ARGS...]
       goodnight demo     six broken scripts, and what goodnight finds in each
       goodnight --version

Runs your training script for a few minutes before the long run and tells you whether it is safe
to go to sleep. Everything after SCRIPT (or -m MODULE) is passed to your script unchanged.

  --budget TIME      time for all probes: 90s, 8m, 1h (default 8m)
  --steps N          optimizer steps of the full run, when your scheduler does not say (for the ETA)
  --from-checkpoint PATH  test the learning-rate margin from these weights instead of fresh ones
  --python PATH      the Python that runs your script (default: an active or nearby .venv, an active conda env, else goodnight's)
  --report-dir DIR   where goodnight-report.md/.json go (default: the script's directory)
"""


def parse_budget(text: str) -> int:
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([smh]?)\s*", text)
    if not m:
        raise ValueError(f"cannot read budget {text!r}; use e.g. 90s, 8m or 1h")
    return int(float(m.group(1)) * {"": 1, "s": 1, "m": 60, "h": 3600}[m.group(2)])


def _parse(argv: list[str]) -> tuple[Target, int, Path | None]:
    budget, report_dir, steps, from_ckpt, python, i = "8m", None, None, None, None, 0
    while i < len(argv):
        a = argv[i]
        if a in ("-h", "--help"):
            print(USAGE)
            raise SystemExit(0)
        if a == "--steps":
            if i + 1 >= len(argv) or not argv[i + 1].isdigit():
                raise ValueError("--steps needs a whole number, like 20000")
            steps = int(argv[i + 1])
            i += 2
            continue
        if a == "--python":
            if i + 1 >= len(argv):
                raise ValueError("--python needs a path, like .venv/bin/python")
            python = argv[i + 1]
            i += 2
            continue
        if a == "--from-checkpoint":
            if i + 1 >= len(argv) or not os.path.isfile(argv[i + 1]):
                raise ValueError(f"--from-checkpoint: no such file: {argv[i + 1] if i + 1 < len(argv) else ''}")
            from_ckpt = os.path.abspath(argv[i + 1])
            i += 2
            continue
        if a in ("--budget", "--report-dir") and i + 1 >= len(argv):
            raise ValueError(f"{a} needs a value, like {'8m' if a == '--budget' else './reports'}")
        if a in ("--budget", "--report-dir"):
            if a == "--budget":
                budget = argv[i + 1]
            else:
                report_dir = Path(argv[i + 1])
            i += 2
        elif a == "-m" and i + 1 < len(argv):
            return (Target(None, argv[i + 1], argv[i + 2:], Path.cwd(), steps, from_ckpt, python), parse_budget(budget),
                    report_dir)
        elif a.startswith("-"):
            raise ValueError(f"unknown option {a}\n\n{USAGE}")
        else:
            return (Target(Path(a), None, argv[i + 1:], Path.cwd(), steps, from_ckpt, python), parse_budget(budget),
                    report_dir)
    raise ValueError(USAGE)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if args == ["--version"]:
        from . import __version__
        print(f"goodnight {__version__}")
        return 0
    if args == ["demo"]:
        from .demo import run
        return run()
    try:
        target, budget_s, report_dir = _parse(sys.argv[1:] if argv is None else argv)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    if target.script and not target.script.is_file():
        print(f"goodnight: no such script: {target.script}", file=sys.stderr)
        return 2
    python, how = find(target, target.python)
    report = run_session(dataclasses.replace(target, python=python, python_how=how), budget_s)
    print(render_text(report), end="")
    out = report_dir or (target.script.resolve().parent if target.script else target.cwd)
    write_files(report, out)
    return exit_code(report)


if __name__ == "__main__":
    sys.exit(main())
