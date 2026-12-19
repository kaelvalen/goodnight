"""Probe subprocess: install the sandbox and the instruments, run the user's script, write the result."""

import builtins
import json
import os
import runpy
import signal
import sys
import time
import traceback
from pathlib import Path

from .instruments import Recorder, StopProbe
from .sandbox import Policy, SideEffectLog, default_exempt, install

HERE = os.path.dirname(os.path.abspath(__file__))


def _where(exc: BaseException, roots: list[str]) -> str | None:
    """Last traceback frame in the user's own code, as `relpath:line`."""
    for frame in reversed(traceback.extract_tb(exc.__traceback__)):
        f = os.path.abspath(frame.filename)
        if "site-packages" in f or f.startswith(HERE):
            continue
        for root in roots:
            if f.startswith(root + os.sep):
                return f"{os.path.relpath(f, root)}:{frame.lineno}"
    return None


def _tail(exc: BaseException) -> str:
    """The traceback without runpy's and goodnight's own frames, last 20 lines."""
    frames = [f for f in traceback.extract_tb(exc.__traceback__)
              if not f.filename.startswith("<frozen") and not os.path.abspath(f.filename).startswith(HERE)]
    text = "".join(traceback.StackSummary.from_list(frames).format())
    text += "".join(traceback.format_exception_only(type(exc), exc))
    return "\n".join(text.splitlines()[-20:])


def _raised_while_stopping(e: BaseException) -> bool:
    seen = set()
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        if isinstance(e, StopProbe):
            return True
        e = e.__context__
    return False


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    real_open = builtins.open
    t_start = time.perf_counter()
    spec = json.loads(Path(argv[0]).read_text())
    target = spec["target"]
    script = os.path.abspath(target["script"]) if target["script"] else None
    roots = [os.path.dirname(script)] if script else []
    roots.append(os.path.abspath(target["cwd"]))
    log = SideEffectLog()
    rec = Recorder(spec["steps"])
    result: dict = {"probe": spec["probe"], "status": "crashed", "startup_s": None, "wall_s": 0.0,
                    "steps": [], "error": None, "side_effects": None}
    stopping = {"timeout": False}

    def on_term(signum, frame):
        stopping["timeout"] = True
        raise StopProbe()

    signal.signal(signal.SIGTERM, on_term)
    sys.dont_write_bytecode = True
    try:
        install(Policy(Path(spec["tmpdir"]), spec["session_start_ns"], default_exempt()), log)
        with rec:
            if script:
                sys.argv = [script, *target["args"]]
                sys.path[0] = os.path.dirname(script)
                runpy.run_path(script, run_name="__main__")
            else:
                sys.argv = [target["module"], *target["args"]]
                runpy.run_module(target["module"], run_name="__main__", alter_sys=True)
        result["status"] = "finished"
    except StopProbe:
        result["status"] = "timeout" if stopping["timeout"] else "done"
    except SystemExit as e:
        if e.code in (None, 0):
            result["status"] = "finished"
        else:
            result["error"] = {"type": "SystemExit", "message": f"exit code {e.code}",
                               "where": _where(e, roots), "tail": ""}
    except BaseException as e:  # the script's own failure is the finding
        if _raised_while_stopping(e):  # user cleanup code failing while StopProbe unwound the script
            result["status"] = "timeout" if stopping["timeout"] else "done"
            result["error"] = {"type": type(e).__name__, "message": str(e), "where": _where(e, roots),
                               "tail": _tail(e), "during_stop": True}
        else:
            result["error"] = {"type": type(e).__name__, "message": str(e), "where": _where(e, roots),
                               "tail": _tail(e)}
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        result["steps"] = rec.steps
        result["wall_s"] = time.perf_counter() - t_start
        if rec.steps:
            result["startup_s"] = (rec.t0 - t_start) + rec.steps[0]["t"]
        result["side_effects"] = log.to_dict()
        with real_open(spec["result"], "w") as f:
            json.dump(result, f)
    return 0


if __name__ == "__main__":
    sys.exit(main())
