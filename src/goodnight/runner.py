"""Probe subprocess: install the sandbox and the instruments, run the user's script, write the result."""

import builtins
import json
import os
import re
import runpy
import signal
import sys
import time
import traceback
import warnings
from pathlib import Path

from . import api, ckpt, post
from .api import ProbeHooks
from . import thresholds as T
from .instruments import Recorder, StopProbe
from .trends import memory_limit, memory_now
from .coverage import LineCounter
from .margin import MarginDriver, SnapshotDriver, diverged
from .schedule import SchedulerTap, describe
from .taps import LoaderTap, LossTap
from .watch import ClampWatch, NanWatch, user_path
from .sandbox import Policy, SideEffectLog, default_exempt, install

HERE = os.path.dirname(os.path.abspath(__file__))


def _where(exc: BaseException, roots: list[str]) -> str | None:
    """Last traceback frame in the user's own code, as `relpath:line`."""
    for frame in reversed(traceback.extract_tb(exc.__traceback__)):
        rel = user_path(frame.filename, roots)
        if rel is not None:
            return f"{rel}:{frame.lineno}"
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


def _measures(rec: Recorder, loader: LoaderTap, losses: LossTap) -> dict:
    m: dict = {}
    first = next((c for c in losses.calls if c["step"] == 0), None)
    m["loss_fn"] = None if first is None else {"fn": first["fn"], "classes": first["classes"],
                                               "smoothing": first["smoothing"], "first": first["value"]}
    if loader.train_loader_id is None:
        m["loader"] = None
    else:
        ts = [s["t"] for s in rec.steps]
        m["loader"] = {"wait_s": [s["wait"] or 0.0 for s in rec.steps],
                       "step_s": [b - a for a, b in zip([0.0] + ts, ts)]}
    return m


def _is_checkpoint(path: str) -> bool:
    """A file named like a checkpoint but written as bytes may be data (np.tofile's train.bin): torch zip,
    pickle and safetensors headers only."""
    try:
        with open(path, "rb") as f:
            head = f.read(9)
    except OSError:
        return False
    return head[:4] == b"PK\x03\x04" or head[:1] == b"\x80" or head[8:9] == b"{"


def _roundtrips(saves: list[dict], roots, main=None) -> list[dict]:
    last: dict[str, dict] = {}
    saves = [s for s in saves if not s.get("sniff") or _is_checkpoint(s["target"])]
    for s in saves:
        last.pop(s["real"], None)
        last[s["real"]] = s  # latest write of each path, in order
    rows = []
    # a checkpoint the script removed since (keep-last-N rotation) is not there to load
    for s in [s for s in last.values() if os.path.exists(s["target"])][-3:]:
        try:
            saved_main = sys.modules.get("__main__")
            if main is not None:
                sys.modules["__main__"] = main
            try:
                row = ckpt.roundtrip(s["target"], s["kind"], roots)
            finally:
                sys.modules["__main__"] = saved_main
        except BaseException as e:  # noqa: BLE001  goodnight's own failure is never a finding
            row = {"path": s["target"], "ok": True, "error": None, "full_unpickle": False, "matched": None,
                   "missing": [], "unexpected": [], "mismatched": [], "skipped": f"goodnight error: {e}"}
        row["path"] = s["real"]
        rows.append(row)
    return rows


def _branches(mults: list[float], steps: list[dict], result: dict, mode: str, stalled: bool = False) -> list[dict]:
    """One row per multiplier that ran to its end, or diverged on the way; an unfinished quiet one ends the list."""
    n, span = T.LR_NORMAL_STEPS, T.LR_RAMP_STEPS + T.LR_HOLD_STEPS
    losses = [s["loss"] for s in steps]
    if len(losses) < n:
        return []
    pre = losses[n - 5:n]
    out = []
    for b, mult in enumerate(mults):
        part = losses[n + b * span:n + (b + 1) * span]
        bad, why = diverged(pre, part, T.LR_RAMP_STEPS)
        done = len(part) == span
        e = result.get("error")
        if not bad and not done and stalled:
            bad, why = True, (f"the GradScaler skipped every optimizer step after step {len(steps)}: "
                              "the gradients were inf at this learning rate")
        if not bad and not done and result["status"] == "crashed" and e:
            bad, why = True, f"the script raised {e['type']}: {e['message']} at step {len(steps)}"
        if not (bad or done):
            break
        out.append({"mult": mult, "mode": mode, "pre_loss": losses[n - 1], "pre": pre, "losses": part,
                    "diverged": bad, "reason": why})
        if not done:
            break
    return out


def torch_anomaly(traces: list[str]) -> None:
    """Anomaly mode: backward raises at the first function returning NaN, after warning with the forward
    stack of the op that made it."""
    import torch

    torch.autograd.set_detect_anomaly(True)
    warnings.filterwarnings("always", message="Error detected in")
    real = warnings.showwarning

    def show(message, *args, **kwargs):
        if str(message).startswith("Error detected in"):
            traces.append(str(message))
        return real(message, *args, **kwargs)

    warnings.showwarning = show


def _backward_origin(error: dict | None, traces: list[str], roots: list[str], step: int) -> dict | None:
    m = re.search(r"Function '(\w+)' returned nan values", (error or {}).get("message", ""))
    if not m:
        return None
    where = None
    for trace in traces[-1:]:
        for f, line in re.findall(r'File "(.+?)", line (\d+)', trace):
            rel = user_path(f, roots)
            if rel is not None:
                where = f"{rel}:{line}"  # keep the innermost one in the user's code
    return {"kind": "nan", "phase": "backward", "op": m.group(1), "where": where, "step": step}


def _post(rec: Recorder, loader: LoaderTap, losses: LossTap) -> dict:
    """Checks on the live model and data after the last step. A goodnight error here is never a finding."""
    out: dict = {}

    def guarded(key, fn):
        try:
            out[key] = fn()
        except Exception as e:  # noqa: BLE001
            out[key] = {"skipped": f"goodnight error: {type(e).__name__}: {e}"}

    def tail():
        ds = loader.datasets.get(loader.train_loader_id) if loader.train_loader_id is not None else None
        if ds is None:
            return {"skipped": "no DataLoader fed the training steps"}
        return post.tail(ds, T.TAIL_SAMPLES, T.TAIL_SECONDS)

    def inputs():
        constant = []
        samples = 0
        for name, (lo, hi, n) in rec.channels.items():
            samples = max(samples, n)
            for c in (lo == hi).nonzero().flatten().tolist():
                constant.append({"arg": name, "channel": c, "value": float(lo[c]), "samples": n})
        return {"samples": samples, "constant": constant}

    def leak():
        best: dict[tuple, dict] = {}
        pairs = [(inp, losses.targets[s]) for s, inp in rec.samples if s in losses.targets]
        if not pairs:
            return {"skipped": "no target seen in a loss function"}
        for inp, target in pairs:
            rows = post.leak(inp, target)
            if isinstance(rows, dict):
                return rows
            for r in rows:  # the lower R^2 of the two steps: a leak holds in every batch
                k = (r["arg"], r["channel"])
                if k not in best or r["r2"] < best[k]["r2"]:
                    best[k] = r
        return list(best.values())

    def train_eval():
        models = [r for r in rec.roots if next(r.parameters(), None) is not None]
        if len(models) != 1:
            return {"skipped": "several models" if models else "no model call seen"}
        if rec.last_call is None:
            return {"skipped": "no model call seen"}
        return post.train_eval(*rec.last_call)

    try:
        for key, fn in (("tail", tail), ("inputs", inputs), ("leak", leak), ("train_eval", train_eval)):
            guarded(key, fn)  # train_eval last: it changes BatchNorm statistics
    except BaseException:  # noqa: BLE001  SIGTERM during the post checks: keep what was measured
        pass
    return out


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
    probe = spec["probe"]
    loader = LoaderTap()
    clamps = ClampWatch(roots)
    nan = None
    anomaly_traces: list[str] = []
    if probe == "nan_origin":
        rec = Recorder(spec["steps"], loader, None, (), watch_compiled=True)
        nan = NanWatch(roots, lambda: len(rec.steps))
        rec.watch, rec.watch_steps = nan, set(range(spec["steps"]))
        torch_anomaly(anomaly_traces)
    else:
        rec = Recorder(spec["steps"], loader, clamps, T.CLAMP_SAMPLE_STEPS, watch_compiled=probe == "eager")
    driver = None
    from_ckpt = {"loaded": [], "error": None}
    if probe == "lr_margin":
        mults = spec["mults"]
        if len(mults) > 1:
            driver = SnapshotDriver(mults, spec.get("peak"), T.LR_NORMAL_STEPS, T.LR_RAMP_STEPS, T.LR_HOLD_STEPS)
            driver.objects = lambda: ([r for r in rec.roots if next(r.parameters(), None) is not None],
                                      scheds.schedulers, rec.scalers)
        else:
            driver = MarginDriver(mults[0], spec.get("peak"), T.LR_NORMAL_STEPS, T.LR_RAMP_STEPS, T.LR_HOLD_STEPS)
        rec.max_steps = T.LR_NORMAL_STEPS + len(mults) * (T.LR_RAMP_STEPS + T.LR_HOLD_STEPS)
        rec.stall_limit = T.SCALER_STALL_UPDATES
        if spec.get("from_checkpoint"):
            held: list = []

            def on_root(module):
                if next(module.parameters(), None) is None or from_ckpt["error"]:
                    return
                try:
                    if not held:
                        held.append(ckpt.read(spec["from_checkpoint"]))
                    label = ckpt.load_into(held[0], module)
                except Exception as e:  # noqa: BLE001  reported as goodnight's error, with the reason
                    from_ckpt["error"] = f"{type(e).__name__}: {e}"
                    return
                if label is not None:
                    from_ckpt["loaded"].append(label)

            rec.on_root = on_root
    epoch_stop = {"hit": False}
    if probe == "overfit":
        loader.mode = "repeat"
    if probe == "short_epoch":
        loader.mode, loader.cut_batches = "cut", T.SHORT_EPOCH_BATCHES

        def new_epoch(n):
            if n > T.SHORT_EPOCH_EPOCHS:  # two epochs, with their epoch-end code, are behind us
                epoch_stop["hit"] = True
                raise StopProbe()

        loader.on_new_epoch = new_epoch
    losses = LossTap(lambda: len(rec.steps))
    api.HOOKS = ProbeHooks(probe == "overfit", lambda: len(rec.steps), losses.targets)
    scheds = SchedulerTap()
    lines = LineCounter(roots)
    log.step_of = lambda: len(rec.steps)
    if probe != "eager":
        rec.on_compile = lines.stop  # the eager probe, which runs it uncompiled, counts the compiled code
    result: dict = {"probe": spec["probe"], "status": "crashed", "startup_s": None, "wall_s": 0.0,
                    "steps": [], "error": None, "side_effects": None, "measures": {}}
    stopping = {"timeout": False}

    def on_term(signum, frame):
        stopping["timeout"] = True
        raise StopProbe()

    signal.signal(signal.SIGTERM, on_term)
    sys.dont_write_bytecode = True
    try:
        install(Policy(Path(spec["tmpdir"]), spec["session_start_ns"], default_exempt()), log)
        loader.install()
        losses.install()
        scheds.install()
        lines.start()
        if driver is not None:
            driver.install()  # before the recorder's hooks: the step record shows the LR actually used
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
        lines.stop()
        result["steps"] = rec.steps
        result["wall_s"] = time.perf_counter() - t_start
        if rec.steps:
            result["startup_s"] = (rec.t0 - t_start) + rec.steps[0]["t"]
        for s in log.saves:  # rotated away by the script since? (disk forecast)
            s["exists"] = os.path.exists(s["target"])
            if "size" not in s and s["exists"]:  # written through open(): its size is known only now
                s["size"] = os.path.getsize(s["target"])
        result["side_effects"] = log.to_dict()
        result["measures"] = _measures(rec, loader, losses)
        result["measures"]["compiled"] = rec.compiled
        result["measures"]["scaler"] = rec.scaler
        result["measures"]["coverage"] = lines.counts
        result["measures"]["coverage_unavailable"] = lines.unavailable
        result["measures"]["api_batch"] = api.HOOKS.used
        result["measures"]["coverage_stopped"] = rec.compiled and probe != "eager"
        if probe == "baseline":
            series = [[s["i"], s["mem"]] for s in rec.steps if s["mem"] is not None]
            kind = memory_now()[0]
            result["measures"]["train_len"] = loader.lengths.get(loader.train_loader_id)
            result["measures"]["memory"] = ({"kind": kind, "series": series,
                                             "limit": memory_limit(kind, series[0][1])} if series else None)
        if probe == "baseline":
            try:
                lrs = [s["lr"] for s in rec.steps if s["lr"] is not None]
                result["measures"]["schedule"] = describe(scheds, len(rec.steps),
                                                          loader.lengths.get(loader.train_loader_id),
                                                          spec.get("total_steps"),
                                                          lr_changed=any(lr != lrs[0] for lr in lrs[1:]),
                                                          external=rec.external)
            except Exception as e:  # noqa: BLE001  goodnight's own failure is never a finding
                result["measures"]["schedule"] = {"skipped": f"goodnight error: {e}"}
        if probe == "overfit":
            lrs = [s["lr"] for s in rec.steps if s["lr"] is not None]
            result["measures"]["lr_rising"] = any(lr > lrs[0] * (1 + 1e-9) for lr in lrs[1:])
            losses = [s["loss"] for s in rec.steps if s["loss"] is not None]
            if len(losses) >= 8:
                result["measures"]["overfit"] = {"start": sum(losses[:3]) / 3, "end": sum(losses[-5:]) / 5,
                                                 "steps": len(losses)}
        if probe == "short_epoch":
            result["measures"]["epochs"] = loader.epochs - 1 if epoch_stop["hit"] else loader.epochs
            result["measures"]["cut_ends"] = loader.cut_ends
            result["measures"]["ended_by"] = ("epoch" if epoch_stop["hit"] else
                                              "steps" if len(rec.steps) >= spec["steps"] else result["status"])
            result["measures"]["roundtrip"] = _roundtrips(log.saves, rec.roots, log.main) if rec.steps else []
        if driver is not None:
            result["measures"]["branches"] = _branches(spec["mults"], rec.steps, result, spec.get("mode", "replay"),
                                                       rec.stalled)
            if spec.get("from_checkpoint"):
                result["measures"]["from_checkpoint"] = from_ckpt
        if nan is not None:
            result["measures"]["origin"] = nan.origin or _backward_origin(result.get("error"), anomaly_traces,
                                                                          roots, len(rec.steps))
            result["measures"]["first_inf"] = nan.first_inf
        result["measures"]["clamp_steps"] = rec.watched_steps
        result["measures"]["clamps"] = ({"skipped": "compiled"} if rec.compiled and probe != "eager" else
                                        [{"where": w, "op": s["op"], "bounds": s["bounds"], "elements": s["elements"],
                                          "sat": s["saturated"] / s["elements"]}
                                         for w, s in clamps.sites.items() if s["elements"]])
        if probe in ("baseline", "eager") and not (rec.compiled and probe != "eager"):
            result["measures"]["fp16_max"] = clamps.fp16_rows()
        if probe == "baseline" and result["status"] in ("done", "finished") and not stopping["timeout"]:
            result["measures"] |= _post(rec, loader, losses)
        with real_open(spec["result"], "w") as f:
            json.dump(result, f)
    return 0


if __name__ == "__main__":
    sys.exit(main())
