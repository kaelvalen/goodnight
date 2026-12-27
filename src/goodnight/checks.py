"""Turn a baseline probe result into findings. Only facts here: every FAIL is something that happened."""

import math
import os
from collections import defaultdict

from . import thresholds as T
from .findings import Finding, duration
from .trends import fit_line

MIN_RECORDS_FOR_DEAD = 3
PROBE_NAMES = {"baseline": "baseline", "short_epoch": "short epoch", "overfit": "overfit one batch",
               "nan_origin": "NaN origin", "eager": "clamp check without torch.compile", "lr_margin": "LR margin"}


def _shown(path: str) -> str:
    """A path as the user would type it: relative to the folder goodnight runs in, when it is inside it."""
    rel = os.path.relpath(path)
    return path if rel.startswith("..") else rel


def _finite(x) -> bool:
    return x is None or math.isfinite(x)


def _crash(result: dict) -> list[Finding]:
    status, error = result["status"], result.get("error")
    if status == "timeout":
        name = PROBE_NAMES.get(result.get("probe", "baseline"), result.get("probe"))
        return [Finding("UNSEEN", "probe_timeout",
                        f"The {name} probe ran out of time after {len(result['steps'])} steps; later steps were not checked")]
    if error and error.get("during_stop"):
        return [Finding("UNSEEN", "cleanup_raised",
                        f"The script's cleanup code raised after goodnight stopped it: {error['type']}: {error['message']}",
                        (), error.get("where"))]
    if status != "crashed" or not error:
        return []
    if error["type"] == "Blocked":
        return [Finding("UNSEEN", "upload_blocked",
                        "The script writes to the Hugging Face Hub; goodnight blocked it, so the code after that call was not tested",
                        (error["message"],), error.get("where"))]
    tail = tuple(line for line in (error.get("tail") or "").splitlines() if line.strip())[-6:]
    return [Finding("FAIL", "crash", f"The script crashed: {error['type']}: {error['message']}", tail, error.get("where"))]


def _nonfinite(steps: list[dict]) -> list[Finding]:
    for s in steps:
        if not _finite(s["loss"]):
            return [Finding("FAIL", "nonfinite", f"The loss became {s['loss']} at step {s['i']}",
                            (f"last finite loss: {_last_finite_loss(steps, s['i'])}",))]
        if s["nonfinite"]:
            names = ", ".join(s["nonfinite"][:5]) + (" ..." if len(s["nonfinite"]) > 5 else "")
            return [Finding("FAIL", "nonfinite", f"Non-finite gradient at step {s['i']} in {names}",
                            (f"loss at that step: {s['loss']}",))]
    return []


def _last_finite_loss(steps: list[dict], before: int):
    finite = [s["loss"] for s in steps if s["i"] < before and s["loss"] is not None and math.isfinite(s["loss"])]
    return finite[-1] if finite else "none"


def _dead(steps: list[dict]) -> list[Finding]:
    by_opt: dict[int, list[dict]] = defaultdict(list)
    for s in steps:
        by_opt[s["opt"]].append(s)
    dead: list[str] = []
    unused: list[str] = []  # the layer ran every step and nothing used its output: a pooler the loss skips
    short: list[int] = []
    for records in by_opt.values():
        if len(records) < MIN_RECORDS_FOR_DEAD:
            short.append(len(records))
            continue
        names = {n for r in records for n in (*r["grads"], *r["none_grads"])}
        for n in sorted(names):
            if all(n in r["none_grads"] or (n in r["grads"] and r["grads"][n][1] == 1.0) for r in records):
                whys = {r["dead_why"][n] for r in records if n in r.get("dead_why", {})}
                (unused if whys == {"unused"} else dead).append(n)
    out = [Finding("UNSEEN", "dead_param_short",
                   f"The dead-parameter check needs {MIN_RECORDS_FOR_DEAD} steps per optimizer and saw {min(short)}")
           ] if short else []
    if unused:
        n = len(unused)
        out.append(Finding("UNSEEN", "dead_param_unused",
                           f"{n} trainable parameter{'s' if n > 1 else ''} never trained: the layer runs every step, "
                           "but training never uses its output",
                           _first(unused) + ("harmless unless serving uses that output (a pooler your own pooling "
                                             "skips, for example); goodnight cannot see how the model is served",)))
    if not dead:
        return out
    n = len(dead)
    return out + [Finding("FAIL", "dead_param",
                    f"{n} trainable parameter{'s' if n > 1 else ''} never got a gradient in {len(steps)} steps",
                    _first(dead))]


def _first(names: list[str]) -> tuple[str, ...]:
    n = len(names)
    return tuple(names[:20]) + ((f"... and {n - 20} more",) if n > 20 else ())


def _initial_loss(m: dict) -> list[Finding]:
    lf = m.get("loss_fn")
    if not lf or lf["fn"] != "cross_entropy" or lf["smoothing"] or not lf["classes"] or lf["classes"] < 2 \
            or lf["first"] is None:
        return []
    c, first = lf["classes"], lf["first"]
    expected = math.log(c)
    if first > T.INITIAL_LOSS_RATIO * expected and first - expected > T.INITIAL_LOSS_MIN_EXCESS:
        return [Finding("WARN", "initial_loss", "The first loss is far above what an untrained classifier gives",
                        (f"expected about ln {c} = {expected:.2f} at initialization, got {first:.2f}",
                         "logits that start this large usually mean a scaling bug or a bad initialization"))]
    return []


def _loader(m: dict) -> list[Finding]:
    ld = m.get("loader")
    if not ld:
        return []
    wait, step = ld["wait_s"][T.LOADER_SKIP_FIRST:], ld["step_s"][T.LOADER_SKIP_FIRST:]
    if len(step) < 5 or sum(step) <= 0:
        return []
    share, mean_wait, mean_step = sum(wait) / sum(step), sum(wait) / len(wait), sum(step) / len(step)
    if share >= T.LOADER_SHARE and mean_wait >= T.LOADER_MIN_WAIT_S:
        return [Finding("WARN", "loader_bottleneck", "The data loader is the bottleneck",
                        (f"the training loop waited for data {share:.0%} of the time "
                         f"({mean_wait:.3f} s of {mean_step:.3f} s per step)",
                         "more DataLoader workers, pin_memory, or preprocessing ahead of time would speed up the run"))]
    return []


def _skipped(v) -> str | None:
    return v.get("skipped") if isinstance(v, dict) else None


def _tail(m: dict) -> list[Finding]:
    t = m.get("tail")
    if not t or _skipped(t):
        return []
    out = []
    if t["errors"]:
        e = t["errors"][0]
        more = tuple(f"also fails: sample {x['index']} ({x['type']})" for x in t["errors"][1:6])
        out.append(Finding("FAIL", "tail_error",
                           f"Sample {e['index']} of the training dataset fails to load: {e['type']}: {e['message']}",
                           more + (f"goodnight read {t['checked']} samples, the last ones included; "
                                   "the run would crash when it reaches this one",)))
    if t["nonfinite"]:
        idx = ", ".join(map(str, sorted(t["nonfinite"])[:10]))
        out.append(Finding("WARN", "tail_nonfinite", "Samples of the training dataset hold NaN or inf",
                           (f"sample indices: {idx}",
                            "unless NaN marks missing values on purpose, the loss turns NaN when training reaches them")))
    return out


def _inputs(m: dict) -> list[Finding]:
    inp = m.get("inputs")
    if not inp:
        return []
    by_arg: dict[str, list] = {}
    for row in inp["constant"]:
        n = row.get("samples", inp["samples"])
        # constant non-zero channels are often deliberate (an alpha channel, a bias column); a channel that
        # is always 0 was never filled in
        if n >= T.CONSTANT_MIN_SAMPLES and row["value"] == 0.0:
            by_arg.setdefault(row["arg"], []).append((row["channel"], n))
    out = []
    for arg, rows in by_arg.items():
        n = min(r[1] for r in rows)
        if len(rows) == 1:
            title = f"Input {arg} channel {rows[0][0]} never varied in {n} samples (always 0)"
        else:
            chans = ", ".join(str(r[0]) for r in rows[:8]) + (", ..." if len(rows) > 8 else "")
            title = f"Input {arg}: {len(rows)} channels never varied in {n} samples (always 0): {chans}"
        out.append(Finding("WARN", "constant_input", title, ("if they vary at deploy time the model has never seen them",)))
    return out


def _leak(m: dict) -> list[Finding]:
    rows = m.get("leak")
    if not isinstance(rows, list):
        return []
    by_arg: dict[str, list] = {}
    for r in rows:
        if r["r2"] >= T.LEAK_R2:
            by_arg.setdefault(r["arg"], []).append(r)
    out = []
    for arg, rs in by_arg.items():
        chans = ", ".join(str(r["channel"]) for r in rs[:8]) + (", ..." if len(rs) > 8 else "")
        name = "Input" if arg == "input" else f"Input {arg}"
        title = (f"{name} channel {chans} copies the target" if len(rs) == 1
                 else f"{name} channels {chans} copy the target")
        out.append(Finding("WARN", "leak", title,
                           tuple(f"a linear map from channel {r['channel']} alone fits the target (R^2 = {r['r2']:.6f})"
                                 for r in rs[:3])
                           + ("if the target leaked into the input, the model learns to copy it",)))
    return out


def _train_eval(m: dict) -> list[Finding]:
    te = m.get("train_eval")
    if not te or _skipped(te) or te["rel_diff"] < T.TRAIN_EVAL_REL_DIFF:
        return []
    # early in training BatchNorm statistics lag fast-moving weights in healthy models too; the failure
    # this check is for is BatchNorm fed tiny batches
    if not te.get("batchnorm") or te.get("batch") is None or te["batch"] > T.TRAIN_EVAL_MAX_BATCH:
        return []
    return [Finding("WARN", "train_eval", "The model gives very different outputs in train() and eval() mode",
                    (f"outputs differ by {te['rel_diff']:.0%} between train() and eval() on the same batch (dropout off)",
                     "usually BatchNorm with tiny batches, or running statistics that do not match the data"))]


def _clamps(m: dict) -> list[Finding]:
    rows = m.get("clamps")
    if not isinstance(rows, list):
        return []
    return [Finding("WARN", "clamp_saturates", "A clamp blocks the gradient of most of its input",
                    (f"{r['sat']:.0%} of elements fall outside {r['bounds']}, so their gradient is zero",
                     f"measured on {r['elements']} elements over sampled steps; a clamp meant as a safety net "
                     "should rarely be active during training"), r["where"])
            for r in rows if r["sat"] >= T.CLAMP_SATURATION]


SKIP_LABELS = {"tail": "data tail", "leak": "leak", "train_eval": "train vs eval"}


def _not_checked(m: dict) -> list[Finding]:
    parts = [f"{label} ({_skipped(m[k])})" for k, label in SKIP_LABELS.items() if _skipped(m.get(k))]
    return [Finding("UNSEEN", "not_checked", "Not checked: " + ", ".join(parts))] if parts else []


def step_seconds(steps: list[dict]) -> float | None:
    """Median optimizer-step interval after the warm-up steps."""
    ts = [s["t"] for s in steps[T.MEM_SKIP_STEPS:]]
    gaps = sorted(b - a for a, b in zip(ts, ts[1:]))
    return gaps[len(gaps) // 2] if gaps else None


def _memory(steps: list[dict], m: dict) -> list[Finding]:
    if "memory" in m and not m["memory"]:
        return [Finding("UNSEEN", "memory_unknown", "Memory growth was not measured on this platform")]
    mem = m.get("memory")
    pts = [p for p in (mem or {}).get("series", []) if p[0] >= T.MEM_SKIP_STEPS]
    if len(pts) < 10 or not mem.get("limit"):
        return []
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    slope, icept, r2 = fit_line(xs, ys)
    if r2 < T.MEM_FIT_R2 or slope * (xs[-1] - xs[0]) < T.MEM_MIN_GROWTH:
        return []
    out_at = math.ceil((mem["limit"] - icept) / slope)
    what = "GPU memory" if mem["kind"] == "cuda" else "memory"
    evidence = (f"grows {slope / 2**20:.1f} MB per optimizer step (R^2 = {r2:.3f})",
                f"{what} in use {ys[-1] / 2**30:.2f} GB at step {xs[-1]}, about {mem['limit'] / 2**30:.1f} GB available")
    # growth inside one epoch may be freed at its end (outputs kept for an epoch metric): a fact only
    # when it runs out inside the first epoch, or when the baseline already crossed an epoch end
    epoch = m.get("train_len")
    maybe_freed = not epoch or xs[-1] < epoch < out_at  # no epoch length: a per-epoch list cannot be ruled out
    caveat = (f", unless it is freed at the end of each epoch{f' ({epoch} steps)' if epoch else ''}"
              if maybe_freed else "")
    keep = ("something keeps every step alive, like a list of outputs or losses that are not .item()",)
    total = (m.get("schedule") or {}).get("total")
    if total:
        if out_at >= total:
            return []
        if maybe_freed:
            return [Finding("WARN", "memory_grows", f"Memory runs out around step {out_at} of {total}{caveat}",
                            evidence + keep)]
        return [Finding("FAIL", "memory_runs_out", f"Memory runs out around step {out_at} of {total}", evidence + keep)]
    step_s = step_seconds(steps)
    if step_s is None:
        return []
    left = (out_at - xs[-1]) * step_s
    if left > T.MEM_WARN_HOURS * 3600:
        return []
    return [Finding("WARN", "memory_grows",
                    f"Memory keeps growing: at this rate memory runs out after {duration(left)}{caveat}",
                    evidence + keep + ("pass --steps N to know whether the run ends first",))]


def _scaler(m: dict) -> list[Finding]:
    rows = m.get("scaler") or []
    late = [r for r in rows if r[0] >= T.SCALER_SKIP_STEPS]
    if not late:
        return []
    drops = sum(1 for r in late if r[2] < r[1])
    final = late[-1][2]
    # few drops, or a scale that grows back as often as it halves (short growth interval): it ends within one
    # halving of where it started
    if final >= T.SCALER_MIN_SCALE and (drops < T.SCALER_MIN_DROPS or 2 * final >= late[0][1]):
        return []
    return [Finding("WARN", "scaler_falling", "The GradScaler scale keeps falling",
                    (f"GradScaler scale fell from {late[0][1]:g} to {final:g} after step {T.SCALER_SKIP_STEPS}: "
                     "fp16 values overflow more and more", f"{drops} drops in {len(late)} updates"))]


def _fp16(m: dict) -> list[Finding]:
    rows = [r for r in m.get("fp16_max") or [] if r["max"] >= T.FP16_NEAR * T.FP16_LIMIT]
    if not rows:
        return []
    top = max(rows, key=lambda r: r["max"])
    return [Finding("WARN", "fp16_near_limit", "float16 values come close to the largest float16",
                    tuple(f"float16 values reach {r['max']:g} at {r['where']} ({r['op']}); float16 overflows at 65504"
                          for r in sorted(rows, key=lambda r: -r["max"])[:3]), top["where"])]


def analyze_baseline(result: dict) -> list[Finding]:
    steps = result.get("steps") or []
    m = result.get("measures") or {}
    findings = (_crash(result) + _nonfinite(steps) + _dead(steps) + _tail(m) + _initial_loss(m) + _loader(m)
                + _clamps(m) + _inputs(m) + _leak(m) + _train_eval(m) + _memory(steps, m) + _scaler(m)
                + _fp16(m) + _not_checked(m))
    findings.sort(key=lambda f: ("FAIL", "WARN", "UNSEEN").index(f.level))
    if not steps and result["status"] in ("done", "finished"):
        findings.append(Finding("UNSEEN", "no_steps", "goodnight saw no optimizer step; nothing was checked"))
    return findings


def analyze(result: dict) -> list[Finding]:
    """Findings of one probe; the session merges them."""
    probe = result.get("probe", "baseline")
    if probe == "baseline":
        return analyze_baseline(result)
    m = result.get("measures") or {}
    if probe == "short_epoch":
        return _short_epoch(result, m)
    if probe == "overfit":
        return _overfit(result, m)
    if probe == "eager":
        if result["status"] == "crashed" and result.get("error"):
            e = result["error"]
            return [Finding("UNSEEN", "eager_failed",
                            f"The clamp check without torch.compile could not run: {e['type']}: {e['message']}",
                            (), e.get("where"))]
        return _clamps(m)
    return []


def _short_epoch(result: dict, m: dict) -> list[Finding]:
    out = []
    e = result.get("error") or {}
    for f in _crash(result):
        if f.id == "crash":
            # only a crash after a cut epoch really ended is epoch-end code failing; before that, or a
            # StopIteration from the cut iterator (one `iter()` drawn with next()), may be goodnight's doing
            if not m.get("cut_ends") or e.get("type") == "StopIteration":
                f = Finding("UNSEEN", "short_epoch_inconclusive",
                            f"The script crashed after goodnight shortened its epochs: {e['type']}: {e['message']}",
                            ("it may depend on the epoch length, so epoch-end code was not tested",), f.where)
                return [f]
            f = Finding("FAIL", "crash", "The script crashed at the end of an epoch: " + f.title.split(": ", 1)[1],
                        f.evidence + ("goodnight cut every epoch to a few batches so this code ran in the first minute",),
                        f.where)
        out.append(f)
    for r in m.get("roundtrip") or []:
        if r.get("skipped"):
            continue
        if not r["ok"]:
            out.append(Finding("FAIL", "ckpt_unreadable", f"Checkpoint {_shown(r['path'])} does not load back: {r['error']}"))
            continue
        if r["missing"] or r["mismatched"]:
            ev = tuple(f"missing: {k}" for k in r["missing"][:10]) + tuple(r["mismatched"][:10])
            out.append(Finding("FAIL", "ckpt_mismatch",
                               f"Checkpoint {_shown(r['path'])} does not match the model ({r['matched']})",
                               ev + ("loading it with load_state_dict would fail",)))
        if r["full_unpickle"]:
            out.append(Finding("UNSEEN", "ckpt_needs_unpickle",
                               f"Checkpoint {_shown(r['path'])} loads only with weights_only=False, so it was checked with full unpickling"))
    if result["status"] not in ("crashed", "timeout"):  # a probe cut short saw too little to say
        if not m.get("roundtrip"):
            out.append(Finding("UNSEEN", "no_checkpoint",
                               f"No checkpoint was saved in {m.get('epochs', 0)} short epochs, so saving and loading back were not tested"))
        if m.get("ended_by") == "steps" and m.get("epochs", 0) < T.SHORT_EPOCH_EPOCHS:
            out.append(Finding("UNSEEN", "no_epoch_boundary",
                               "No epoch boundary seen: the training loader was never iterated again, so epoch-end code was not tested"))
    return out


def _overfit(result: dict, m: dict) -> list[Finding]:
    if result["status"] == "crashed" and result.get("error"):
        e = result["error"]
        return [Finding("UNSEEN", "overfit_failed",
                        f"Overfit one batch could not run with a repeated batch: {e['type']}: {e['message']}", (), e.get("where"))]
    losses = [s["loss"] for s in result.get("steps") or [] if s["loss"] is not None]
    if any(not math.isfinite(x) or x < 0 for x in losses):
        return [Finding("UNSEEN", "overfit_not_applicable",
                        "Overfit one batch does not apply: the loss is negative or not finite")]
    if m.get("lr_rising"):
        return [Finding("UNSEEN", "overfit_warmup",
                        "Overfit one batch is inconclusive: the learning rate was still rising (warmup) during the probe")]
    if len(losses) < T.OVERFIT_MIN_STEPS:
        return [Finding("UNSEEN", "overfit_short", f"Overfit one batch ran only {len(losses)} steps, too few to judge")]
    start, end = sum(losses[:3]) / 3, sum(losses[-5:]) / 5
    if end > T.OVERFIT_FRACTION * start:
        return [Finding("WARN", "cannot_overfit", "The model cannot overfit a single batch",
                        (f"loss went from {start:.3f} to {end:.3f} in {len(losses)} steps on one repeated batch",
                         "a model that cannot memorize one batch usually has a bug: targets outside the output's range, "
                         "a detached output, or the wrong loss"))]
    return []


def _held(b: dict) -> tuple[float, float] | None:
    """(start, held): medians of the branch's last normal losses and of its last 10 held ones."""
    pre = [x for x in b.get("pre") or [] if x is not None and math.isfinite(x)]
    held = [x for x in (b.get("losses") or [])[T.LR_RAMP_STEPS:] if x is not None and math.isfinite(x)][-10:]
    if not pre or not held:
        return None
    return sorted(pre)[len(pre) // 2], sorted(held)[len(held) // 2]


def _stall(by: dict, mult: float, classes: int | None) -> tuple[str, ...] | None:
    """Evidence when the branch at `mult` made almost none of the progress the 0.25x branch made."""
    q, b = _held(by.get(0.25, {})), _held(by.get(mult, {}))
    if q is None or b is None or by[mult].get("diverged"):
        return None
    learned = q[0] - q[1]
    if learned < T.LR_STALL_LEARNED * abs(q[0]) or (b[0] - b[1]) >= T.LR_STALL_PROGRESS * learned:
        return None
    out = (f"at {mult:g}x: the loss stays at {b[1]:.3g} while at 0.25x it falls to {q[1]:.3g}",)
    if classes and classes > 1 and b[1] >= 0.95 * math.log(classes):
        out += (f"{b[1]:.3g} is chance level for {classes} classes (ln {classes} = {math.log(classes):.3g})",)
    return out


def margin_findings(branches: list[dict], schedule: dict, from_checkpoint: bool = False,
                    classes: int | None = None) -> list[Finding]:
    """branches: lr_margin results in the order they ran (0.25x, 1x, 2x; it stops after a divergence)."""
    by = {b["mult"]: b for b in branches}
    if by.get(0.25, {}).get("diverged"):
        weights, hint = (("the checkpoint's weights", "try a checkpoint saved later, after warmup") if from_checkpoint
                         else ("fresh weights", "try goodnight --from-checkpoint with a later checkpoint"))
        return [Finding("UNSEEN", "lr_margin_inconclusive",
                        "The learning-rate margin is inconclusive: even a quarter of the peak learning rate diverged "
                        f"from {weights}",
                        (f"at 0.25x: {by[0.25]['reason']}", "warmup may be what makes the peak safe; " + hint))]
    scheduled = bool(schedule.get("kind")) and schedule.get("peak")
    if scheduled:
        where = (f"peak learning rate {schedule['peak'][0]:g}, reached at step {schedule['peak_at']}",)
        at = "the peak"
    else:
        where = ("no scheduler: the learning rate the script set",)
        at = "its learning rate"
    if by.get(1.0, {}).get("diverged"):
        title = ("Training diverges at the schedule's peak learning rate" if scheduled
                 else "Training diverges at its learning rate")
        return [Finding("WARN", "lr_margin", title, where + (f"at 1x: {by[1.0]['reason']}",))]
    stall = _stall(by, 1.0, classes)
    if stall:
        title = ("Training stalls at the schedule's peak learning rate" if scheduled
                 else "Training stalls at its learning rate")
        return [Finding("WARN", "lr_margin", title, where + stall)]
    if by.get(2.0, {}).get("diverged"):
        return [Finding("WARN", "lr_margin", f"Thin learning-rate margin: stable at {at}, diverges at 2x",
                        where + (f"at 2x: {by[2.0]['reason']}",))]
    stall = _stall(by, 2.0, classes)
    if stall:
        return [Finding("WARN", "lr_margin", f"Thin learning-rate margin: stable at {at}, stalls at 2x", where + stall)]
    return []
