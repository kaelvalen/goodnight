"""The full run, from the probes: how long it takes, how often it saves, what is lost if it dies, disk."""

from . import thresholds as T
from .checks import step_seconds
from .findings import Finding, duration


def forecast(steps: list[dict], saves: list[dict], short: dict | None, schedule: dict, train_len: int | None) -> dict:
    """saves: the baseline's (each with "step"); short: {"saves", "epochs"} of the short epoch probe."""
    step_s = step_seconds(steps)
    total = (schedule or {}).get("total")
    every = None
    save_steps = sorted({s["step"] for s in saves if s.get("step") is not None})
    if len(save_steps) >= 2 and step_s:
        gaps = sorted(b - a for a, b in zip(save_steps, save_steps[1:]))
        every = gaps[len(gaps) // 2] * step_s
    elif short and short.get("epochs") and len(short.get("saves") or []) >= short["epochs"] and train_len and step_s:
        every = train_len * step_s  # a save at every cut epoch end: one real epoch apart
    return {"total": total, "total_from": (schedule or {}).get("total_from"), "step_s": step_s,
            "eta_s": total * step_s if total and step_s else None, "ckpt_every_s": every}


def disk(saves: list[dict], epochs: int, total_epochs: float | None, free: int | None) -> dict | None:
    """Growth from a new file kept every epoch (epoch_{n}.pt); a path saved again, or rotated away, adds nothing."""
    if not epochs or not total_epochs or free is None:
        return None
    times: dict[str, int] = {}
    for s in saves:
        times[s["real"]] = times.get(s["real"], 0) + 1
    kept = {s["real"]: s for s in saves if times[s["real"]] == 1 and s.get("exists")}
    if len(kept) < epochs:  # not one new file per epoch
        return None
    per_epoch = sum(s["size"] for s in kept.values()) // epochs
    need = round(per_epoch * max(0.0, total_epochs - epochs))
    return {"per_epoch": per_epoch, "need": need, "free": free}


def judge(fc: dict, dsk: dict | None) -> list[Finding]:
    out = []
    if fc["total"] is None:
        out.append(Finding("UNSEEN", "run_length_unknown",
                           "The run's length is unknown: pass --steps N for an ETA and the checkpoint risk"))
    elif fc["eta_s"] and fc["eta_s"] >= T.RUN_RISK_MIN_S:
        every = fc["ckpt_every_s"]
        if every is None:
            out.append(Finding("WARN", "work_at_risk", f"If the run dies, up to {duration(fc['eta_s'])} of work is lost",
                               (f"goodnight saw no checkpoint in its probes, and the run takes about {duration(fc['eta_s'])}",
                                "a script that saves rarely (every N steps) is not seen; save at least every hour")))
        elif every > T.WORK_AT_RISK_MAX_S:
            out.append(Finding("WARN", "work_at_risk", f"If the run dies, up to {duration(every)} of work is lost",
                               (f"checkpoints every {duration(every)} of a {duration(fc['eta_s'])} run",)))
    if dsk and dsk["need"] > dsk["free"]:
        out.append(Finding("WARN", "disk_runs_out",
                           f"Checkpoints need about {dsk['need'] / 2**30:.0f} GB more by the end of the run; "
                           f"{dsk['free'] / 2**30:.0f} GB are free",
                           (f"each epoch keeps a new {dsk['per_epoch'] / 2**30:.1f} GB checkpoint",)))
    return out
