# goodnight plan 3: late failures

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Catch the failures that would show up hours into the run: divergence at the schedule's peak LR, memory and disk running out, a GradScaler scale that keeps falling, fp16 activations near the limit, step-gated code that never ran, and a run that dies with hours of work since its last checkpoint.

**Architecture:** Same split as plan 2: the runner measures into `result["measures"]`, `checks.py` judges against `thresholds.py`. Slopes are measured in the baseline. The schedule (total steps, peak LR) is found by wrapping `LRScheduler` and stepping a deep copy of it on a dummy optimizer. The LR margin is a new probe kind, `lr_margin`, run once per multiplier (replay: a fresh run of the script each time) or once for all multipliers (snapshot of torch state on CPU) when startup is too slow for replays. Line coverage of the user's files is collected in every probe and joined in the session. Forecasts (ETA, work at risk) are computed in the session from the baseline and the short epoch.

**Tech Stack:** Python >= 3.11, torch >= 2.1, pytest, uv.

**Spec:** `docs/superpowers/specs/2026-12-18-goodnight-design.md` (Approaches: how to catch failures that appear late; Hook points; Probes 5; Findings and their levels; Constraints). Plan 2: `docs/superpowers/plans/2026-12-18-goodnight-plan-2-checks.md`, its rulings: `docs/superpowers/rulings/2026-12-19-plan-2-checks.md`.

## Roadmap position

Plan 3 of 4. Plan 4 adds `goodnight.batch`/`goodnight.check`, HF Trainer and Lightning (and the total steps they know), probes with the user's interpreter, suppression, `goodnight demo`, the Claude Code skill, the README, the repository.

## Verified before writing (2026-12-19, torch 2.16, Python 3.13)

- `copy.deepcopy(scheduler, {id(scheduler.optimizer): dummy})`, with `dummy` an `SGD` over one zero tensor per param group carrying the groups' hyperparameters, steps independently: a LambdaLR warmup (100) + cosine (1000) over two groups gives peak `[1e-3, 1e-2]` at scheduler step 100, and the real optimizer and scheduler are untouched (`last_epoch` 0).
- `sys.monitoring` LINE events with `DISABLE` returned for other files run under `torch.compile(backend="eager")` without error; a loop's `if i > 100:` line counts 5 hits while its body counts 0.
- `torch.amp.GradScaler("cpu")` works (scale 65536.0) and `nn.Linear(...).half()` runs on CPU, so the AMP and fp16 tests run on CPU.
- `/proc/self/statm` second field is the resident set in pages (Linux).

## Global Constraints

- Only runtime dependency: `torch>=2.1`. No C extension. `requires-python = ">=3.11"`.
- No file that existed before goodnight started may be modified or deleted by a probe; the sandbox and backstop stay on in every new probe.
- FAIL only for facts. The one forecast that is a FAIL (spec): memory that runs out before the known end of the run, with a good linear fit. Everything else judged by a threshold is WARN with its numbers next to it; what was not checked is UNSEEN with the reason.
- Every numeric threshold lives in `src/goodnight/thresholds.py` with its calibration evidence (Task 7).
- In-process snapshots go to CPU RAM, never a second GPU copy.
- Coverage: `sys.monitoring` on 3.12+, `sys.settrace` limited to the user's files on 3.11.
- Healthy corpus (`tests/scripts/healthy_*`, `pytest -m slow`): zero FAIL and zero WARN, at the end of every task.

## Review Focus

1. A scheduler stepped once per epoch (`CosineAnnealingLR(T_max=epochs)`) with a training loader longer than the baseline: total steps and the peak's position are in optimizer steps, not scheduler steps. (Task 1)
2. Param groups with different LRs (backbone 1e-5, head 1e-3) and an LR stored as a tensor (`Adam(..., capturable=True)` style): each margin branch drives every group to its own peak times the multiplier, and the user's values are restored after every step, so a recursive scheduler (`CosineAnnealingLR` reads `group["lr"]`) is not corrupted. (Task 5)
3. A healthy script whose CPU resident memory grows in its first steps (DataLoader workers, allocator warm-up, lazy imports) and then stays flat: no memory finding. (Task 2)
4. Lines inside the model's forward and error branches inside the loop (`if not torch.isfinite(loss): raise ...`, `if step >= max_steps: break`): not listed as step-gated. (Task 3)
5. A GradScaler that halves its scale a few times in the first steps and then settles (normal AMP calibration): no scaler finding. (Task 2)

## File Structure

- `src/goodnight/schedule.py` (new): `SchedulerTap` (finds schedulers, counts their steps), `peak(...)`, `total_steps(...)`.
- `src/goodnight/trends.py` (new): `MemoryProbe` (CUDA allocated or CPU resident memory per step), `fit_line(...)`, scaler series.
- `src/goodnight/coverage.py` (new): `LineCounter` (monitoring or settrace backend), `step_gated(files_counts) -> list[dict]` (AST).
- `src/goodnight/margin.py` (new): `MarginDriver` (LR override per step, replay and snapshot modes), `diverged(...)`.
- `src/goodnight/forecast.py` (new): ETA, checkpoint cadence, work at risk, disk.
- `src/goodnight/watch.py`: `ClampWatch` also records the max |value| of float16 outputs per site.
- `src/goodnight/runner.py`, `session.py`, `checks.py`, `report.py`, `cli.py`, `sandbox.py`, `thresholds.py`: wiring.
- `tools/calibrate.py`: prints the new measures.

## Result format additions

| key | probe | shape | task |
| --- | --- | --- | --- |
| `schedule` | baseline | `{"kind": str|None, "sched_steps": int, "opt_per_sched": float|None, "per": "step"|"epoch"|None, "total": int|None, "total_from": str|None, "peak": [float]|None, "peak_at": int|None, "lr_now": [float]}` (LRs per param group, positions in optimizer steps) | 1 |
| `memory` | baseline | `{"kind": "cuda"|"rss", "series": [[step, bytes]], "limit": int|None}` or null | 2 |
| `scaler` | every probe | `[[step, scale_before, scale_after]]` from `GradScaler.update` | 2 |
| `fp16_max` | baseline, eager | `[{"where": str, "op": str, "max": float}]` | 2 |
| `coverage` | every probe | `{file: {line: count}}` for the user's files, counts capped at `COVERAGE_CAP` | 3 |
| side effect `saves[i]` | every probe | gains `"step": int` (optimizer steps so far) and `"size": int` | 4 |
| `branch` | lr_margin | `{"mult": float, "mode": "replay"|"snapshot"|"checkpoint", "pre_loss": float|None, "losses": [float|None], "diverged": bool, "reason": str|None}`; snapshot mode: `branches`, a list of those | 5, 6 |
| `Report.forecast` | session | `{"total": int|None, "total_from": str|None, "step_s": float, "eta_s": float|None, "ckpt_every_s": float|None}` | 4 |

---

### Task 1: The schedule: total steps and peak LR

**Files:**
- Create: `src/goodnight/schedule.py`
- Modify: `src/goodnight/runner.py`, `src/goodnight/cli.py` (`--steps N`), `src/goodnight/session.py` (`Target.steps`), `src/goodnight/thresholds.py`
- Test: `tests/test_schedule.py`, `tests/test_cli.py`

**Interfaces:**
- Produces:
  - `SchedulerTap.install()/remove()`: wraps `torch.optim.lr_scheduler.LRScheduler.__init__` (and `ReduceLROnPlateau.__init__`, recorded but never stepped as a copy) to keep `schedulers: list`, and `.step` to count `sched_steps`.
  - `peak(sched, horizon: int) -> tuple[list[float], int]`: per-group peak LRs and the scheduler step where group 0 peaks, by stepping `deepcopy(sched, {id(sched.optimizer): dummy})` `horizon` times with warnings silenced. A copy that raises: `([lr_now...], 0)`.
  - `total_steps(sched) -> tuple[int|None, str|None]` in scheduler steps: `OneCycleLR.total_steps` (`"OneCycleLR"`), `CosineAnnealingLR.T_max` (`"CosineAnnealingLR T_max"`), `SequentialLR` = last milestone + its last scheduler's total; else `(None, None)`.
  - `measures["schedule"]` as in the result format; `opt_per_sched` = optimizer steps / scheduler steps when the scheduler stepped at least twice in the baseline; when it stepped fewer than twice and a training loader exists, `per = "epoch"` and `opt_per_sched = len(train loader)` (real length); `total` in optimizer steps = `--steps` if given (`total_from = "--steps"`), else scheduler total x `opt_per_sched`.
  - `Target.steps: int | None`, passed in the probe spec as `total_steps`.
  - Thresholds: `SCHED_HORIZON = 200_000` (scheduler steps stepped at most when the total is unknown).
- [ ] **Step 1: Failing tests**
  - `test_peak_warmup_cosine`: the LambdaLR of "Verified" gives `([1e-3, 1e-2], 100)` and leaves the real scheduler's `last_epoch` and the optimizer's LRs unchanged.
  - `test_total_steps_sources`: `OneCycleLR(total_steps=500)` gives `(500, "OneCycleLR")`; `CosineAnnealingLR(T_max=40)` gives `(40, "CosineAnnealingLR T_max")`; `SequentialLR([LinearLR(total_iters=10), CosineAnnealingLR(T_max=90)], milestones=[10])` gives `(100, ...)`; `LambdaLR` gives `(None, None)`.
  - `test_schedule_per_epoch` (Review Focus 1): a script-like loop with a 100-batch loader, `CosineAnnealingLR(T_max=30)` stepped per epoch and a 50-step baseline gives `per == "epoch"`, `opt_per_sched == 100`, `total == 3000`, `peak_at == 0`.
  - `test_cli_steps`: `--steps 20000` sets `Target.steps == 20000`; `--steps` without a value or not an integer exits 2 with `--steps needs a whole number, like 20000`.
- [ ] **Step 2: Run; expected: fail.**
- [ ] **Step 3: Implement** as in Interfaces. The tap is installed with the other taps in `runner.main` for every probe; `measures["schedule"]` is written for the baseline only, after the run (the copy is stepped after the user's script stopped, so it costs no budget inside the run). Peak position in optimizer steps = scheduler step x `opt_per_sched`.
- [ ] **Step 4: Run the full suite; expected: all pass.**
- [ ] **Step 5: Commit** `Schedule: total steps and peak LR from the user's scheduler`.

### Task 2: Slopes: memory, GradScaler scale, fp16 activations

**Files:**
- Create: `src/goodnight/trends.py`
- Modify: `src/goodnight/instruments.py`, `src/goodnight/watch.py`, `src/goodnight/runner.py`, `src/goodnight/checks.py`, `src/goodnight/thresholds.py`
- Test: `tests/test_trends.py`, `tests/test_watch.py`, `tests/test_checks.py`, `tests/test_e2e.py`
- Scripts: `tests/scripts/broken_memory_leak.py`, `tests/scripts/broken_scaler_falling.py`, `tests/scripts/broken_fp16_activation.py`, `tests/scripts/healthy_amp_settles.py`

**Interfaces:**
- Consumes: `measures["schedule"]["total"]` (Task 1), step times `steps[k]["t"]`.
- Produces:
  - Step records: `mem` stays CUDA `memory_allocated` when CUDA is initialized, else resident bytes from `/proc/self/statm` (`None` where that file does not exist); `measures["memory"]["kind"]` says which. `limit`: CUDA total device memory, or `MemAvailable` from `/proc/meminfo` at the first step plus the resident bytes then.
  - `fit_line(xs, ys) -> tuple[float, float, float]`: slope, intercept, R^2.
  - `GradScaler.update` wrapped to append `[step, scale_before, scale_after]` (`get_scale()` before and after) to `measures["scaler"]`.
  - `ClampWatch.fp16[where] = {"op", "max"}`: max |value| of every float16 tensor output, kept as a tensor until the probe ends (no sync per op), only on the sampled steps.
  - Findings: FAIL `memory_runs_out`, WARN `memory_grows`, WARN `scaler_falling`, WARN `fp16_near_limit`, UNSEEN `memory_unknown` (no `mem` series).
  - Thresholds (provisional until Task 7): `MEM_SKIP_STEPS = 10`, `MEM_FIT_R2 = 0.9`, `MEM_MIN_GROWTH = 32 * 2**20`, `MEM_WARN_HOURS = 12`, `SCALER_SKIP_STEPS = 10`, `SCALER_MIN_DROPS = 3`, `SCALER_MIN_SCALE = 1.0`, `FP16_LIMIT = 65504`, `FP16_NEAR = 0.25`.
- [ ] **Step 1: Failing tests**
  - `test_fit_line`: a straight series gives its slope and R^2 1.0; a flat noisy one gives slope near 0.
  - `test_memory_judgement`: a series growing 4 MB per step from step 10 with total 100000 steps and a 16 GB limit gives FAIL `memory_runs_out` titled `Memory runs out around step {n} of {total}` with evidence `grows {x} MB per optimizer step (R^2 = ...)`; the same with total unknown and 1.2 s per step gives WARN `memory_grows` (`at this rate memory runs out after {h}h{m}m`); growth that runs out after the total gives nothing; growth below `MEM_MIN_GROWTH` over the fit window gives nothing; a series that jumps in steps 0 to 9 and is flat after gives nothing (Review Focus 3).
  - `test_scaler_judgement`: halvings at steps 1, 2, 4 then flat gives nothing (Review Focus 5); halvings at steps 12, 15, 19, 24 gives WARN `scaler_falling` with evidence `GradScaler scale fell from 65536 to 4096 after step 10: fp16 values overflow more and more`; a final scale below 1 gives WARN.
  - `test_fp16_max`: a `ClampWatch` over a half-precision `Linear` fed values near 30000 records `max >= 16376` at the `Linear` call line.
  - e2e: `broken_memory_leak.py` (`losses.append(loss)` keeping the graph of a 512 x 2048 activation each step, `OneCycleLR(total_steps=100000)`) gives FAIL `memory_runs_out`; `broken_scaler_falling.py` (`GradScaler("cpu")` with a loss multiplied by a factor that grows 1.3x per step, standing in for fp16 overflow of a diverging model) gives WARN `scaler_falling`; `broken_fp16_activation.py` (a `.half()` model fed inputs scaled x1000) gives WARN `fp16_near_limit` with the line; `healthy_amp_settles.py` gives no FAIL/WARN.
- [ ] **Step 2: Run; expected: fail.**
- [ ] **Step 3: Implement.** Memory: fit steps from `MEM_SKIP_STEPS` on; act only when R^2 >= `MEM_FIT_R2` and growth over the window >= `MEM_MIN_GROWTH`; steps until `limit` from the fit. Scaler: drops are updates with `scale_after < scale_before` at steps >= `SCALER_SKIP_STEPS`. fp16: WARN when `max >= FP16_NEAR * FP16_LIMIT`, `where` = the site.
- [ ] **Step 4: Run the full suite; expected: all pass.**
- [ ] **Step 5: Commit** `Slopes: memory that runs out, a falling GradScaler scale, fp16 values near the limit`.

### Task 3: Step-gated code that never ran

**Files:**
- Create: `src/goodnight/coverage.py`
- Modify: `src/goodnight/runner.py`, `src/goodnight/session.py`, `src/goodnight/checks.py`, `src/goodnight/thresholds.py`, `tests/test_corpus.py` (an `# expect:` id may be UNSEEN)
- Test: `tests/test_coverage.py`, `tests/test_e2e.py`
- Scripts: `tests/scripts/broken_step_gated.py`

**Interfaces:**
- Produces:
  - `LineCounter(files: set[str], backend: "monitoring"|"settrace"|None = None)` with `start()`, `stop()`, `counts: dict[str, dict[int, int]]`; default backend: monitoring when `sys.monitoring` exists. Monitoring: tool id from `sys.monitoring` free ids, LINE events, `DISABLE` for code outside `files` and for a line once its count reaches `COVERAGE_CAP`. Settrace: a global trace that returns a local tracer only for frames in `files`, also installed with `threading.settrace`.
  - The user's files: every `.py` under the script's directory and the working directory that a code object ran from (decided lazily: `os.path.abspath(code.co_filename)` under a root and not under `site-packages` or a virtualenv).
  - The counter stops when `torch.compile` is first called (the compile wrapper of plan 2), and the eager probe covers those lines.
  - `step_gated(counts) -> list[dict]`: `{"file", "line", "test": str (the `if` line's source, stripped), "hits": int}` for every `ast.If` inside a `for`/`while` body (at any depth, same function) whose test line has `hits >= COVERAGE_MIN_HITS` and whose body never ran; bodies that are a single `raise`, `break`, `continue`, `return` or `pass` are skipped (Review Focus 4); an explicit `else` block (not `elif`) that never ran is listed the same way with `test` = `else of if ...`. Sorted by file and line.
  - Session: counts summed over all probes; UNSEEN `step_gated`: title `Code that never ran in {n} iterations: {file}:{line} {test}` for the first, evidence one line per item up to `COVERAGE_MAX_LISTED`, `where` the first.
  - Thresholds: `COVERAGE_MIN_HITS = 10`, `COVERAGE_CAP = 50`, `COVERAGE_MAX_LISTED = 10`.
- [ ] **Step 1: Failing tests**
  - `test_line_counter[monitoring|settrace]` (both backends, on any Python that has them): a function in a temp file with a loop of 20 and `if i > 1500:` counts the `if` line 20 (or the cap) and its body 0; lines in other files are absent.
  - `test_step_gated`: from counts and the source above, one item with `test == "if i > 1500:"`; an `if not math.isfinite(x): raise ValueError` inside the loop is not listed; an `if` whose test ran 3 times is not listed; an `if` inside a function called from the loop, whose own body is not a loop, is not listed.
  - e2e: `broken_step_gated.py` (`if it > 1500: pool aging` inside the training loop, as in NCAMGP) gives UNSEEN `step_gated` naming that line; `healthy_classifier.py` gives no `step_gated`.
- [ ] **Step 2: Run; expected: fail.**
- [ ] **Step 3: Implement** as in Interfaces; `measures["coverage"]` in every probe.
- [ ] **Step 4: Run the full suite and `pytest -m slow`; expected: all pass.**
- [ ] **Step 5: Commit** `Coverage: step-gated code that never ran is listed by line`.

### Task 4: ETA, checkpoint cadence, work at risk, disk

**Files:**
- Create: `src/goodnight/forecast.py`
- Modify: `src/goodnight/sandbox.py` (saves gain `step`, `size`), `src/goodnight/runner.py`, `src/goodnight/session.py`, `src/goodnight/report.py`, `src/goodnight/checks.py`, `src/goodnight/thresholds.py`
- Test: `tests/test_forecast.py`, `tests/test_report.py`, `tests/test_e2e.py`
- Scripts: `tests/scripts/broken_no_checkpoint_long.py`, `tests/scripts/healthy_onecycle_ckpt.py`

**Interfaces:**
- Consumes: `schedule.total` (Task 1); short epoch measures (plan 2); baseline step times.
- Produces:
  - `SideEffectLog.step_of: Callable[[], int] | None` set by the runner; each save row gains `step` and `size` (bytes, read after the write).
  - `forecast(base, short_epoch, total) -> dict` (the `Report.forecast` shape): `step_s` = median step interval after `MEM_SKIP_STEPS`; `eta_s = total * step_s`; `ckpt_every_s`: from saves in the baseline (median step gap between saves of any path x `step_s`), else from saves at every cut epoch end in the short epoch (one real epoch = `len(train loader) * step_s`), else None.
  - Disk: `disk(saves, free_bytes, total, steps_per_epoch) -> dict|None`: growth = bytes of new distinct paths per save interval (a path saved again adds nothing; a removed path subtracts); need = growth x remaining intervals.
  - Findings: WARN `work_at_risk` (`If the run dies, up to {h}h{m}m of work is lost` with `checkpoints every {..}` or `goodnight saw no checkpoint`) only when `eta_s >= RUN_RISK_MIN_S` and (no checkpoint seen or `ckpt_every_s > WORK_AT_RISK_MAX_S`); UNSEEN `run_length_unknown` (`The run's length is unknown: pass --steps N for an ETA and checkpoint risk`) when `total` is None; WARN `disk_runs_out` (`Checkpoints need about {x} GB by the end of the run; {y} GB are free`).
  - Report: before the verdict, `The full run: {total} steps ({total_from}), about {eta}.` when known.
  - Thresholds: `RUN_RISK_MIN_S = 1800`, `WORK_AT_RISK_MAX_S = 3600`.
- [ ] **Step 1: Failing tests**
  - `test_forecast_cadence`: saves at steps 10, 20, 30, 40 with 0.5 s steps give `ckpt_every_s == 5.0`; no saves in the baseline and two in a short epoch with a 400-batch loader at 0.5 s give `ckpt_every_s == 200.0`.
  - `test_work_at_risk`: ETA 5 h with saves every 3 h gives WARN; ETA 5 h with saves every 20 min gives nothing; ETA 20 min with no checkpoint gives nothing; unknown total gives UNSEEN `run_length_unknown`.
  - `test_disk`: `epoch_{n}.pt` of 2 GB per epoch for 40 epochs with 31 GB free gives WARN `disk_runs_out`; `last.pt` saved every epoch gives nothing.
  - `test_report_eta`: the text has `The full run: 20000 steps (OneCycleLR), about 6h40m.` before the verdict.
  - e2e: `broken_no_checkpoint_long.py` (`OneCycleLR(total_steps=2_000_000)`, never saves) gives WARN `work_at_risk`; `healthy_onecycle_ckpt.py` (known total, saves `last.pt` every epoch of a short loader) gives no FAIL/WARN.
- [ ] **Step 2: Run; expected: fail.**
- [ ] **Step 3: Implement** as in Interfaces; `free_bytes` from `shutil.disk_usage` of the real save directory (the nearest existing parent).
- [ ] **Step 4: Run the full suite and `pytest -m slow`; expected: all pass.**
- [ ] **Step 5: Commit** `Forecasts: ETA, checkpoint cadence, work at risk, disk`.

### Task 5: LR margin by replay

**Files:**
- Create: `src/goodnight/margin.py`
- Modify: `src/goodnight/runner.py`, `src/goodnight/session.py`, `src/goodnight/checks.py`, `src/goodnight/thresholds.py`
- Test: `tests/test_margin.py`, `tests/test_e2e.py`
- Scripts: `tests/scripts/broken_lr_peak.py`, `tests/scripts/healthy_param_groups.py`

**Interfaces:**
- Consumes: `schedule.peak`, `schedule.lr_now` (Task 1); the step hooks.
- Produces:
  - `MarginDriver(mult: float, peak: list[float])`: in the optimizer pre-step hook, for steps `[0, LR_NORMAL_STEPS)` nothing; for the next `LR_RAMP_STEPS` steps every group's LR goes linearly from its scheduled value to `mult * peak[g]`; for `LR_HOLD_STEPS` more steps it stays there. The user's value of every group is saved before the override and put back in the post-step hook (a tensor LR is `fill_`ed, never replaced). Ends the probe with `StopProbe` after the hold or at the first non-finite loss.
  - `diverged(pre_losses, losses) -> tuple[bool, str|None]`: a non-finite loss (`"loss became nan at ramp step 7"`), or the median of the last 10 hold losses > `LR_DIVERGE_RATIO` x the median of the last 5 normal losses (`"loss rose from 0.41 to 3.20"`).
  - Probe `lr_margin` with `spec["mult"]`; `measures["branch"]`.
  - Session: applies only with one optimizer and a schedule (UNSEEN `lr_margin_not_applicable`: `several optimizers` or `no learning rate seen`); runs 0.25 first, then 1, then 2; stops after the first divergence; skips what the budget cannot fit (the plan 2 budget rule).
  - Findings: WARN `lr_margin` (`Training diverges at the schedule's peak learning rate` when 1x diverges; `Thin learning-rate margin: stable at the peak, diverges at 2x` when only 2x diverges), evidence the peak LR, where it is reached (`step {n}`), the reason; UNSEEN `lr_margin_inconclusive` when 0.25x diverges (`even a quarter of the peak learning rate diverged from fresh weights; try --from-checkpoint`).
  - Thresholds: `LR_MULTS = (0.25, 1.0, 2.0)`, `LR_NORMAL_STEPS = 10`, `LR_RAMP_STEPS = 20`, `LR_HOLD_STEPS = 30`, `LR_DIVERGE_RATIO = 3.0`.
- [ ] **Step 1: Failing tests**
  - `test_driver_ramps_and_restores` (Review Focus 2): an optimizer with groups at 1e-5 and 1e-3 (one as `torch.tensor(1e-3)`), a recursive `CosineAnnealingLR`, peak `[1e-5, 1e-3]`, mult 2: inside the step the LRs follow the ramp to `[2e-5, 2e-3]`; after each step they equal what the scheduler alone gives (run side by side with an untouched copy); the tensor LR is the same tensor object.
  - `test_diverged`: losses rising 3.5x give `(True, "loss rose from ...")`; a nan gives `(True, "loss became nan ...")`; noisy flat losses give `(False, None)`.
  - `test_margin_judgement`: branch results `{0.25: ok, 1: ok, 2: diverged}` give the thin-margin WARN; `{0.25: diverged}` gives UNSEEN `lr_margin_inconclusive`; all ok gives nothing.
  - e2e: `broken_lr_peak.py` (linear warmup over 2000 steps to an SGD LR that diverges on its regression) gives WARN `lr_margin` with `diverges at the schedule's peak`; `healthy_param_groups.py` (two groups, warmup + cosine, safe peak) and `healthy_warmup.py` give no FAIL/WARN.
- [ ] **Step 2: Run; expected: fail.**
- [ ] **Step 3: Implement** as in Interfaces.
- [ ] **Step 4: Run the full suite and `pytest -m slow`; expected: all pass.**
- [ ] **Step 5: Commit** `LR margin: branches at the schedule's peak, replayed from the start`.

### Task 6: Snapshot branches, `--from-checkpoint`, the budget scheduler

**Files:**
- Modify: `src/goodnight/margin.py`, `src/goodnight/runner.py`, `src/goodnight/session.py`, `src/goodnight/cli.py`, `src/goodnight/checks.py`
- Test: `tests/test_margin.py`, `tests/test_session.py`, `tests/test_cli.py`, `tests/test_e2e.py`
- Scripts: `tests/scripts/healthy_slow_startup.py` (sleeps 25 s before training)

**Interfaces:**
- Produces:
  - Snapshot mode (`spec["mults"]`, a list): after `LR_NORMAL_STEPS` normal steps, copy to CPU every root's `state_dict`, the optimizer's, every scheduler's, every GradScaler's, and the RNG states (torch CPU and CUDA, `random`, `numpy` if imported); run each multiplier's ramp and hold; after each, restore everything (optimizer state moves back to its parameters' device through `load_state_dict`) and set every gradient to None. `measures["branches"]`. UNSEEN `lr_margin_snapshot`: `The LR margin used one run with snapshots: state outside torch objects (counters in your code, a pool in a plain list, the data loader position) was not restored between branches`.
  - Session mode choice: replay when `3 * (startup + (normal + ramp + hold) * step_s) * 1.2` fits the remaining budget, else snapshot when `startup + (normal + 3 * (ramp + hold)) * step_s` fits, else UNSEEN budget.
  - Per-probe timeout: `min(remaining, 2 * (startup + steps * step_s) + 30)` for every probe after the baseline.
  - `--from-checkpoint PATH`: `Target.from_checkpoint`; in `lr_margin` probes, when a root is first discovered (before its first forward), the checkpoint's matching dict (plan 2 `ckpt` matching, clean match required) is loaded into it; `mode = "checkpoint"`. No clean match: goodnight error (exit 2) `--from-checkpoint: {path} holds no state dict that matches the model`.
- [ ] **Step 1: Failing tests**
  - `test_snapshot_restores`: a loop with a model, AdamW, a scheduler and `torch.manual_seed`: after a snapshot branch the parameters, optimizer state, scheduler `last_epoch` and `torch.rand(1)` equal those of an untouched run at the same step.
  - `test_mode_choice`: startup 120 s, step 0.5 s, 300 s left gives snapshot; startup 2 s gives replay; startup 280 s gives budget UNSEEN.
  - `test_cli_from_checkpoint`: a missing file exits 2 with `--from-checkpoint: no such file`.
  - e2e: `healthy_slow_startup.py` with `--budget 3m` runs the margin in snapshot mode with UNSEEN `lr_margin_snapshot` and no FAIL/WARN; `broken_lr_peak.py --from-checkpoint` with a checkpoint written by a 2000-step run of it gives WARN `lr_margin` in `checkpoint` mode.
- [ ] **Step 2: Run; expected: fail.**
- [ ] **Step 3: Implement** as in Interfaces.
- [ ] **Step 4: Run the full suite and `pytest -m slow`; expected: all pass.**
- [ ] **Step 5: Commit** `LR margin with snapshots when startup is slow, from a checkpoint on request; per-probe time shares`.

### Task 7: Calibration and real runs

**Files:**
- Modify: `src/goodnight/thresholds.py`, `tools/calibrate.py`, `tests/test_corpus.py` (also runs `tools/calibration_extra/*`, plan 2 minor M6)
- Scripts: `tools/calibration_extra/` additions near each new threshold: a CNN whose RSS grows in the first epoch then stays flat, an AMP run with early scale drops, a model at a safe but high LR, a loop with `if step % 500 == 0: evaluate()`.

- [ ] **Step 1:** `tools/calibrate.py` prints, per script, memory slope and R^2, scaler drops after the skip, fp16 max, branch outcomes and the loss ratio of each multiplier, step-gated items, ETA.
- [ ] **Step 2:** Run it; set every provisional threshold of Tasks 2 to 5 with an evidence comment (healthy maximum, broken minimum, date). A threshold that cannot separate the corpus becomes a narrower rule, recorded as a ruling, as in plan 2.
- [ ] **Step 3:** `pytest -q` and `pytest -m slow`; expected: all pass; healthy corpus zero FAIL/WARN.
- [ ] **Step 4:** Manual run on `~/NCAMGP/src/train.py` with its own interpreter and `--budget 10m`: report read in full; every finding checked against the code by hand (NCAMGP's known losses 2 and 4 are the reference); `git status` clean and no file newer than the run.
- [ ] **Step 5: Commit** `Calibrate the late-failure thresholds`.
