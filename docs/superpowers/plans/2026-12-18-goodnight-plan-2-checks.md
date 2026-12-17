# goodnight plan 2: checks

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the plan 1 baseline into the checks that catch the owner's real losses: clamp and NaN lines, the end of the epoch with a checkpoint round trip, overfit one batch, data tail, constant and leaking inputs, train vs eval, initial loss, loader bottleneck, with every threshold calibrated in one file.

**Architecture:** The runner *measures* and writes raw numbers into the probe result under `measures`; `checks.py` *judges* them against `thresholds.py`. Measurements that need only the live model run inside the baseline process after its last step (no extra startup). Four new probe kinds (`eager`, `nan_origin`, `short_epoch`, `overfit`) are the same runner with a different `probe` field; the session runs them in order within the budget. Line pointing uses `torch.overrides.TorchFunctionMode` on a few sampled steps only.

**Tech Stack:** Python >= 3.11, torch >= 2.1, pytest, uv.

**Spec:** `docs/superpowers/specs/2026-12-18-goodnight-design.md` (Probes, Findings and their levels, Pointing at the line). Plan 1: `docs/superpowers/plans/2026-12-18-goodnight-plan-1-core.md`.

## Roadmap position

Plan 2 of 4. Plan 3 (late failures) adds LR margin branches, slopes and forecasts (memory, disk, GradScaler scale, fp16 activation max), coverage UNSEEN lines, the real budget scheduler, `--steps`, `--from-checkpoint`. Plan 4 adds `goodnight.batch`/`goodnight.check`, Trainer and Lightning, the corpora as release gate, suppression, demo, skill, README, repo.

## Verified before writing (2026-12-18, torch 2.16)

- Inside `TorchFunctionMode.__torch_function__` the mode is off: torch calls made there are not seen again (nesting depth stayed 1).
- `mode.__enter__()` in one optimizer post-step hook and `mode.__exit__(None, None, None)` in the next covers exactly one step, and the mode stack is empty afterwards.
- `nn.CrossEntropyLoss(label_smoothing=0.1)` calls `torch.nn.functional.cross_entropy` through the module attribute, so patching `F.cross_entropy` sees module losses too, with `label_smoothing` in kwargs.
- Anomaly mode in backward raises `RuntimeError("Function 'SqrtBackward0' returned nan values in its 0th output.")` and first emits one warning whose text starts `Error detected in SqrtBackward0. Traceback of forward call that caused the error:` followed by `File "...", line N` lines.

## Global Constraints

- Only runtime dependency: `torch>=2.1`. No C extension. `requires-python = ">=3.11"`.
- No file that existed before goodnight started may be modified or deleted by a probe; the plan 1 sandbox and backstop stay on in every new probe.
- FAIL only for facts (crash, non-finite value, dead parameter, checkpoint that does not load or match). Everything judged by a threshold is WARN with its numbers printed next to it. What was not checked is UNSEEN with the reason.
- Every numeric threshold lives in `src/goodnight/thresholds.py`, each with a comment giving its calibration evidence (Task 8).
- Verdict lines and exit codes unchanged from plan 1.
- Every test runs on CPU (`CUDA_VISIBLE_DEVICES=""`).
- Commit messages carry no AI attribution.
- Test scripts that the calibration reads are named `tests/scripts/healthy_*.py` (must give zero FAIL and zero WARN) and `tests/scripts/broken_*.py` (must give their intended finding).

## Review Focus

1. Batches that are dicts of tensors with integer token ids and an all-ones `attention_mask` (HF style): no constant-channel WARN from integer or bool tensors, no crash in the loader tap. (Task 2, Task 3)
2. A healthy transformer that fills attention scores with `-inf` via `masked_fill`: no clamp WARN, and if a NaN origin probe ever runs, the origin is not the `masked_fill` line. (Task 4, Task 5)
3. A loader wrapped as `itertools.cycle(loader)` or iterated by hand with `next(it)` across epochs: short epoch ends with UNSEEN "no epoch boundary", overfit still repeats the first batch. (Task 6, Task 7)
4. A script that saves a checkpoint only every 1000 steps: short epoch reports UNSEEN "no checkpoint was saved", not a FAIL. (Task 6)
5. A model on CUDA whose inputs are moved with `.to(device, non_blocking=True)`: leak and constant checks read the tensors the model actually received, on any device. (Task 3; on CPU in tests, by construction the same code path)

## File Structure

- `src/goodnight/thresholds.py` (new): every threshold and probe step count, with evidence comments.
- `src/goodnight/taps.py` (new): `LoaderTap` (DataLoader wrapping: wait timing, cut, repeat) and `LossTap` (loss function capture, GradScaler unscaling).
- `src/goodnight/watch.py` (new): `ClampWatch` and `NanWatch` (TorchFunctionMode subclasses), `user_frame()`.
- `src/goodnight/post.py` (new): in-process measurements after the baseline steps: input channels, leak, train vs eval, data tail.
- `src/goodnight/ckpt.py` (new): checkpoint round trip.
- `src/goodnight/instruments.py`: step record gains `lr`; root forward args kept; `torch.compile` detection.
- `src/goodnight/runner.py`: probe kinds, `measures` in the result.
- `src/goodnight/checks.py`: `analyze(result) -> list[Finding]` per probe kind.
- `src/goodnight/session.py`: probe sequence within the budget, per-probe temp dirs.
- `src/goodnight/report.py`: `probes` (raw measures per probe) in the JSON; checked line lists the probes.
- `src/goodnight/sandbox.py`, `src/goodnight/cli.py`: plan 1 leftovers (Task 1).
- `tools/calibrate.py` (new): runs every `healthy_*`/`broken_*` script and prints the raw measures.

## Result format (shared by every task)

The runner result keeps plan 1's keys and gains:

```
"measures": {...}          # raw numbers, keys below, absent key = not measured
steps[k]["lr"]             # optimizer.param_groups[0]["lr"] at that step (float)
```

Measures keys, each produced by the task named:

| key | probe | shape | task |
| --- | --- | --- | --- |
| `loss_fn` | baseline | `{"fn": str, "classes": int|None, "smoothing": float, "first": float}` or null | 2 |
| `loader` | baseline | `{"wait_s": [float], "step_s": [float]}` or null when no DataLoader fed the steps | 2 |
| `inputs` | baseline | `{"samples": int, "constant": [{"arg": str, "channel": int, "value": float}]}` | 3 |
| `leak` | baseline | `[{"arg": str, "channel": int, "r2": float}]`, or `{"skipped": reason}` | 3 |
| `train_eval` | baseline | `{"rel_diff": float}` or `{"skipped": reason}` | 3 |
| `tail` | baseline | `{"checked": int, "errors": [{"index", "type", "message"}], "nonfinite": [int]}` or `{"skipped": reason}` | 3 |
| `clamps` | baseline, eager | `[{"where": str, "op": str, "sat": float, "elements": int}]`, or `{"skipped": "compiled"}` | 4 |
| `compiled` | baseline | bool | 4 |
| `origin` | nan_origin | `{"kind": "nan"|"inf", "op": str, "where": str|None, "step": int, "phase": "forward"|"backward"}` or null | 5 |
| `first_inf` | nan_origin | same shape as `origin`, or null | 5 |
| `epochs` | short_epoch | int, epochs of the training loader completed | 6 |
| `roundtrip` | short_epoch | `[{"path": str, "ok": bool, "error": str|None, "full_unpickle": bool, "matched": str|None, "missing": [str], "unexpected": [str], "mismatched": [str]}]` | 6 |
| `lr_rising` | overfit | bool | 7 |

---

### Task 1: Plan 1 leftovers

The deferred items of plan 1's final review that plan 2's checks build on.

**Files:**
- Modify: `src/goodnight/sandbox.py`, `src/goodnight/instruments.py`, `src/goodnight/runner.py`, `src/goodnight/checks.py`, `src/goodnight/cli.py`, `tests/fakes/huggingface_hub/__init__.py`
- Test: `tests/test_checks.py`, `tests/test_runner.py`, `tests/test_sandbox_probe.py`, `tests/test_e2e.py`
- Scripts: `tests/scripts/hub_repository.py`, `tests/scripts/finally_raises.py`, `tests/scripts/healthy_amp_scaler.py`

**Interfaces:**
- Produces: `Finding("UNSEEN", "dead_param_short", ...)`; `Finding("UNSEEN", "cleanup_raised", ...)`; recorded loss under a `GradScaler` is the unscaled loss.

- [ ] **Step 1: Failing tests**
  - `test_repository_push_blocked`: the fake `huggingface_hub` gains a `Repository` class whose `push_to_hub` and `git_push` write an `UPLOADED` marker; `hub_repository.py` calls `Repository(".").push_to_hub()` at step 2. Probe result: `error["type"] == "Blocked"`, no marker.
  - `test_dead_check_needs_three_records`: `analyze_baseline` on two records per optimizer returns an UNSEEN with id `dead_param_short` whose title says the dead-parameter check needs 3 steps per optimizer and saw 2.
  - `test_exception_in_cleanup_after_stop`: `finally_raises.py` has `try: <loop> finally: raise OSError("flush")`. Probe status `done`, `error` set with `"during_stop": True`; `analyze_baseline` gives UNSEEN `cleanup_raised` and no FAIL.
  - `test_grad_scaler_loss_is_unscaled`: `healthy_amp_scaler.py` uses `torch.amp.GradScaler("cpu", init_scale=1024.0)` (enabled on CPU) with `scaler.scale(loss).backward()`; every recorded loss equals the unscaled loss the script prints (one `loss=<float>` line per step, read back from the probe log `gn/baseline.log`) within 1e-4 relative.
  - `test_budget_without_value`: `goodnight --budget` prints `--budget needs a value, like 8m` and exits 2.
- [ ] **Step 2: Run them; expected: 5 failed.**
- [ ] **Step 3: Implement.**
  - `sandbox._patch_hub`: also replace `Repository.push_to_hub`, `Repository.git_push`, `Repository.git_commit` with `blocked` when `huggingface_hub` has `Repository` (a module attribute that may be missing in new versions).
  - `checks._dead`: optimizers with fewer than `MIN_RECORDS_FOR_DEAD` records produce one `dead_param_short` UNSEEN.
  - `runner.main`: an exception whose `__context__` chain contains `StopProbe` sets `status` to `"done"` (or `"timeout"`) and `error = {..., "during_stop": True}`. `checks._crash` turns `during_stop` into UNSEEN `cleanup_raised`: `"The script's cleanup code raised after goodnight stopped it: {type}: {message}"`.
  - `Recorder`: wrap `torch.amp.GradScaler.scale` (and `torch.cuda.amp.GradScaler.scale` when it is a different class): record the unscaled loss from its argument and remember `id()` of the returned tensor; `tensor_backward` skips `_set_loss` for that id.
  - `cli`: a flag that needs a value and has none prints `--budget needs a value, like 8m` (`--report-dir needs a value, like ./reports`) and returns 2.
- [ ] **Step 4: Run the full suite; expected: all pass.**
- [ ] **Step 5: Commit** `Plan 1 leftovers: Repository pushes, short dead check, cleanup after stop, unscaled AMP loss`.

### Task 2: Taps, thresholds, initial loss and loader bottleneck

**Files:**
- Create: `src/goodnight/taps.py`, `src/goodnight/thresholds.py`
- Modify: `src/goodnight/instruments.py`, `src/goodnight/runner.py`, `src/goodnight/checks.py`, `src/goodnight/report.py`, `src/goodnight/session.py`
- Test: `tests/test_taps.py`, `tests/test_checks.py`, `tests/test_e2e.py`
- Scripts: `tests/scripts/broken_init_logits.py`, `tests/scripts/broken_slow_loader.py`, `tests/scripts/healthy_classifier.py`, `tests/scripts/healthy_dict_batches.py`

**Interfaces:**
- Consumes: `Recorder` (plan 1).
- Produces:
  - `class LoaderTap` with `install()`, `remove()`, `mode: Literal["plain", "cut", "repeat"]`, `cut_batches: int`, `train_loader_id: int | None`, `epochs: int` (times the training loader's `__iter__` was called), `wait_s: list[float]`, `on_new_epoch: Callable[[int], None] | None`, `datasets: dict[int, Dataset]`.
  - `class LossTap` with `install()`, `remove()`, `calls: list[dict]` per step, `last_target: torch.Tensor | None` (by reference).
  - `thresholds.py` constants (provisional values here, final in Task 8): `INITIAL_LOSS_RATIO = 1.5`, `INITIAL_LOSS_MIN_EXCESS = 1.0`, `LOADER_SHARE = 0.5`, `LOADER_MIN_WAIT_S = 0.02`, `LOADER_SKIP_FIRST = 5`.
  - `Report.probes: dict[str, dict]` (raw measures per probe name), written into the JSON as `"probes"`.

- [ ] **Step 1: Failing tests**
  - `test_loader_tap_times_waits`: a `DataLoader` over a dataset whose `__getitem__` sleeps 10 ms, batch 4; after 3 batches `wait_s` has 3 values each >= 0.035.
  - `test_loader_tap_cut_and_repeat`: `cut` with `cut_batches=2` yields 2 batches per epoch and `len(loader) == 2`; `repeat` yields the first batch object 5 times in a row (`torch.equal`) and `len(loader)` unchanged.
  - `test_loader_tap_handles_dict_batches`: a loader yielding `{"input_ids": LongTensor, "attention_mask": BoolTensor, "labels": LongTensor}` works in all three modes.
  - `test_loss_tap_cross_entropy`: module `CrossEntropyLoss(label_smoothing=0.1)` and functional `F.cross_entropy` both recorded as `{"fn": "cross_entropy", "classes": C, "smoothing": ..., "value": ...}`; `F.mse_loss` recorded with `classes: None`; `last_target` is the target tensor object.
  - `test_initial_loss_warn`: `analyze_baseline` with `loss_fn = {"fn": "cross_entropy", "classes": 10, "smoothing": 0.0, "first": 9.0}` gives WARN `initial_loss` with evidence `expected about ln 10 = 2.30 at initialization, got 9.00`; `first = 2.4` gives none; `smoothing = 0.1` gives none; `first = 0.3` (pretrained) gives none.
  - `test_loader_bottleneck_warn`: measures with waits 0.08 s and step intervals 0.1 s (after the first 5) give WARN `loader_bottleneck` with evidence `the training loop waited for data 80% of the time (0.080 s of 0.100 s per step)`; waits of 0.001 s give none.
  - e2e: `broken_init_logits.py` (logits multiplied by 50 before `CrossEntropyLoss`, 10 classes) gives WARN `initial_loss`; `broken_slow_loader.py` (`__getitem__` sleeps 5 ms, batch 32, `num_workers=0`) gives WARN `loader_bottleneck`; `healthy_classifier.py` and `healthy_dict_batches.py` give no FAIL and no WARN. The JSON report has `probes.baseline.loss_fn`.
- [ ] **Step 2: Run them; expected: all new tests fail (import errors for `taps`).**
- [ ] **Step 3: Implement.**
  - `LoaderTap` patches `torch.utils.data.DataLoader.__iter__` and `__len__`. The returned iterator is wrapped: `__next__` times the wait into the current step's slot; in `repeat` mode the first batch is pulled once and returned on every `next()`, `len(loader)` times per epoch, so epoch code still runs; in `cut` mode the iterator raises `StopIteration` after `cut_batches`. The training loader is the one whose batch was the most recent `next()` when the first optimizer step's pre-hook ran (the Recorder tells the tap); `__iter__` on it increments `epochs` and calls `on_new_epoch(epochs)`.
  - `LossTap` patches `torch.nn.functional` names: `cross_entropy`, `nll_loss`, `binary_cross_entropy`, `binary_cross_entropy_with_logits`, `mse_loss`, `l1_loss`, `smooth_l1_loss`, `huber_loss`. Each call records `fn`, `value` (float of a scalar output, else null), `classes` (`input.shape[1]` for `cross_entropy`/`nll_loss` with an integer target, else null), `smoothing` (`label_smoothing` kwarg, 0.0 default), and keeps `target` (second positional or `target=` kwarg) by reference. Calls under `torch.no_grad()` are ignored (eval loops).
  - Recorder step record gains `lr`; per-step slots in both taps are keyed by the Recorder's step index; `measures["loss_fn"]` comes from the first step's first loss call, `measures["loader"]` from the tap (null when no DataLoader fed the first step).
  - `checks`: `_initial_loss` warns when `fn == "cross_entropy"`, `smoothing == 0`, `classes >= 2`, and `first > INITIAL_LOSS_RATIO * ln C` and `first - ln C > INITIAL_LOSS_MIN_EXCESS` (above only: a lower loss means pretrained weights). `_loader` uses steps after `LOADER_SKIP_FIRST`: share = sum(wait) / sum(step interval); warns when share >= `LOADER_SHARE` and mean wait >= `LOADER_MIN_WAIT_S`.
  - Session passes `result["measures"]` into `Report.probes["baseline"]`.
- [ ] **Step 4: Run the full suite; expected: all pass.**
- [ ] **Step 5: Commit** `Taps and thresholds: initial loss and loader bottleneck`.

### Task 3: In-process checks after the baseline: inputs, leak, train vs eval, data tail

**Files:**
- Create: `src/goodnight/post.py`
- Modify: `src/goodnight/instruments.py`, `src/goodnight/runner.py`, `src/goodnight/checks.py`, `src/goodnight/thresholds.py`
- Test: `tests/test_post.py`, `tests/test_checks.py`, `tests/test_e2e.py`
- Scripts: `tests/scripts/broken_leak_channel.py`, `tests/scripts/broken_zero_channel.py`, `tests/scripts/broken_tail_sample.py`, `tests/scripts/broken_bn_tiny_batch.py`, `tests/scripts/healthy_autoencoder.py`, `tests/scripts/healthy_bn_dropout.py`

**Interfaces:**
- Consumes: `LossTap.last_target`, `LoaderTap.datasets`, `LoaderTap.train_loader_id` (Task 2).
- Produces:
  - Recorder keeps, for steps 0 and 1, the first root forward call's `(args, kwargs)` and the loss target of that step (references); for every step, per-channel min and max of each floating root-forward tensor argument that does not require grad.
  - `post.channel_ranges(t: Tensor) -> tuple[list[float], list[float]]`: channel = dim 1 for 3+ dims, the last dim for 2 dims; 1-dim and 0-dim tensors give `([], [])`.
  - `post.leak(inputs: dict[str, Tensor], target: Tensor) -> list[dict]` with `r2` per channel.
  - `post.train_eval(root: nn.Module, args, kwargs) -> dict`.
  - `post.tail(dataset, n: int, seconds: float) -> dict`.
  - Thresholds: `CONSTANT_MIN_SAMPLES = 256`, `LEAK_R2 = 0.99` (the spec's value), `LEAK_MIN_ELEMENTS = 100`, `TRAIN_EVAL_REL_DIFF = 0.5`, `TAIL_SAMPLES = 64`, `TAIL_SECONDS = 30`.

- [ ] **Step 1: Failing tests**
  - `test_channel_ranges_dims`: `[B,3,H,W]` gives 3 channels; `[B,F]` gives F; `[B]` gives none.
  - `test_leak_finds_copied_channel`: input `[64,4,8,8]` random with channel 2 = `0.5 * y + 1`, target `y` `[64,8,8]`; channel 2 has `r2 > 0.999`, others `< 0.1`. Tabular `[256,6]` with column 3 = target `[256]` is found the same way. Target equal to the input tensor (`torch.equal`) gives `{"skipped": "target is the input"}`.
  - `test_train_eval_ignores_dropout`: a model with `nn.Dropout(0.5)` and no norm layers gives `rel_diff < 1e-6`. A `BatchNorm1d` model whose running stats were never updated (fresh, momentum 0) on inputs with mean 5 gives `rel_diff > 1`. A module that calls `F.dropout(x, 0.5, self.training)` gives `{"skipped": "train mode output is random"}`.
  - `test_tail_reports_bad_samples`: dataset of 100 where index 99 raises `ValueError` and index 98 returns a NaN: `errors[0]["index"] == 99`, `98 in nonfinite`, and indices 98 and 99 were both read (the last 8 indices are always read). An `IterableDataset` gives `{"skipped": "iterable dataset"}`.
  - `test_input_checks_judged`: `analyze_baseline` gives WARN `constant_input` naming `x` channel 1 and value 0.0 when `samples >= 256`, nothing when `samples < 256`; WARN `leak` with evidence `input x channel 2 predicts the target alone (R^2 = 0.9993)`; WARN `train_eval` with evidence `outputs differ by 140% between train() and eval() on the same batch (dropout off)`; FAIL `tail_error` `Sample 99 of the training dataset fails to load: ValueError: bad file`; WARN `tail_nonfinite` naming the indices.
  - e2e: each `broken_*` script of this task gives its finding (`broken_leak_channel`: CRDE shape, an image channel equal to the target pixel map; `broken_zero_channel`: input channel 1 always 0.0; `broken_tail_sample`: the dataset's last sample holds a NaN, giving WARN `tail_nonfinite`; `broken_bn_tiny_batch`: batch size 2 with `BatchNorm2d` and inputs whose scale differs per batch); `healthy_autoencoder.py` (target is the input) and `healthy_bn_dropout.py` give no FAIL and no WARN.
- [ ] **Step 2: Run them; expected: fail on import of `post`.**
- [ ] **Step 3: Implement.**
  - Inputs come from the root forward arguments, not from the loader: they are what the model received, on any device, also in loops without a DataLoader. Arg names are the forward parameter names from `inspect.signature(root.forward)` (fallback `arg0`, `arg1`; dict kwargs by key). Integer and bool tensors are skipped (token ids and masks are categorical).
  - `leak`: for each floating input `X` and channel `c`, if `X[:, c]` and the target have the same number of elements per sample (target squeezed of size-1 dims), fit `y = a x + b` by closed-form least squares in float64 over all elements of steps 0 and 1; `r2 = 1 - SS_res / SS_tot`; skip when `SS_tot == 0`, `x` is constant, or fewer than `LEAK_MIN_ELEMENTS` elements. No target recorded gives `{"skipped": "no target seen in a loss function"}`.
  - `train_eval`: only with exactly one root that has parameters. Under `torch.no_grad()`: `eval()` forward; then `train()` with every `nn.modules.dropout._DropoutNd` and `nn.AlphaDropout` set to `eval()`, forward twice. Outputs (tensor, tuple, dict, objects with tensor attributes) are flattened to floating tensors. If the two train outputs differ (rel > 1e-6): skipped as random. Else `rel_diff = ||train - eval|| / (||eval|| + 1e-12)`. Runs last in the process; state it changes (BatchNorm running stats) is never used again.
  - `tail`: the training loader's dataset (from `LoaderTap`), map-style only; indices: the last 8, plus random ones (seed 0) up to `TAIL_SAMPLES`; stop after `TAIL_SECONDS`. Each sample's floating tensors are checked for non-finite values; exceptions are recorded with type and first line of the message.
  - `runner`: after the baseline loop ends (StopProbe or finished, not crashed), call these in the order tail, inputs, leak, train_eval, each in `try/except Exception` recording `{"skipped": "goodnight error: ..."}` so a measurement failure never becomes a finding about the user's script.
  - `checks`: `constant_input` (WARN) when `samples >= CONSTANT_MIN_SAMPLES`, title `Input {arg} channel {c} never varied in {samples} samples (always {value})`, evidence `if it varies at deploy time the model has never seen it`; `leak` (WARN) when `r2 >= LEAK_R2`; `train_eval` (WARN) when `rel_diff >= TRAIN_EVAL_REL_DIFF`; `tail_error` (FAIL), `tail_nonfinite` (WARN: a NaN can be a deliberate missing-value marker). Every `{"skipped": reason}` measure becomes one line of a single UNSEEN `not_checked`: `Not checked: data tail (iterable dataset), leak (no target seen in a loss function)`.
- [ ] **Step 4: Run the full suite; expected: all pass.**
- [ ] **Step 5: Commit** `Post-baseline checks: constant inputs, leak, train vs eval, data tail`.

### Task 4: Clamp lines, and the probe sequence

The first task that runs a second probe, so it also builds the sequence the later probes use.

**Files:**
- Create: `src/goodnight/watch.py`
- Modify: `src/goodnight/instruments.py`, `src/goodnight/runner.py`, `src/goodnight/launch.py`, `src/goodnight/session.py`, `src/goodnight/checks.py`, `src/goodnight/report.py`, `src/goodnight/thresholds.py`
- Test: `tests/test_watch.py`, `tests/test_session.py`, `tests/test_e2e.py`
- Scripts: `tests/scripts/broken_clamp_grad.py`, `tests/scripts/broken_clamp_compiled.py`, `tests/scripts/healthy_masked_attention.py`, `tests/scripts/healthy_compile.py`

**Interfaces:**
- Produces:
  - `watch.user_frame(roots: list[str]) -> str | None`: the innermost frame of the current Python stack inside a root and outside site-packages and goodnight, as `relpath:line`. Runner's `_where` uses the same filter.
  - `class ClampWatch(TorchFunctionMode)` with `sites: dict[str, dict]` (keys `where`; values `op`, `saturated`, `elements`).
  - `run_probe(spec, timeout_s)`: `spec["env"]` (dict, optional) is merged into the probe's environment.
  - `session.PROBES`: ordered list of `(name, applies(baseline_result) -> bool | str, steps(baseline_result) -> int)`; a string from `applies` is the UNSEEN reason.
  - Each probe runs with `tmpdir = <session tmp>/<probe>`.
  - Thresholds: `CLAMP_SATURATION = 0.9`, `CLAMP_SAMPLE_STEPS = (1, 10, 30)`.
  - Finding UNSEEN `budget`: `Not run, the budget ran out: {names}`.
  - Checked line: `Checked {N} optimizer steps in {wall} (startup {s}); probes: {names}.` where wall and startup print as `41s` or `2m05s`.

- [ ] **Step 1: Failing tests**
  - `test_clamp_watch_measures_saturation`: inside the mode, `x.clamp(-0.1, 0.1)` on `randn(1000, requires_grad=True)` records about 0.92 saturation at the test's own line; `torch.clamp(x, min=0)` records about 0.5; a clamp on a tensor that does not require grad, or under `torch.no_grad()`, records nothing; `masked_fill(mask, -inf)` records nothing.
  - `test_sampled_steps_only`: a probe of `healthy_loop.py` with the clamp watch reports calls only from steps 1, 10, 30 (the watch counts the steps it was on: 3).
  - `test_compiled_baseline_skips_samples`: `healthy_compile.py` (`torch.compile(model, backend="eager")`) gives `measures["compiled"] == True` and `measures["clamps"] == {"skipped": "compiled"}`.
  - `test_session_runs_eager_probe_for_compiled`: the session on `broken_clamp_compiled.py` runs the `eager` probe with `TORCHDYNAMO_DISABLE=1` and reports the clamp WARN at the clamp's line.
  - `test_budget_skips_later_probes`: with `budget_s` just above the baseline's wall time, later probes are listed in UNSEEN `budget`, the verdict is still computed from the baseline.
  - `test_crashed_baseline_skips_probes`: after a baseline crash, no other probe runs and UNSEEN says `Other probes were not run because the baseline crashed`.
  - e2e: `broken_clamp_grad.py` (NCAMGP loss 1: `state[:, :4].clamp(0, 1)` on values mostly outside [0, 1] during training) gives WARN `clamp_saturates` with `at broken_clamp_grad.py:<line>` and evidence `95% of elements fall outside [0, 1], so their gradient is zero`; `healthy_masked_attention.py` and `healthy_compile.py` give no FAIL and no WARN.
- [ ] **Step 2: Run them; expected: fail.**
- [ ] **Step 3: Implement.**
  - `ClampWatch` handles `torch.clamp`, `torch.clip`, `Tensor.clamp`, `Tensor.clip`, `Tensor.clamp_`, `Tensor.clip_`, `torch.clamp_min`, `torch.clamp_max`, `F.hardtanh`; only when `torch.is_grad_enabled()` and the input is floating and requires grad. Saturated = elements strictly outside the bounds (their gradient is zero); bounds may be numbers or tensors (broadcast). Aggregated per call site.
  - The Recorder enters the watch in the post-step hook of step `s - 1` and leaves it in the post-step hook of step `s` for each `s` in `CLAMP_SAMPLE_STEPS`, unless `compiled` is set. `compiled` is set by wrappers on `torch.compile` and `nn.Module.compile` (when present), installed with the Recorder.
  - Session order after the baseline: `nan_origin` (Task 5), `eager` (when `compiled`), `short_epoch` (Task 6), `overfit` (Task 7). Each probe gets `timeout = remaining budget`; a probe is skipped as `budget` when `remaining < 1.2 * baseline startup + 20 s`. The baseline keeps plan 1's behavior when it is the only probe.
  - `checks.analyze(result)` dispatches on `result["probe"]`; `clamp_saturates` (WARN) for each site with `sat >= CLAMP_SATURATION`.
  - The `eager` probe: env `TORCHDYNAMO_DISABLE=1`, steps `max(CLAMP_SAMPLE_STEPS) + 1`, only `clamps` measured, crash findings deduplicated against the baseline's (same type and `where`).
- [ ] **Step 4: Run the full suite; expected: all pass.**
- [ ] **Step 5: Commit** `Clamp lines on sampled steps, eager probe under compile, probe sequence within the budget`.

### Task 5: NaN origin probe

**Files:**
- Modify: `src/goodnight/watch.py`, `src/goodnight/runner.py`, `src/goodnight/session.py`, `src/goodnight/checks.py`
- Test: `tests/test_watch.py`, `tests/test_e2e.py`
- Scripts: `tests/scripts/broken_unbounded_exp.py`, `tests/scripts/broken_sqrt_backward.py`

**Interfaces:**
- Consumes: `user_frame`, the probe sequence (Task 4).
- Produces: `class NanWatch(TorchFunctionMode)` with `origin: dict | None`, `first_inf: dict | None`, raising `StopProbe` right after recording a NaN origin.

- [ ] **Step 1: Failing tests**
  - `test_nan_watch_points_at_birth`: in a function where line A does `y = x.exp()` with large `x` (inf) and line B does `z = y - y` (NaN), `first_inf["where"]` ends with line A, `origin["where"]` with line B, `origin["kind"] == "nan"`.
  - `test_nan_watch_ignores_masking`: `scores.masked_fill(mask, float("-inf")).softmax(-1)` with no fully masked row records nothing.
  - `test_nan_watch_ignores_inherited_nan`: an op whose input already holds NaN is not an origin.
  - `test_backward_origin`: running `broken_sqrt_backward.py` as a `nan_origin` probe gives `origin = {"phase": "backward", "op": "SqrtBackward0", "where": "broken_sqrt_backward.py:<line of the sqrt>"}`.
  - e2e: `broken_unbounded_exp.py` (NCAMGP loss 3: unbounded channel through `exp` until it overflows around step 20) gives the plan 1 FAIL `nonfinite` and, under it, evidence `born at broken_unbounded_exp.py:<line>: exp gave inf at step <k>` and `first NaN at ...`. `nan_loss.py` (plan 1) gives evidence pointing at its `torch.log(torch.tensor(0.0))` line.
- [ ] **Step 2: Run them; expected: fail.**
- [ ] **Step 3: Implement.**
  - `NanWatch.__torch_function__` runs the op, then checks floating tensor outputs. NaN in an output with no NaN in any tensor input is the origin. Inf in an output with no inf in any tensor input is `first_inf`, except for `masked_fill`, `masked_fill_`, `fill_`, `full`, `full_like`, `where`, `index_fill`, `index_fill_`, `new_full`, `scatter`, `scatter_` (they place constants on purpose). Records `op` (`func.__name__`), `where = user_frame(roots)`, `step` (the Recorder's current count), `phase = "forward"`.
  - Probe `nan_origin`: applies when the baseline saw a non-finite loss or gradient; steps = that step index + 1; env `TORCHDYNAMO_DISABLE=1`; `torch.autograd.set_detect_anomaly(True)`; the watch is on for every step. The runner captures warnings whose text starts with `Error detected in`, and when the run ends with a `RuntimeError` matching `Function '(\w+)' returned nan values`, sets `origin` with `phase = "backward"`, `op` from the match, `where` = the innermost `File "...", line N` of the captured trace that lies in a root.
  - `checks`: the baseline's `nonfinite` FAIL gains evidence lines from the `nan_origin` measures; `analyze` merges them in the session (the FAIL stays one finding, now with `where` set to the origin). No origin found: evidence `goodnight re-ran the script with every torch call checked and did not find where it started (it may depend on randomness)`.
- [ ] **Step 4: Run the full suite; expected: all pass.**
- [ ] **Step 5: Commit** `NaN origin: the line where the first NaN or inf was born, forward or backward`.

### Task 6: Short epoch and checkpoint round trip

**Files:**
- Create: `src/goodnight/ckpt.py`
- Modify: `src/goodnight/sandbox.py` (record saves), `src/goodnight/runner.py`, `src/goodnight/session.py`, `src/goodnight/checks.py`, `src/goodnight/thresholds.py`
- Test: `tests/test_ckpt.py`, `tests/test_e2e.py`
- Scripts: `tests/scripts/broken_epoch_end_crash.py`, `tests/scripts/broken_ckpt_mismatch.py`, `tests/scripts/healthy_epochs_ckpt.py`, `tests/scripts/healthy_rare_ckpt.py`, `tests/scripts/healthy_cycle_loader.py`

**Interfaces:**
- Consumes: `LoaderTap` `cut` mode and `on_new_epoch` (Task 2); the probe sequence (Task 4).
- Produces:
  - `SideEffectLog.saves: list[dict]` with `real`, `target`, `kind` (`"torch"` or `"safetensors"`), appended by the patched writers.
  - `ckpt.roundtrip(path: str, kind: str, roots: list[nn.Module]) -> dict` (the `roundtrip` row of the result format).
  - Thresholds: `SHORT_EPOCH_BATCHES = 3`, `SHORT_EPOCH_EPOCHS = 2`, `SHORT_EPOCH_MAX_STEPS = 40`, `CKPT_MATCH_MIN_OVERLAP = 0.5`.

- [ ] **Step 1: Failing tests**
  - `test_roundtrip_state_dict`: `torch.save(model.state_dict(), p)` gives `ok`, `matched == "Net"`, empty lists; `torch.save({"model": sd, "opt": opt.state_dict(), "epoch": 3}, p)` gives `ok` with `matched == "Net (key 'model')"`; a dict holding a `dataclass` config gives `ok` and `full_unpickle == True`.
  - `test_roundtrip_mismatch`: saving `model.encoder.state_dict()` under `"model"` gives `missing` naming the head's keys; a tensor saved with a different shape gives `mismatched` with `"head.weight: saved (3, 16), model (4, 16)"`; `_orig_mod.` and `module.` prefixes are stripped before matching.
  - `test_roundtrip_unreadable`: a truncated file gives `ok == False` and `error` set; a file with no dict of tensors overlapping any root gives `matched == None` and `ok == True`.
  - e2e: `broken_epoch_end_crash.py` (eval at epoch end divides by a key missing from a metrics dict) gives FAIL `crash` titled `The script crashed at the end of an epoch: KeyError: ...` with the line; `broken_ckpt_mismatch.py` gives FAIL `ckpt_mismatch`; `healthy_epochs_ckpt.py` gives no FAIL/WARN and the JSON shows `epochs == 2` and one `roundtrip` row with `ok`; `healthy_rare_ckpt.py` (saves every 1000 steps) gives UNSEEN `no_checkpoint`; `healthy_cycle_loader.py` (`itertools.cycle(loader)`) gives UNSEEN `no_epoch_boundary`. The user's directory is byte-identical after each run (plan 1 backstop).
- [ ] **Step 2: Run them; expected: fail.**
- [ ] **Step 3: Implement.**
  - Probe `short_epoch`: `LoaderTap` in `cut` mode with `SHORT_EPOCH_BATCHES` for every DataLoader (eval loaders too, so eval is short); `on_new_epoch(n)` raises `StopProbe` when `n == SHORT_EPOCH_EPOCHS + 1`, after the epoch-end code of two epochs has run; the Recorder's step cap is `SHORT_EPOCH_MAX_STEPS`. `measures["epochs"]` = completed epochs.
  - After the run (any status but crashed before the first step), `roundtrip` for each distinct saved path, last 3 by time: `torch.load(target, map_location="cpu", weights_only=True)`; on an `UnpicklingError` that mentions weights_only, retry with `weights_only=False` (the file was written seconds ago by the user's own script in this probe) and set `full_unpickle`. Safetensors through `safetensors.torch.load_file`. Matching: every dict of tensors at the top level or one level down is compared with each root's `state_dict()` after stripping `module.` and `_orig_mod.` prefixes; the best match is the pair with the largest key overlap, accepted when overlap >= `CKPT_MATCH_MIN_OVERLAP` of the root's keys.
  - `checks`: crash in this probe: FAIL `crash` with title prefix `The script crashed at the end of an epoch: ` (deduplicated against a baseline crash with the same type and line); `ok == False`: FAIL `ckpt_unreadable` `Checkpoint {path} does not load back: {error}`; a match with missing or mismatched keys: FAIL `ckpt_mismatch` listing up to 10; `full_unpickle`: UNSEEN `ckpt_needs_unpickle` (`Checkpoint {path} loads only with weights_only=False, so it was checked with full unpickling`); no save: UNSEEN `no_checkpoint`; `epochs < SHORT_EPOCH_EPOCHS` with the probe ended by the step cap: UNSEEN `no_epoch_boundary`.
- [ ] **Step 4: Run the full suite; expected: all pass.**
- [ ] **Step 5: Commit** `Short epoch: epoch-end code and checkpoint round trip in the first minute`.

### Task 7: Overfit one batch

**Files:**
- Modify: `src/goodnight/runner.py`, `src/goodnight/session.py`, `src/goodnight/checks.py`, `src/goodnight/thresholds.py`
- Test: `tests/test_checks.py`, `tests/test_e2e.py`
- Scripts: `tests/scripts/broken_cannot_overfit.py`, `tests/scripts/healthy_warmup.py`

**Interfaces:**
- Consumes: `LoaderTap` `repeat` mode (Task 2), step `lr` (Task 2), the probe sequence (Task 4).
- Produces: thresholds `OVERFIT_STEPS = 200`, `OVERFIT_FRACTION = 0.5`; findings WARN `cannot_overfit`, UNSEEN `overfit_warmup`, UNSEEN `overfit_not_applicable`.

- [ ] **Step 1: Failing tests**
  - `test_overfit_judgement`: losses from 2.3 falling to 0.05 give nothing; flat at 2.3 give WARN `cannot_overfit` with evidence `loss went from 2.300 to 2.290 in 200 steps on one repeated batch`; `lr_rising` gives UNSEEN `overfit_warmup`; any negative loss gives UNSEEN `overfit_not_applicable`; two optimizers give UNSEEN `overfit_not_applicable`.
  - e2e: `broken_cannot_overfit.py` (a `Sigmoid` output trained with MSE against targets in [10, 20]) gives WARN `cannot_overfit`; `healthy_warmup.py` (linear warmup over 1000 steps then cosine) gives UNSEEN `overfit_warmup` and no WARN; `healthy_classifier.py`, `healthy_loop.py` and `healthy_cycle_loader.py` (Task 6; `itertools.cycle` over a repeating loader) give no WARN.
- [ ] **Step 2: Run them; expected: fail.**
- [ ] **Step 3: Implement.**
  - Probe `overfit`: applies when the baseline's first step was fed by a DataLoader and there is one optimizer (else UNSEEN with the reason: `needs a DataLoader (goodnight.batch comes in a later version)` or `the script has several optimizers`); `LoaderTap` in `repeat` mode for the training loader; steps `OVERFIT_STEPS`, shortened to fit the remaining budget using the baseline's step time.
  - `measures["lr_rising"]`: any step's `lr` greater than the first step's.
  - Judgement: start = mean of the first 3 losses, end = mean of the last 5; WARN when `end > OVERFIT_FRACTION * start`; needs at least 20 steps, else UNSEEN `budget`.
- [ ] **Step 4: Run the full suite; expected: all pass.**
- [ ] **Step 5: Commit** `Overfit one batch, inconclusive under warmup`.

### Task 8: Calibration

**Files:**
- Create: `tools/calibrate.py`
- Modify: `src/goodnight/thresholds.py`
- Test: `tests/test_corpus.py`

**Interfaces:**
- Consumes: every `healthy_*`/`broken_*` script and the JSON `probes` (Tasks 2-7).
- Produces: final threshold values; `tests/test_corpus.py` marked `slow` (deselected by default with `-m "not slow"` in `pyproject.toml`, run in this task and before every release).

- [ ] **Step 1:** Write `tests/test_corpus.py`: every `healthy_*.py` gives exit 0 with no FAIL and no WARN; every `broken_*.py` gives the finding id named in its first-line comment (`# expect: leak`). Run it; expected: pass or fail depending on the provisional values. Read every failure.
- [ ] **Step 2:** Write `tools/calibrate.py`: run goodnight on every corpus script and on the extra healthy scripts in `tools/calibration_extra/` (written in this step: SGD with a small LR, a 2-class problem, a denoising autoencoder with noise 0.1, a regression with a constant bias feature, a CNN with BatchNorm and batch 32, a tiny MLP with `num_workers=0`), print one table per threshold: metric, value per script, healthy max, broken min.
- [ ] **Step 3:** Set each threshold between the healthy maximum and the broken minimum, nearer the healthy side only when the margin is wide. Write the evidence comment above each constant: the scripts, the healthy max, the broken min, the date. A threshold whose healthy max and broken min overlap is a finding: rule on it in the ledger (change the metric, add a condition, or demote to UNSEEN), never paper over it.
- [ ] **Step 4:** Run `tests/test_corpus.py` and the full suite; expected: all pass.
- [ ] **Step 5:** Try it by hand on `~/NCAMGP/src/train.py` with its default config. Expected: no FAIL that is not a real bug, no WARN without a reason the owner would accept; `git status` in `~/NCAMGP` clean and nothing newer than the run outside `.git` and `.venv`. Record the report's FAIL/WARN/UNSEEN lines in the ledger.
- [ ] **Step 6: Commit** `Calibrated thresholds with evidence; corpus test`.
