# goodnight plan 4: reach and release

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** goodnight works on the scripts people actually have (custom loops, HF Trainer, Lightning, a project venv it was not installed into), can be silenced where a warning is deliberate, demonstrates itself in a minute, ships with a Claude Code skill and a README that tells the story of the name, and passes its release gate as a built wheel.

**Architecture:** the probe machinery of plans 1 to 3 stays. New: an interpreter finder in the session (probes run with the project's Python, goodnight on `PYTHONPATH`); a small public API module (`goodnight.batch`, `goodnight.check`) that talks to the running probe through one module-level hook object; framework adapters that only read totals and checkpoint writes; a suppression filter applied after the session; a `demo` subcommand over packaged copies of the broken corpus.

**Tech Stack:** Python >= 3.11, torch >= 2.1, `tomllib`; dev only: pytest, numpy, transformers, lightning.

**Spec:** `docs/superpowers/specs/2026-12-18-goodnight-design.md`

## Global Constraints

- Runtime dependency: `torch>=2.1` only. transformers and lightning are dev dependencies; tests that need them use `pytest.importorskip`.
- Python >= 3.11, for goodnight and for the interpreter it runs probes with.
- FAIL only for facts; WARN with evidence; UNSEEN for what was not checked. The healthy corpus (now including the new healthy scripts and `tools/calibration_extra`) gives zero FAIL and zero WARN: release gate.
- No side effects on the user's files; the backstop stays.
- Exit codes: 0 no FAIL, 1 any FAIL, 2 goodnight itself failed.
- Writing: no em dashes, no emoji, no hype words; README in English.
- No GitHub repository creation, push, PyPI upload or branch merge without the owner's explicit confirmation.

## Review Focus

1. The project's interpreter is Python 3.10, cannot import torch, or does not exist: goodnight stops with exit 2 and one line naming the interpreter and the fix (`--python PATH`), before any probe. (Task 1)
2. HF `Trainer` with `save_total_limit=2` and the default `report_to`: the user's directory is byte-identical afterwards, the Trainer's own exception handling does not swallow `StopProbe`, and the total comes from the Trainer. (Task 3)
3. Lightning's interrupt handling catches `BaseException`, runs teardown and callbacks, and re-raises: the probe ends as stopped, not as a crash, and Lightning's `.ckpt` written through a byte buffer counts as a checkpoint. (Task 3)
4. `goodnight.batch` called outside goodnight (`python train.py`), with one tensor, with a dict, or with tensors on the GPU: returns its arguments unchanged (same objects), costs nothing measurable. (Task 2)
5. A suppression rule whose `where` is written relative to the project root rather than the script's folder, and a rule naming a FAIL id: the first matches by path suffix, the second is refused with a line in the report and never hides the FAIL. (Task 4)

---

### Task 1: Probes run with the project's interpreter

**Files:**
- Create: `src/goodnight/interpreter.py`
- Modify: `src/goodnight/session.py` (`run_probe`, `Target`), `src/goodnight/cli.py`, `src/goodnight/report.py` (checked line)
- Test: `tests/test_interpreter.py`, `tests/test_e2e.py`

**Interfaces:**
- Produces: `find(target: Target, cli_python: str | None) -> tuple[str, str]` (path, how: `"--python"`, `"VIRTUAL_ENV"`, `".venv next to the script"`, `"goodnight's own"`); order: `--python`; `$VIRTUAL_ENV/bin/python` when set; the nearest `.venv/bin/python` or `venv/bin/python` from the script's folder up to (and including) the working directory; `sys.executable`.
- Produces: `check(python: str) -> str | None`: runs `[python, "-c", "import sys, torch; ..."]` with a 120 s timeout; returns goodnight's error text or None. Errors: `goodnight runs your script with {python} ({how}), which {reason}; pass --python PATH to choose another` where reason is `does not exist`, `is Python 3.10; goodnight needs 3.11 or newer`, or `cannot import torch: {last line of stderr}`.
- Produces: `Target.python: str | None`; `run_probe` starts `[python, "-m", "goodnight.runner", spec]` with `PYTHONPATH` = goodnight's package parent, then the existing value. `checked["python"]`; the report's Checked line ends `with {python}` only when it is not goodnight's own interpreter.
- CLI: `--python PATH`.

- [ ] **Step 1: Failing tests:** `test_find_order` (tmp tree: script folder with `.venv/bin/python` symlinked to `sys.executable`; `VIRTUAL_ENV` set to another fake venv wins; `--python` wins over both; nothing found gives `sys.executable`); `test_check_errors` (missing path; a fake `python` shell script printing `Python 3.10` for the version query; one that fails `import torch`): each message as above; e2e `test_runs_with_project_venv` (a copied script next to a `.venv` whose python is a symlink to the dev interpreter: `rep["checked"]["python"]` is that path and the run is clean).
- [ ] **Step 2: Run; expected: fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Full suite; expected: pass.**
- [ ] **Step 5: Commit** `Probes run with the project's own Python`.

### Task 2: `goodnight.batch` and `goodnight.check`

**Files:**
- Create: `src/goodnight/api.py`; Modify: `src/goodnight/__init__.py`, `src/goodnight/runner.py`, `src/goodnight/taps.py`, `src/goodnight/session.py` (probe `applies`)
- Scripts: `tests/scripts/healthy_custom_batch.py`, `tests/scripts/broken_leak_custom.py` (`# expect:` the leak finding id), `tests/scripts/healthy_check_api.py`
- Test: `tests/test_api.py`, `tests/test_e2e.py`

**Interfaces:**
- Produces: `api.HOOKS: ProbeHooks | None` (set by the runner for the probe's lifetime). `ProbeHooks.batch(args: tuple) -> tuple`.
- Produces: `batch(*tensors)`: no hooks: returns `tensors[0]` for one argument, else the tuple, the same objects. In a probe: the last argument is the target when there are two or more (recorded as the step's target for the leak check, like a recognized loss's target); every argument feeds the input statistics; in the overfit probe the first call's arguments are kept and returned on every later call; a dict argument is passed through and not measured (UNSEEN reason unchanged).
- Produces: `check(model, loader, loss_fn, optimizer, steps: int | None = None) -> Report | None`: in a probe, runs the plain loop (`for x, y in loader`, moved to the model's device, `loss_fn(model(x), y)`, zero_grad, backward, step) until the probe stops it; outside goodnight, runs `run_session` on `sys.argv[0]` with `sys.argv[1:]`, prints the report, writes the report files, and returns the `Report`.
- Overfit one batch, input checks and leak no longer say "needs a DataLoader" when the baseline saw `goodnight.batch` (`measures["api_batch"] = True`).

- [ ] **Step 1: Failing tests:** `test_batch_outside_goodnight` (returns the same objects for 1 and 3 arguments, and a dict); `test_batch_in_overfit_repeats` (hooks in repeat mode return the first call's tensors); e2e: `healthy_custom_batch.py` quiet with probes including `overfit one batch`; `broken_leak_custom.py` gives the leak WARN naming its channel; `python healthy_check_api.py` (plain interpreter, no CLI) prints a report ending `Safe to sleep.` and exits 0.
- [ ] **Step 2: Run; expected: fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Full suite and `pytest -m slow`; expected: pass.**
- [ ] **Step 5: Commit** `goodnight.batch and goodnight.check for loops without a DataLoader`.

### Task 3: HF Trainer and Lightning

**Files:**
- Create: `src/goodnight/frameworks.py`
- Modify: `src/goodnight/schedule.py` (external total), `src/goodnight/sandbox.py` (checkpoint files written through `open`), `src/goodnight/taps.py` (training loader), `src/goodnight/runner.py`, `pyproject.toml` (dev group)
- Scripts: `tests/scripts/healthy_hf_trainer.py` (tiny `BertForSequenceClassification` from a `BertConfig`, no download, random token dataset, `TrainingArguments(max_steps=3000, save_steps=500, save_total_limit=2, use_cpu=True)`, default `report_to`), `tests/scripts/healthy_lightning.py` (MLP `LightningModule`, `Trainer(max_epochs=60, accelerator="cpu")`, default checkpointing and logger)
- Test: `tests/test_frameworks.py`, `tests/test_e2e.py`, corpus

**Interfaces:**
- Produces: `frameworks.install(record: dict)`: when transformers is importable, wraps `Trainer.create_scheduler(num_training_steps, optimizer)` to record `(num_training_steps, "HF Trainer")`; when lightning is importable, wraps `lightning.pytorch.Trainer.__init__` to keep the trainer, read later as `(trainer.estimated_stepping_batches, "Lightning Trainer")` when finite. Import-light: nothing is imported that the script did not import (`sys.modules` check at install and a lazy import hook is not needed: install runs again at the first optimizer step).
- `describe(..., external: tuple[int, str] | None)`: used when the scheduler's own total is unknown and `--steps` is not given.
- Sandbox: a file opened for writing whose name ends in `.ckpt`, `.pt`, `.pth`, `.bin` or `.safetensors` and that is not already a `torch.save`/safetensors row is added to `saves` on close (`kind` by extension), so the round-trip check reads it (plan 2 minor M5).
- Taps: the training loader is the one whose batch came right before each optimizer step; other loaders (validation, built like the training one) no longer replace the training dataset or count toward epochs (plan 2 minor M2).

- [ ] **Step 1: Failing tests:** e2e (skip when the library is missing): `healthy_hf_trainer.py` quiet, `total_from == "HF Trainer"`, directory byte-identical (pre-existing `checkpoint-500/` from a previous run survives); `healthy_lightning.py` quiet, probe status not crashed, the `.ckpt` round-trip row matched, `total_from == "Lightning Trainer"`; unit: a validation loader of the same dataset class does not change `train_len`.
- [ ] **Step 2: Run; expected: fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Full suite and `pytest -m slow`; expected: pass.**
- [ ] **Step 5: Commit** `HF Trainer and Lightning: totals, checkpoints, and the training loader`.

### Task 4: Suppression

**Files:**
- Create: `src/goodnight/config.py`; Modify: `src/goodnight/cli.py`, `src/goodnight/report.py`, `src/goodnight/findings.py` (`to_dict` unchanged)
- Test: `tests/test_config.py`, `tests/test_report.py`

**Interfaces:**
- Produces: `load(start: Path) -> tuple[list[dict], Path | None]`: the first `goodnight.toml`, or `pyproject.toml` with a `[tool.goodnight]` table, from the script's folder upward, stopping after a folder that holds `.git`. Rules: `ignore = [{ id = "...", where = "...", reason = "..." }]`, `where` and `reason` optional. Bad TOML or a rule without `id`: goodnight error (exit 2) naming the file.
- Produces: `apply(findings, rules) -> (kept, silenced, refused)`: a rule matches a WARN or UNSEEN finding with that id whose `where` ends with the rule's `where` (path suffix on `/` boundaries, line optional); a rule naming a FAIL id never matches and is listed as refused.
- Report: `Report.silenced`, `Report.refused`; before the Checked line: `Silenced by {file}: {n} ({ids})` and, per refused rule, `{file} asks to silence {id}, a FAIL: goodnight does not silence facts`. JSON gains both lists.

- [ ] **Step 1: Failing tests:** `test_load_walks_up` (pyproject in the parent with a `.git` sibling found; one above the `.git` folder ignored); `test_apply` (suffix match `train.py:40` against `src/train.py:40`; `where` missing matches every location; FAIL rule refused); `test_report_silenced_lines`; bad TOML exits 2.
- [ ] **Step 2: Run; expected: fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Full suite; expected: pass.**
- [ ] **Step 5: Commit** `Silence a deliberate warning in pyproject.toml or goodnight.toml`.

### Task 5: `goodnight demo` and the deferred report fixes

**Files:**
- Create: `src/goodnight/demo/` (copies of `broken_clamp_grad`, `broken_lr_peak`, `broken_unbounded_exp`, `broken_step_gated`, `broken_leak_channel`, `broken_ckpt_mismatch`, each with a first-line docstring telling its real loss), `src/goodnight/demo/__init__.py` (`run() -> int`)
- Modify: `src/goodnight/cli.py`, `src/goodnight/checks.py`, `src/goodnight/session.py`, `src/goodnight/post.py`
- Test: `tests/test_demo.py` (slow), `tests/test_checks.py`

**Interfaces:**
- `goodnight demo`: copies each script to a temp folder, runs up to 4 at once with `--budget 2m`, CUDA hidden, prints for each: the loss line, then its report; ends `goodnight caught {n} of {n}` and exits 0, or names the missed one and exits 2.
- Deferred fixes: a probe's timeout message names the probe (plan 2 M1, plan 3 #9); `Input input` wording (M3); `_same_crash` matches by error type and where (M4); `post.leak` in float32 on MPS (M7); the 0.25x inconclusive hint does not suggest `--from-checkpoint` when it is in use; `run_length_unknown` is not added when the baseline crashed; UNSEEN `coverage_unavailable` when `sys.monitoring` tool ids are all taken.

- [ ] **Step 1: Failing tests** for each deferred fix (one assertion each, in the module's test file) and `test_demo_catches_all` (slow).
- [ ] **Step 2: Run; expected: fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Full suite and `pytest -m slow`; expected: pass.**
- [ ] **Step 5: Commit** `goodnight demo; probe-specific timeout messages and smaller report fixes`.

### Task 6: GPU checks

**Files:**
- Modify: `pyproject.toml` (marker `gpu`), `tests/conftest.py` (skip without CUDA)
- Test: `tests/test_gpu.py`

**Interfaces:** none new. Tests run only with `-m gpu` on a CUDA machine (the reference laptop); they confirm what the CPU corpus cannot: a real fp16 GradScaler that calibrates in its first steps gives no scaler finding; an fp16 transformer block with a causal mask gives no `fp16_near_limit`; a CUDA tensor list leak gives `memory_runs_out`; a snapshot branch with `Adam(capturable=True)` restores the LR tensor on its device.

- [ ] **Step 1: Write the four tests.** **Step 2:** run `pytest -m gpu`; a failure is a finding fixed in this task with its own RED test. **Step 3: Commit** `GPU checks for AMP, fp16 masks, CUDA memory and snapshots`.

### Task 7: Claude Code skill, README, packaging, release gate

**Files:**
- Create: `.claude-plugin/marketplace.json`, `.claude-plugin/plugin.json`, `skills/goodnight/SKILL.md`, `README.md`, `LICENSE` (MIT), `.github/workflows/test.yml` (CPU fast suite on 3.11 and 3.13)
- Modify: `pyproject.toml` (classifiers, urls, `--version`), `src/goodnight/cli.py`
- Test: `tests/test_package.py`

**Interfaces:**
- Skill (packaged like `kaelvalen/measure`): before any training run expected to take more than about ten minutes, run `goodnight <script> <args>`; fix every FAIL before launching; show the user every WARN and UNSEEN item; exit codes; `--steps`, `--from-checkpoint`, `--python`; never launch the long run on "Don't go to bed yet."
- README, in order: the story of the name; the one-line command and a real report (from `goodnight demo`, a GIF when `vhs` is available, else the text); the owner's losses table with what goodnight does, including the one it cannot; the four kinds of late failure; attachment levels; what it does not see; trainscope as the "after".
- `test_package.py`: the manifests parse and name the skill; SKILL.md frontmatter has `name` and `description`; `uv build` produces a wheel holding `goodnight/demo/*.py` and no `tests/`.

- [ ] **Step 1: Failing `test_package.py`.** **Step 2:** write the files. **Step 3:** release gate: fast suite, `pytest -m slow`, `pytest -m gpu` when CUDA is present, `goodnight demo`, a fresh venv with the built wheel runs `goodnight demo`, and NCAMGP with its own interpreter through `--python` auto-detection (no `PYTHONPATH`). **Step 4: Commit** `Claude Code skill, README, packaging`.

## File Structure

- `src/goodnight/interpreter.py` (new): which Python runs the probes, and whether it can.
- `src/goodnight/api.py` (new): `batch`, `check`, the probe hook object.
- `src/goodnight/frameworks.py` (new): HF Trainer and Lightning totals.
- `src/goodnight/config.py` (new): suppression rules.
- `src/goodnight/demo/` (new): the demo scripts and runner.
- `.claude-plugin/`, `skills/goodnight/SKILL.md`, `README.md`, `LICENSE`, `.github/workflows/test.yml` (new).
