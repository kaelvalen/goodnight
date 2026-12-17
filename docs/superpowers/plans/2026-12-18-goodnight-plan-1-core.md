# goodnight Plan 1: core (probe runtime, sandbox, baseline facts, report) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `goodnight train.py args` runs the unmodified script in a sandboxed probe subprocess for N optimizer steps and reports the facts a baseline can prove (crash, non-finite values, parameters that never get a gradient), with the verdict line and exit code.

**Architecture:** The parent process (`cli` -> `session`) snapshots the user's directories, launches `python -m goodnight.runner spec.json` as a subprocess, waits with a timeout, reads the result JSON, turns it into findings (`checks`), checks that no pre-existing file changed, and renders the report. The runner installs the sandbox (write redirection, delete protection, upload blocking) and the instruments (global optimizer step hooks, loss capture, root-module discovery), then runs the script with `runpy` until a `BaseException` subclass stops it.

**Tech Stack:** Python >= 3.10, torch >= 2.1 (dev machine: torch 2.11, Python 3.13, uv), pytest.

**Spec:** `docs/superpowers/specs/2026-12-18-goodnight-design.md`

## Roadmap (this plan is 1 of 4)

1. **Core** (this plan): runtime, sandbox, baseline facts, report, CLI.
2. **Checks**: NaN origin and clamp lines (`TorchFunctionMode`, eager probe under compile), short epoch + checkpoint round trip, overfit one batch, data tail, constant inputs, leak, train vs eval, initial loss, loader bottleneck, `thresholds.py` with calibration evidence.
3. **Late failures**: LR margin by replay branches (snapshot fallback), memory/disk/GradScaler slopes and forecasts, step-gated UNSEEN lines via coverage, budget scheduler, `--steps`, `--from-checkpoint`, ETA and work-at-risk.
4. **Reach and release**: `goodnight.batch` and `goodnight.check`, HF Trainer and Lightning, healthy and broken corpora as release gate, suppression config, `goodnight demo`, Claude Code skill and plugin manifest, README with the story of the name, GitHub repo (private until launch, created only after the owner confirms).

Each plan is written after the previous one lands, from the real code.

## Global Constraints

- Only runtime dependency: `torch>=2.1`. No C extension.
- `requires-python = ">=3.10"`.
- Package and console script name: `goodnight`. License MIT.
- No file that existed before goodnight started may be modified or deleted by a probe.
- FAIL only for facts. Exit codes: 0 no FAIL, 1 any FAIL, 2 goodnight itself failed.
- Verdict lines, exact: `Safe to sleep.` / `Don't go to bed yet.` / `goodnight could not check this run.`
- `WANDB_MODE=disabled` in every probe.
- Commit messages carry no AI attribution (owner's global rule).
- Every test runs on CPU (`CUDA_VISIBLE_DEVICES=""` in the test helper).

## Review Focus

1. DataLoader with `num_workers=2`: workers must not count steps or crash on the runner's hooks; healthy script passes. (Task 4)
2. Script that calls `os.chdir()` before saving with a relative path: the write is still redirected and the original tree is untouched. (Task 6)
3. Script arguments that look like goodnight's own flags (`goodnight s.py --budget 3`): everything after the script path reaches the script unchanged. (Task 6)
4. Script that imports a sibling module (`from model import Net`): works, because `sys.path[0]` is the script's directory. (Task 4)
5. Script that finishes before N steps (tiny dataset): status `finished`, its steps are still analyzed, no timeout. (Task 4)

## File Structure

```
pyproject.toml, LICENSE, .gitignore
src/goodnight/__init__.py     __version__ only (API arrives in plan 4)
src/goodnight/findings.py     Finding dataclass
src/goodnight/report.py       Report, verdict, exit code, text/md/json rendering
src/goodnight/sandbox.py      redirect policy, patches, side-effect log, tree snapshots
src/goodnight/instruments.py  StopProbe, step/loss hooks, root discovery, param names
src/goodnight/runner.py       subprocess entry: sandbox + instruments + runpy, writes result JSON
src/goodnight/launch.py       starts the runner, timeout, log capture
src/goodnight/checks.py       baseline result -> findings
src/goodnight/session.py      Target, run_session: backstop + probe + checks -> Report
src/goodnight/cli.py          argument parsing, prints report, returns exit code
tests/conftest.py             run_goodnight helper, copies a script into tmp_path
tests/scripts/*.py            tiny CPU training scripts used by the tests
tests/fakes/huggingface_hub/  fake package whose upload writes a marker file
tests/test_*.py
```

---

### Task 1: Project skeleton, findings, report

**Files:**
- Create: `pyproject.toml`, `LICENSE`, `.gitignore`, `src/goodnight/__init__.py`, `src/goodnight/findings.py`, `src/goodnight/report.py`
- Test: `tests/test_report.py`

**Interfaces:**
- Produces:
  - `Finding(level: Literal["FAIL","WARN","UNSEEN"], id: str, title: str, evidence: tuple[str, ...] = (), where: str | None = None)`, frozen dataclass, `to_dict() -> dict`
  - `Report(target: str, findings: list[Finding], protected: dict[str, int], goodnight_error: str | None = None)`; `protected` keys: `redirected`, `skipped_deletes`, `blocked_uploads`
  - `verdict(r: Report) -> str`, `exit_code(r: Report) -> int`, `render_text(r: Report) -> str`, `write_files(r: Report, directory: Path) -> tuple[Path, Path]` (writes `goodnight-report.md`, `goodnight-report.json`)

- [ ] **Step 1:** `git init` in `~/goodnight` (the spec already lives there). `pyproject.toml`: hatchling build, `name = "goodnight"`, `version = "0.1.0"`, `requires-python = ">=3.10"`, `dependencies = ["torch>=2.1"]`, `[project.scripts] goodnight = "goodnight.cli:main"`, dev group `pytest`. `.gitignore`: `.venv/`, `__pycache__/`, `goodnight-report.*`. MIT `LICENSE` with holder "Kael Valen". Run `uv sync`; expected: torch resolves (it is in the uv cache from weightsmith).

- [ ] **Step 2: Write the failing tests** in `tests/test_report.py`

```python
def test_verdict_and_exit_code():
    fail = Finding("FAIL", "crash", "The script crashed: KeyError: 'x'", where="train.py:42")
    unseen = Finding("UNSEEN", "probe_timeout", "Baseline did not reach 50 steps in 480s")
    assert verdict(Report("t.py", [unseen], {})) == "Safe to sleep."
    assert exit_code(Report("t.py", [unseen], {})) == 0
    assert verdict(Report("t.py", [fail, unseen], {})) == "Don't go to bed yet."
    assert exit_code(Report("t.py", [fail], {})) == 1
    broken = Report("t.py", [fail], {}, goodnight_error="ckpt/latest.pt changed during a probe")
    assert verdict(broken) == "goodnight could not check this run."
    assert exit_code(broken) == 2

def test_render_text_orders_sections_and_ends_with_verdict():
    r = Report("t.py", [Finding("UNSEEN", "a", "seen nothing"), Finding("FAIL", "b", "bad", ("step 3",), "t.py:9")],
               {"redirected": 2, "skipped_deletes": 1, "blocked_uploads": 0})
    text = render_text(r)
    assert text.index("FAIL") < text.index("UNSEEN")
    assert "t.py:9" in text and "step 3" in text
    assert "2 writes redirected, 1 delete skipped" in text
    assert text.rstrip().endswith("Don't go to bed yet.")

def test_write_files(tmp_path):
    md, js = write_files(Report("t.py", [Finding("FAIL", "b", "bad")], {}), tmp_path)
    assert json.loads(js.read_text())["verdict"] == "Don't go to bed yet."
    assert "bad" in md.read_text()
```

- [ ] **Step 3:** Run `uv run pytest tests/test_report.py -v`; expected: FAIL (import errors).
- [ ] **Step 4:** Implement `findings.py` and `report.py`. Sections in the order FAIL, WARN, UNSEEN, each finding as `title`, then `where` and evidence indented; a protection line `goodnight protected your files: N writes redirected, M delete(s) skipped` only when a count is non-zero; the verdict is the last line. JSON holds `target`, `verdict`, `exit_code`, `findings`, `protected`, `goodnight_error`.
- [ ] **Step 5:** Run the tests; expected: PASS.
- [ ] **Step 6:** Commit: `git add -A && git commit -m "Skeleton, findings and report rendering"`

### Task 2: Sandbox

**Files:**
- Create: `src/goodnight/sandbox.py`
- Test: `tests/test_sandbox.py`

**Interfaces:**
- Produces:
  - `Policy(tmpdir: Path, session_start_ns: int, exempt: tuple[Path, ...])`
  - `default_exempt() -> tuple[Path, ...]`: `tempfile.gettempdir()`, `$XDG_CACHE_HOME` or `~/.cache`, and `$HF_HOME`, `$TORCH_HOME`, `$TRITON_CACHE_DIR` when set (caches stay writable so probes do not re-download or re-compile)
  - `redirect_path(path, policy) -> Path | None`: `None` means write in place (under `tmpdir` or an exempt root); otherwise `tmpdir / "redirect" / <absolute path without its anchor>`
  - `is_protected(path, policy) -> bool`: exists, outside tmpdir and exempt roots, `st_mtime_ns < session_start_ns`
  - `SideEffectLog` dataclass: `redirected: dict[str, str]`, `skipped: list[str]`, `blocked: list[str]`, `watched: dict[str, dict[str, list[int]]]`
  - `class Blocked(Exception)`
  - `install(policy: Policy, log: SideEffectLog) -> None` (process-wide, called once by the runner)
  - `snapshot_tree(root: Path, exempt: tuple[Path, ...], limit: int = 200_000) -> dict[str, list[int]]` (path -> `[size, mtime_ns]`, skips `.git` and exempt roots)
  - `changed_files(before: dict, after: dict) -> list[str]` (modified or deleted, sorted)

- [ ] **Step 1: Write the failing tests** (policy and snapshot functions are pure; the patches are tested end to end in Task 6)

```python
def test_redirect_policy(tmp_path):
    p = Policy(tmp_path / "gn", time.time_ns(), (tmp_path / "cache",))
    assert redirect_path(tmp_path / "gn" / "x.pt", p) is None
    assert redirect_path(tmp_path / "cache" / "hub" / "m.bin", p) is None
    target = redirect_path(tmp_path / "run" / "ckpt.pt", p)
    assert target == tmp_path / "gn" / "redirect" / str(tmp_path / "run" / "ckpt.pt").lstrip("/")

def test_is_protected(tmp_path):
    old = tmp_path / "old.pt"; old.write_bytes(b"1")
    p = Policy(tmp_path / "gn", time.time_ns() + 1, ())
    assert is_protected(old, p)
    assert not is_protected(tmp_path / "missing.pt", p)

def test_snapshot_and_changed_files(tmp_path):
    (tmp_path / "a").write_text("1"); (tmp_path / "b").write_text("2"); (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "HEAD").write_text("x")
    before = snapshot_tree(tmp_path, ())
    assert str(tmp_path / ".git" / "HEAD") not in before
    (tmp_path / "a").write_text("changed"); (tmp_path / "b").unlink(); (tmp_path / "c").write_text("new")
    assert changed_files(before, snapshot_tree(tmp_path, ())) == [str(tmp_path / "a"), str(tmp_path / "b")]
```

- [ ] **Step 2:** Run `uv run pytest tests/test_sandbox.py -v`; expected: FAIL.
- [ ] **Step 3:** Implement the pure functions, then `install`. `install` patches, keeping the originals:
  - `builtins.open` and `io.open` (both, since `pathlib` calls `io.open`): a write mode (`w`, `a`, `x`, `+`) on a redirectable path opens the redirected path (parents created) and records it in `log.redirected`; for `a` and `+` modes on an existing file, the original is first copied to the redirected path so appends and read-modify-write see its content; a read of a path in `log.redirected` opens the redirected copy. Before the first redirect into a directory, store `snapshot_tree` of that original directory (non-recursive is enough: `limit` applies) in `log.watched`, so the session can diff it later.
  - `os.remove`, `os.unlink`, `os.rmdir`, `shutil.rmtree`: on a protected path, skip and append to `log.skipped`.
  - `os.rename`, `os.replace`: source resolved through `log.redirected`; destination redirected like a write; performed inside `tmpdir`. A protected source is never moved (skip and record).
  - `safetensors.torch.save_file` when importable (it writes from Rust, bypassing `open`): redirect its filename argument.
  - `huggingface_hub.HfApi.create_commit` when importable (every upload goes through it): append to `log.blocked` and raise `Blocked("upload to the Hugging Face Hub blocked during a goodnight probe")`.
  - One-line comment on the open patch: `# shortcut: os.path.exists etc. do not see redirected files; fine until a script branches on its own checkpoint existing (plan 2 short-epoch tests will show it)`.
- [ ] **Step 4:** Run the tests; expected: PASS.
- [ ] **Step 5:** Commit: `git commit -am "Sandbox: redirect writes, protect old files, block uploads, tree snapshots"` (with `git add` of the new files).

### Task 3: Instruments

**Files:**
- Create: `src/goodnight/instruments.py`
- Test: `tests/test_instruments.py`

**Interfaces:**
- Produces:
  - `class StopProbe(BaseException)`
  - `Recorder(max_steps: int)`, context manager (`__enter__` installs, `__exit__` removes every hook and patch); attributes `steps: list[dict]`, `param_names: dict[int, str]`
  - Each step record: `{"i": int, "opt": int, "t": float, "loss": float | None, "grads": {name: [norm, zero_frac]}, "none_grads": [name], "nonfinite": [name], "mem": int | None}`; `t` is seconds since `Recorder` entered; `opt` is the index of the optimizer in order of first step
  - `name_params(roots: list[torch.nn.Module], params: list[torch.Tensor]) -> dict[int, str]`

- [ ] **Step 1: Write the failing tests**

```python
def test_records_steps_and_stops():
    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 2))
    unused = torch.nn.Linear(4, 4)
    opt = torch.optim.SGD([*model.parameters(), *unused.parameters()], lr=0.1)
    with Recorder(max_steps=3) as rec, pytest.raises(StopProbe):
        for _ in range(10):
            opt.zero_grad(); loss = model(torch.randn(8, 4)).pow(2).mean(); loss.backward(); opt.step()
    assert len(rec.steps) == 3
    first = rec.steps[0]
    assert first["loss"] is not None and "0.weight" in first["grads"]
    assert any(n.startswith("param[") for n in first["none_grads"])  # unused is no root, so named by index

def test_hooks_removed_after_exit():
    model = torch.nn.Linear(2, 1); opt = torch.optim.SGD(model.parameters(), lr=0.1)
    with Recorder(max_steps=100): pass
    for _ in range(3):
        model(torch.randn(2, 2)).sum().backward(); opt.step()   # no StopProbe, no recording

def test_names_two_roots_and_tied_weight():
    enc, dec = torch.nn.Linear(3, 3), torch.nn.Linear(3, 3)
    dec.weight = enc.weight
    names = name_params([enc, dec], [enc.weight, enc.bias, dec.bias])
    assert names[id(enc.weight)] == "Linear.weight"   # one name for the tied tensor
    assert names[id(dec.bias)] != names[id(enc.bias)]  # two roots of the same class still get distinct names
```

- [ ] **Step 2:** Run `uv run pytest tests/test_instruments.py -v`; expected: FAIL.
- [ ] **Step 3:** Implement. Hooks: `torch.optim.optimizer.register_optimizer_step_pre_hook` (read grads of that optimizer's params with `requires_grad`: `None` -> `none_grads`; else `norm` and `zero_frac` as floats, non-finite norm -> `nonfinite`) and `register_optimizer_step_post_hook` (append the record; raise `StopProbe` when `len(steps) >= max_steps`). Loss: wrap `torch.Tensor.backward` and `torch.autograd.backward`, store `float(t.detach())` of a one-element tensor as the pending loss for the next record. Roots: `torch.nn.modules.module.register_module_forward_pre_hook` / `register_module_forward_hook` with a depth counter; a module entered at depth 0 is a root (kept in call order, deduplicated). `name_params`: one root -> plain `named_parameters()` names; several roots -> prefix `ClassName.` and, when two roots share a class, `ClassName#2.`; tensors in no root -> `param[i] (shape)` with `i` the position in the optimizer. `mem`: `torch.cuda.memory_allocated()` when CUDA is initialized, else `None`.
- [ ] **Step 4:** Run the tests; expected: PASS.
- [ ] **Step 5:** Commit: `git add -A && git commit -m "Instruments: step and loss hooks, root modules, parameter names"`

### Task 4: Runner and launcher

**Files:**
- Create: `src/goodnight/runner.py`, `src/goodnight/launch.py`, `tests/conftest.py`, `tests/scripts/healthy_loop.py`, `tests/scripts/crash_at_step3.py`, `tests/scripts/swallows_exceptions.py`, `tests/scripts/sibling_import/train.py`, `tests/scripts/sibling_import/model.py`, `tests/scripts/short_dataset.py`, `tests/scripts/workers.py`
- Test: `tests/test_runner.py`

**Interfaces:**
- Consumes: `Recorder`, `StopProbe` (Task 3); `Policy`, `SideEffectLog`, `install`, `Blocked` (Task 2)
- Produces:
  - Spec (JSON file): `{"target": {"script": str | None, "module": str | None, "args": [str], "cwd": str}, "probe": "baseline", "steps": int, "tmpdir": str, "session_start_ns": int, "result": str}`
  - Result (JSON file): `{"probe": str, "status": "done" | "finished" | "crashed" | "timeout", "startup_s": float | None, "wall_s": float, "steps": [step record], "error": {"type": str, "message": str, "where": str | None, "tail": str} | None, "side_effects": {"redirected": {...}, "skipped": [...], "blocked": [...], "watched": {...}}}`
  - `goodnight.runner.main(argv: list[str]) -> int` (`python -m goodnight.runner SPEC`)
  - `launch.run_probe(spec: dict, timeout_s: float) -> dict` (writes the spec into `tmpdir`, runs the runner with `sys.executable`, cwd and `env = os.environ | {"WANDB_MODE": "disabled", "GOODNIGHT_PROBE": spec["probe"]}`, stdout and stderr to `tmpdir/<probe>.log`; on timeout kills it and returns `{"probe": ..., "status": "timeout", "steps": [], ...}`)
  - `tests/conftest.py`: fixture `script(name) -> Path` copying `tests/scripts/<name>` (with its directory, for `sibling_import/`) into `tmp_path`; helper `spec_for(script: Path, tmp_path: Path, steps: int = 50) -> dict` building a baseline spec with a fresh `tmpdir` under `tmp_path`; helper `run_goodnight(*args, cwd) -> (CompletedProcess, dict | None)` running `python -m goodnight.cli` with `CUDA_VISIBLE_DEVICES=""` and returning the parsed `goodnight-report.json` (used from Task 6)

- [ ] **Step 1:** Write the test scripts. Each is a plain `if __name__ == "__main__":` training loop on random tensors with a 2-layer MLP, SGD, at least 200 steps, under 2 s on CPU per 50 steps. `crash_at_step3.py` raises `KeyError('lr_scale')` in its own code at step 3. `swallows_exceptions.py` wraps the loop in `try/except Exception: pass`. `sibling_import/train.py` does `from model import Net`. `short_dataset.py` stops after 10 steps by itself. `workers.py` uses a `DataLoader` over a `TensorDataset` with `num_workers=2`.
- [ ] **Step 2: Write the failing tests** (each builds a spec with `steps=50` and a fresh `tmpdir` and calls `run_probe(spec, timeout_s=120)`)

```python
def test_healthy_runs_50_steps(script, tmp_path):
    r = run_probe(spec_for(script("healthy_loop.py"), tmp_path), 120)
    assert r["status"] == "done" and len(r["steps"]) == 50 and r["startup_s"] > 0

def test_crash_points_at_user_line(script, tmp_path):
    r = run_probe(spec_for(script("crash_at_step3.py"), tmp_path), 120)
    assert r["status"] == "crashed" and r["error"]["type"] == "KeyError"
    assert r["error"]["where"].startswith("crash_at_step3.py:") and len(r["steps"]) == 3

def test_except_exception_does_not_swallow_stop(script, tmp_path):
    assert run_probe(spec_for(script("swallows_exceptions.py"), tmp_path), 120)["status"] == "done"

def test_sibling_import(script, tmp_path):
    assert run_probe(spec_for(script("sibling_import/train.py"), tmp_path), 120)["status"] == "done"

def test_finishes_before_n_steps(script, tmp_path):
    r = run_probe(spec_for(script("short_dataset.py"), tmp_path), 120)
    assert r["status"] == "finished" and len(r["steps"]) == 10

def test_dataloader_workers(script, tmp_path):
    r = run_probe(spec_for(script("workers.py"), tmp_path), 120)
    assert r["status"] == "done" and len(r["steps"]) == 50

def test_timeout(script, tmp_path):
    r = run_probe(spec_for(script("healthy_loop.py"), tmp_path, steps=10_000_000), 3)
    assert r["status"] == "timeout"
```

- [ ] **Step 3:** Run `uv run pytest tests/test_runner.py -v`; expected: FAIL.
- [ ] **Step 4:** Implement `runner.main`: read spec; build `Policy(tmpdir, session_start_ns, default_exempt())` and `install` it; set `sys.argv = [script, *args]` and `sys.path[0]` to the script's directory (or `runpy.run_module(module, run_name="__main__", alter_sys=True)` for `-m`); enter `Recorder(steps)`; `runpy.run_path(script, run_name="__main__")`. Outcome: `StopProbe` -> `done`; normal end or `SystemExit` -> `finished`; any other exception -> `crashed`, with `where` = `relpath:line` of the last traceback frame whose file is under the target's cwd or script directory and not under `site-packages`, `tail` = last 20 lines of the formatted traceback. `startup_s` = time from runner start to the first recorded step. Write the result with the original `open` saved before `install`, in `finally`, so a crash still leaves a result. Return 0 always (the parent reads the status).
- [ ] **Step 5:** Run the tests; expected: PASS.
- [ ] **Step 6:** Commit: `git add -A && git commit -m "Probe runner and launcher"`

### Task 5: Baseline checks

**Files:**
- Create: `src/goodnight/checks.py`
- Test: `tests/test_checks.py`

**Interfaces:**
- Consumes: result dict (Task 4), `Finding` (Task 1)
- Produces: `analyze_baseline(result: dict) -> list[Finding]`; finding ids `crash`, `nonfinite`, `dead_param` (FAIL), `upload_blocked`, `probe_timeout`, `no_steps` (UNSEEN)

- [ ] **Step 1: Write the failing tests** with hand-built result dicts. Test-file helpers: `step(i, loss, grads=None, none=(), nonfinite=(), opt=0) -> dict` (a step record as in Task 4), `result(status, steps, error=None) -> dict`, `err(type, message, where) -> dict`.

```python
def test_dead_param_needs_three_records_of_its_optimizer():
    steps = [step(i, 1.0, grads={"a": [1.0, 0.0], "head.weight": [0.0, 1.0]}) for i in range(3)]
    [f] = analyze_baseline(result("done", steps))
    assert (f.level, f.id) == ("FAIL", "dead_param") and "head.weight" in "".join(f.evidence)
    assert analyze_baseline(result("done", steps[:2])) == []

def test_dead_param_is_per_optimizer():   # GAN: G's params are absent from D's records, not dead
    g = [step(i, 1.0, grads={"g.w": [1.0, 0.0]}, opt=0) for i in range(0, 6, 2)]
    d = [step(i, 1.0, grads={"d.w": [1.0, 0.0]}, opt=1) for i in range(1, 6, 2)]
    assert analyze_baseline(result("done", sorted(g + d, key=lambda s: s["i"]))) == []

def test_none_grad_every_step_is_dead():
    steps = [step(i, 1.0, grads={"a": [1.0, 0.0]}, none=("enc.weight",)) for i in range(3)]
    assert analyze_baseline(result("done", steps))[0].id == "dead_param"

def test_first_nonfinite_is_reported_once():
    steps = [step(0, 1.0), step(1, float("nan")), step(2, float("nan"))]
    [f] = analyze_baseline(result("done", steps))
    assert f.id == "nonfinite" and "step 1" in f.title

def test_crash_blocked_timeout_and_no_steps():
    assert analyze_baseline(result("crashed", [], error=err("KeyError", "'x'", "t.py:4")))[0].where == "t.py:4"
    assert analyze_baseline(result("crashed", [], error=err("Blocked", "upload ...", None)))[0].id == "upload_blocked"
    assert analyze_baseline(result("timeout", []))[0].id == "probe_timeout"
    assert analyze_baseline(result("finished", []))[0].id == "no_steps"
```

- [ ] **Step 2:** Run `uv run pytest tests/test_checks.py -v`; expected: FAIL.
- [ ] **Step 3:** Implement `analyze_baseline`. Rules: crashed with type `Blocked` -> UNSEEN `upload_blocked` ("The script uploads to the Hugging Face Hub; goodnight blocked it, so the code after the upload was not tested"); other crash -> FAIL `crash` (`The script crashed: {type}: {message}`, `where`, evidence = tail); timeout -> UNSEEN `probe_timeout`; zero steps and not crashed -> UNSEEN `no_steps` ("goodnight saw no optimizer step; nothing was checked"). Non-finite: the first step whose loss is non-finite or whose `nonfinite` is non-empty -> one FAIL `nonfinite` titled with that step number and naming the parameters. Dead: per optimizer index, parameters that are in `none_grads` or have `zero_frac == 1.0` in every record of that optimizer, when that optimizer has >= 3 records -> one FAIL `dead_param` listing them. Steps recorded before a crash are still analyzed.
- [ ] **Step 4:** Run the tests; expected: PASS.
- [ ] **Step 5:** Commit: `git add -A && git commit -m "Baseline checks: crash, non-finite, dead parameters"`

### Task 6: Session and CLI, end to end

**Files:**
- Create: `src/goodnight/session.py`, `src/goodnight/cli.py`, `tests/scripts/dead_head.py`, `tests/scripts/detached_encoder.py`, `tests/scripts/nan_loss.py`, `tests/scripts/overwrite_ckpt.py`, `tests/scripts/raw_os_write.py`, `tests/scripts/hub_upload.py`, `tests/scripts/chdir_save.py`, `tests/scripts/echo_args.py`, `tests/scripts/no_optimizer.py`, `tests/fakes/huggingface_hub/__init__.py`
- Test: `tests/test_e2e.py`

**Interfaces:**
- Consumes: everything above
- Produces:
  - `Target(script: Path | None, module: str | None, args: list[str], cwd: Path)`
  - `run_session(target: Target, budget_s: float, steps: int = 50) -> Report`
  - `cli.main(argv: list[str] | None = None) -> int`: `goodnight [--budget 8m] [--report-dir DIR] (SCRIPT | -m MODULE) [ARGS...]`; parsing stops at the script path or module name, everything after it goes to the script untouched; budget accepts `90s`, `8m`, `1h`; prints `render_text`, writes the report files (default: the script's directory), returns `exit_code`

- [ ] **Step 1:** Write the test scripts. `dead_head.py`: a head `nn.Linear` in the optimizer, never used in forward. `detached_encoder.py`: `enc(x).detach()` before the decoder. `nan_loss.py`: loss becomes `log(0)` at step 5. `overwrite_ckpt.py`: every 10 steps `torch.save` to `ckpt/latest.pt`, writes `ckpt/tmp.pt` then `os.replace` onto `ckpt/latest.pt`, deletes `ckpt/old.pt`, appends to `train.log`. `raw_os_write.py`: writes into the pre-existing `notes.txt` with `os.open`/`os.write` (a hole the sandbox does not cover). `hub_upload.py`: calls `huggingface_hub.HfApi().create_commit(...)` at step 5. The fake `huggingface_hub` has `HfApi.create_commit` writing `UPLOADED` into the cwd. `chdir_save.py`: `os.chdir("out")` then `torch.save` to `model.pt` relative. `echo_args.py`: asserts `sys.argv[1:] == ["--budget", "3", "--lr", "1e-3"]`, then trains. `no_optimizer.py`: runs forward passes only and exits.
- [ ] **Step 2: Write the failing tests**

```python
def test_healthy_is_safe(script):
    proc, rep = run_goodnight(str(script("healthy_loop.py")))
    assert proc.returncode == 0 and rep["verdict"] == "Safe to sleep."
    assert proc.stdout.rstrip().endswith("Safe to sleep.")

@pytest.mark.parametrize("name,fid,needle", [
    ("dead_head.py", "dead_param", "head.weight"),
    ("detached_encoder.py", "dead_param", "enc."),
    ("nan_loss.py", "nonfinite", "step 5"),
    ("crash_at_step3.py", "crash", "crash_at_step3.py:"),
])
def test_failures(script, name, fid, needle):
    proc, rep = run_goodnight(str(script(name)))
    assert proc.returncode == 1 and rep["verdict"] == "Don't go to bed yet."
    f = next(f for f in rep["findings"] if f["id"] == fid)
    assert needle in json.dumps(f)

def test_old_files_byte_identical(script):
    s = script("overwrite_ckpt.py"); d = s.parent
    (d / "ckpt").mkdir(); (d / "ckpt/latest.pt").write_bytes(b"real run"); (d / "ckpt/old.pt").write_bytes(b"old")
    (d / "train.log").write_text("yesterday\n")
    before = {p: p.read_bytes() for p in d.rglob("*") if p.is_file()}
    proc, rep = run_goodnight(str(s))
    assert proc.returncode == 0
    assert {p: p.read_bytes() for p in before} == before
    assert rep["protected"]["redirected"] >= 1 and rep["protected"]["skipped_deletes"] == 1

def test_chdir_relative_save(script):
    s = script("chdir_save.py"); (s.parent / "out").mkdir(); (s.parent / "out/model.pt").write_bytes(b"keep")
    proc, _ = run_goodnight(str(s))
    assert proc.returncode == 0 and (s.parent / "out/model.pt").read_bytes() == b"keep"

def test_backstop_catches_a_hole(script):
    s = script("raw_os_write.py"); (s.parent / "notes.txt").write_text("mine")
    proc, rep = run_goodnight(str(s))
    assert proc.returncode == 2 and "notes.txt" in rep["goodnight_error"]

def test_hub_upload_blocked(script, fakes_on_path):
    proc, rep = run_goodnight(str(script("hub_upload.py")))
    assert not (script("hub_upload.py").parent / "UPLOADED").exists()
    assert any(f["id"] == "upload_blocked" for f in rep["findings"]) and proc.returncode == 0

def test_script_args_untouched(script):
    proc, _ = run_goodnight(str(script("echo_args.py")), "--budget", "3", "--lr", "1e-3")
    assert proc.returncode == 0

def test_nothing_checked_is_not_safe(script):   # anti-goal: no false comfort
    proc, rep = run_goodnight(str(script("no_optimizer.py")))
    assert proc.returncode == 2 and rep["verdict"] == "goodnight could not check this run."

def test_parse_budget():
    assert [parse_budget(s) for s in ("90s", "8m", "1h")] == [90, 480, 3600]
```

- [ ] **Step 3:** Run `uv run pytest tests/test_e2e.py -v`; expected: FAIL.
- [ ] **Step 4:** Implement `run_session`: `session_start_ns = time.time_ns()`; `tmpdir = tempfile.mkdtemp(prefix="goodnight-")`; `before = snapshot_tree` of the script's directory and of the cwd (deduplicated); `run_probe(baseline spec, timeout_s=budget_s)`; findings from `analyze_baseline`; if the result has no steps and did not crash (no optimizer step seen, or the budget ran out during startup), `goodnight_error = "goodnight saw no optimizer step, so nothing was checked."`; after the probe, diff `before` against a fresh snapshot, and each directory in the result's `side_effects.watched` against its stored snapshot with `changed_files`; any change -> `goodnight_error = "goodnight changed files it promised not to touch: <paths>"`; counts into `protected`; remove `tmpdir`. Implement `cli.main` and `parse_budget(text: str) -> int`. Register `fakes_on_path` in `conftest.py` (prepends `tests/fakes` to `PYTHONPATH` for the subprocess).
- [ ] **Step 5:** Run the whole suite: `uv run pytest -v`; expected: all PASS.
- [ ] **Step 6:** Try it by hand on a real script: `uv run goodnight ~/NCAMGP/src/train.py <its usual args>`. Read the report. Expected: no FAIL that is not a real bug; `git status` in `~/NCAMGP` shows nothing new from goodnight. Note what you see in the commit message body.
- [ ] **Step 7:** Commit: `git add -A && git commit -m "Session and CLI: end to end baseline with backstop"`
