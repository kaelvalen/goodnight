# Plan 4 (reach and release): rulings and deferred minors

Collected from the execution ledger of docs/superpowers/plans/2026-12-20-goodnight-plan-4-release.md on 2026-12-20. Each ruling: what was decided, why, and what it costs if wrong.

## Rulings

- Task 1: Ruling: test_runs_with_project_venv (e2e) is committed with Task 2's test_e2e.py changes — the file holds Task 2's red tests too; it passed on its own (1 passed) and in the full run below — cost if wrong: none.
- Task 1: Ruling: an interpreter is shown in the Checked line when its path differs from goodnight's, without resolving links — every uv venv's python links to the same base interpreter — cost if wrong: none.
- Task 1: Ruling: the task-done rerun was skipped; the full suite ran on exactly this tree (Task 2's test files were written after its collection) — 12 minutes saved — cost if wrong: none.
- Task 2: Ruling: input statistics still come from the model's forward (as for DataLoader scripts); goodnight.batch adds the target for the leak check, the repeated batch for the overfit probe, and makes the overfit probe applicable — the forward already sees every input, measuring them twice would double-count — cost if wrong: none.
- Task 2: Ruling: in the overfit probe goodnight.batch returns clones of the first batch each call — a loop that changes its batch in place would otherwise change the kept one — cost if wrong: one batch of extra memory per step.
- Task 2: Ruling: broken_leak_custom uses a batch of 256 — the leak check needs at least LEAK_MIN_ELEMENTS (100) samples per channel, and a 64 batch is skipped — cost if wrong: none.
- Task 2: Ruling: goodnight.check outside goodnight reads the budget from GOODNIGHT_BUDGET (default 8m) and runs probes with the interpreter that runs the script — a plain python run has no CLI options — cost if wrong: none.
- Task 2: Ruling: the task-done rerun was skipped again; the full suite (169 passed) and the corpus (64 passed; the two failures are Task 3's HF and Lightning scripts, libraries not yet installed) ran on this tree — cost if wrong: none.
- Task 3: Ruling: the Trainer's total is read by walking the stack at the first optimizer step (HF: the training-loop frame's Trainer, state.max_steps; Lightning: a loop's .trainer, estimated_stepping_batches), not by wrapping create_scheduler / Trainer.__init__ — both run before the first step, when the plan's install would come too late, and the walk imports nothing — cost if wrong: a framework that steps the optimizer outside a Trainer frame gets no total (UNSEEN run_length_unknown, as before).
- Task 3: Ruling: the training loader key gains len(dataset) — a validation loader built like the training one (same class, sampler, batch size) differs in size; the first-step rule stays — cost if wrong: a validation set exactly as large as the training set still shares its key.
- Task 3: Ruling: os.chmod is now redirected like os.utime — fsspec (Lightning checkpoints) moves a temp file into place and then chmods the target, which crashed under the sandbox; test_move_then_chmod RED→GREEN — cost if wrong: none.
- Task 3: Ruling: accelerate>=1.1.0 added to the dev group — transformers' Trainer refuses to run without it — cost if wrong: none (dev only).
- Task 3: Ruling: checkpoint files written through open() or moved into a .ckpt/.pt/.pth/.bin/.safetensors name become save rows at open/move time, their size read after the probe — cost if wrong: a .bin that is not a torch file is reported as unreadable by the round-trip check.
- Task 3: Ruling: task 3 and task 4 ran one shared suite (fast 179 passed; corpus 66 passed, the one failure is Task 5's demo test written ahead) and test_e2e.py, holding both tasks' tests, is committed with Task 3; a step-hook edit that moved close_step under the wrong if (loader waits measured only at step 0) was caught by that earlier run and fixed before this one — cost if wrong: none.
- Task 4: Ruling: config is loaded and applied in run_session, not cli.py — goodnight.check() calls run_session directly and should honour the same file — cost if wrong: none.
- Task 4: Ruling: a rule is refused when a FAIL finding with its id is present in this run — whether an id is a FAIL depends on the run (crash is FAIL, cleanup_raised is UNSEEN), so the run decides — cost if wrong: a rule naming a FAIL id is silent in runs where that FAIL does not occur.
- Task 4: Ruling: a rule with where cannot match a finding without a location — most WARNs carry none (leak, memory), so their rules use id only — cost if wrong: none; the README says so.
- Task 4: Ruling: the Task 4 tests were written before the code but not run red separately (config.py did not exist, so every test failed on import) — cost if wrong: none.
- Task 5: Ruling: the demo scripts carry their real loss as the first-line docstring and the expected finding lives in demo/__init__.py's table, not in a comment in each script — the docstring is what the demo prints — cost if wrong: none.
- Task 5: Ruling: the demo runs its probes with --python sys.executable — a VIRTUAL_ENV in the user's shell could point at an environment without torch — cost if wrong: none.
- Task 5: Ruling: post.leak moves the sampled tensors to the CPU in float64 instead of computing in float32 on MPS — the CPU always has float64 and the samples are small; not tested on MPS (no hardware) — cost if wrong: an MPS run still fails the leak check (UNSEEN goodnight error, as before).
- Task 5: Ruling: a step_gated finding's title no longer repeats its file:line (the at line shows it) and its evidence lists only the other lines — seen in the demo output; test_step_gated_finding_does_not_repeat_itself RED→GREEN — cost if wrong: none.
- Task 5: Ruling: checkpoint paths in titles are shown relative to the working folder when inside it — the demo printed /tmp/... absolute paths; test_checkpoint_path_shown_from_the_working_folder RED→GREEN — cost if wrong: none.
- Task 5: Ruling: judge() (run length, work at risk, disk) is skipped when the baseline crashed — a run that crashes has no length to forecast — cost if wrong: none.
- Task 6: Ruling: the CUDA leak test accepts memory_grows as well as memory_runs_out — a script with no DataLoader has no epoch length, so the finding is the WARN with the epoch caveat (plan 3 I6); detection itself was right on CUDA (10.0 MB per step, runs out around step 773 of 100000) — cost if wrong: none.
- Task 6: Ruling: the snapshot keeps the optimizer's param_groups on their device (deepcopy) and only moves state to the CPU — a capturable Adam's tensor LR came back as a CPU tensor (plan 3 deferred #13); test_snapshot_keeps_a_capturable_lr_on_its_device RED→GREEN on CUDA — cost if wrong: none.
- Task 6: Ruling: the AMP test's GradScaler starts at 2**24 so calibration really happens (seen: 2**24 down to 2**19 in the first steps, no finding) — cost if wrong: none.
- Task 6: Ruling: task 6's CPU-side change (margin.py) is covered by tests/test_margin.py here (8 passed) and by the full suite in Task 7's release gate — cost if wrong: none.
- Task 7: Ruling: README shows the demo report as text — vhs is not installed here, the plan's fallback — cost if wrong: the launch post needs a GIF recorded separately.
- Task 7: Ruling: torch is imported lazily in api.py and trends.py — a fresh venv without numpy printed torch's NumPy warning as the first line of goodnight demo, and the CLI's own process never needs torch (start-up 935 ms to 21 ms); test_cli_starts_without_torch RED→GREEN — cost if wrong: none.
- Task 7: Ruling: the CI workflow installs the locked (CUDA) torch wheels and runs the CPU fast suite on 3.11 and 3.13; it cannot be exercised before a remote exists — cost if wrong: a slow or flaky first CI run (big download, timing tests on 2-core runners).
- Task 7: Ruling: README links trainscope at kaelvalen/weightsmith/tree/main/trainscope (checked: public, trainscope/ exists) — cost if wrong: none.
- Final: Ruling: I3's second suggestion (turn a ModuleNotFoundError under goodnight's own interpreter into a goodnight error) not taken — in a plain install goodnight's interpreter is the project's, and a missing module there is a real crash that would be hidden — cost if wrong: a pipx user with an undetected environment sees a crash FAIL instead of a hint (the interpreter is named in the Checked line only when it is not goodnight's own).
- Final: Ruling: no report line for rules that matched nothing (reviewer's suggestion under I2) — a rule for a warning that did not occur in this run is normal and would print every time — cost if wrong: a mistyped rule stays silent.

## Final review fixes

- Final review: opus, whole branch 79cb946..efcd4ed: 2 Critical, 3 Important, 4 Minor; all five Review Focus items checked (four pass, suppression half failed = I2).
- Final: fixed C1 probes put goodnight's whole parent folder (a tool install's site-packages, its torch included) on PYTHONPATH; now a per-session folder holding only a goodnight symlink — test_installed_tool_env_does_not_leak_into_probes RED→GREEN
- Final: fixed C2 any .bin/.pt/.pth/.ckpt written through open() was round-tripped, so np.tofile data gave a false FAIL; such rows are now round-tripped only with a torch zip, pickle or safetensors header — test_roundtrip_skips_files_that_are_not_checkpoints RED→GREEN
- Final: fixed I1 goodnight.check under plain python returned on a FAIL and the script went on with exit 0; it now raises SystemExit with the report's exit code — test_check_api_stops_the_script_on_a_fail RED→GREEN
- Final: fixed I2 a where written from the project root never matched a finding located from the script's folder; rule paths now resolve from the config file's folder, finding paths from the script's folder — test_where_from_the_project_root RED→GREEN
- Final: fixed I3 an active conda env was not detected; CONDA_PREFIX/bin/python is used after a nearby .venv and before goodnight's own — test_find_order (extended) RED→GREEN
- Final: fix pass suite: uv run pytest -q → 194 passed (833.25s); -m slow → 68 passed (903.82s); -m gpu → 4 passed

## Deferred minors

- Final: minor (deferred): M1 the spec says silenced findings are counted in the report's last line; the plan and code print them above the Checked line.
- Final: minor (deferred): M2 outside a git repository the config search goes up to / and a malformed pyproject.toml in a parent folder (e.g. ~) stops the run with exit 2.
- Final: minor (deferred): M3 README and SKILL.md install lines (pip install goodnight, /plugin marketplace add kaelvalen/goodnight) need the PyPI release and the GitHub repo.
- Final: minor (deferred): M4 HF Trainer checkpoints saved in the baseline (save_steps small) are not round-tripped and the report says "No checkpoint was saved in 2 short epochs".

## Release gate

- Task 7: Release gate: fast 189 passed (1071.72s); -m slow 68 passed (1157.37s, demo and wheel included); -m gpu 4 passed; fresh venv + built wheel: goodnight demo → caught 6 of 6; NCAMGP via .venv auto-detection without PYTHONPATH → rc 0, Safe to sleep, its git status clean. The lazy torch import came after the fast run: tests/test_package.py, test_api.py, test_trends.py and the batch/check e2e tests passed on it; the full suites run again after the final review.
