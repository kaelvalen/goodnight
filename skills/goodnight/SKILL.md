---
name: goodnight
description: Use before launching any PyTorch training run expected to take more than about ten minutes (overnight runs, long fine-tunes, sweeps): run goodnight on the real script first, fix every FAIL, and show the user every WARN and UNSEEN item. Also use when a long run died overnight and the user asks how to catch it next time, or before restarting a run from a checkpoint.
---

# goodnight: check the run before the long run

A long training run that dies at 3 a.m. costs the night. `goodnight` runs the user's real training script for a few minutes, under probes, and reports what will break later: a clamp that kills the gradient, a learning rate that diverges at the schedule's peak, NaN from an unbounded op, a checkpoint that saves but does not load, a target leaked into an input, memory that runs out at step 6000, code that only runs after step 1500.

It never changes the user's files: writes go to a temporary copy, deletes of existing files are skipped, uploads to the Hugging Face Hub are blocked.

## When

Before any training run expected to take more than about ten minutes. Run it on the exact command the user will launch, with the same arguments:

```
goodnight train.py --lr 3e-4 --epochs 40
goodnight -m mypkg.train --config big.yaml
```

If `goodnight` is not installed: `pip install goodnight` (or `uv add --dev goodnight`) in the project's environment.

## Reading the report

The last line is the verdict.

- **Don't go to bed yet.** At least one FAIL. A FAIL is a fact that happened during the probes (a crash, a NaN, a checkpoint that does not load). Fix every FAIL, then run goodnight again. Never launch the long run on this verdict, and never tell the user the run is fine.
- **Sleep at your own risk: N warnings.** No FAIL, at least one WARN. A WARN is a measured risk with its evidence (thin learning-rate margin, a clamp blocking most of its gradient, a leak). Do not launch on this verdict by yourself: show every WARN to the user with its evidence and let them decide. If the user says a warning is deliberate, they can silence it (below) and the verdict becomes "Safe to sleep."
- **Safe to sleep.** No FAIL and no WARN. UNSEEN items may remain: show them to the user before launching. UNSEEN lists what goodnight could not check and why; do not present those parts as checked.

Exit codes: 0 safe, 1 at least one FAIL, 2 goodnight itself could not check the run (its message says why; fix that and rerun), 3 warnings and no FAIL.

Reports are also written next to the script: `goodnight-report.md` and `goodnight-report.json` (or under `--report-dir DIR`).

## Options

- `--budget 8m`: time for all probes (default 8 minutes). Give more when the script's startup is slow.
- `--steps N`: optimizer steps of the full run, when the scheduler does not say. Gives the ETA and how much work a crash would lose.
- `--from-checkpoint PATH`: test the learning-rate margin from these weights instead of fresh ones, when warmup is what makes the peak safe.
- `--python PATH`: the interpreter that runs the script. By default goodnight uses the active virtualenv, a `.venv` near the script, or the active conda environment.

## Loops goodnight cannot see

Plain loops over a `DataLoader`, HF `Trainer` and Lightning work with no changes. For a custom loop without a `DataLoader`, one line unlocks the batch probes:

```python
import goodnight
x, y = goodnight.batch(x, y)   # the last argument is the target; returns them unchanged outside goodnight
```

## Silencing a deliberate warning

When a WARN or UNSEEN item is intended (a clamp that is meant to saturate), the user can silence it in `pyproject.toml` or `goodnight.toml`; suggest this only after the user confirms it is deliberate:

```toml
[tool.goodnight]
ignore = [{ id = "clamp_saturates", where = "model.py:88", reason = "hard limit by design" }]
```

FAIL findings cannot be silenced.
