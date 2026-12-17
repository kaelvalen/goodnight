# goodnight: design

Date: 2026-12-18. Status: approved by the owner on 2026-12-18.

## Intent

You start a long PyTorch training run at night and go to bed. In the morning the run is dead: it
diverged at step 4000, a clamp had been killing the gradient since step 1, it crashed in the
checkpoint code at the end of epoch 1, or it ran fine and learned nothing. Hours of GPU time and a
night are gone.

`goodnight` runs your real training script for 5 to 10 minutes before the long run and tells you
whether it is safe to go to sleep. It runs the code; it does not read it and guess.

```
goodnight train.py --lr 3e-4 --epochs 40
```

The last line of the report is either **Safe to sleep.** or **Don't go to bed yet.** followed by
the reasons.

### Why this exists

The owner has lost many long runs this way. Their own rules for "before any run longer than ~10
minutes" (train/deploy diff, gradients through clamps, checkpoints, calibration, smoke run) are
this tool written as a checklist. The git history of their projects records the losses this design
is built from:

| # | Loss (from git history) | What goodnight does |
| --- | --- | --- |
| 1 | NCAMGP 2026-11-26: a channel clamp ran during training, killed the gradient and collapsed the body to one cell | FAIL/WARN with the clamp's file and line |
| 2 | NCAMGP 2026-11-26: divergence around step 4000, no checkpoint before it | LR stability margin at the schedule's peak; "if it dies you lose up to N hours" |
| 3 | NCAMGP 2026-11-25: NaN spread from unbounded channels | FAIL with the file and line where the first non-finite value was born |
| 4 | NCAMGP 2026-11-26: pool aging switched on at iteration 1500 and filled the pool with overgrown bodies | Cannot force it; lists the line as UNSEEN: "line 212, `if it > 1500:`, never ran" |
| 5 | CRDE 2026-11-13: an input channel leaked the target pixel | WARN with evidence: which input channel predicts the target on its own |
| 6 | relic 2026-11-14: different system prompt in training and in serving | Out of scope (see non-goals) |

### Why it should earn stars on its own

The owner wants stars that come because the tool is useful, not from hype. The space is open:
the largest existing attempt (`Rusheel86/preflight`) has 24 stars, and the others are static
analyzers that read code and guess. Nobody runs the real script and points at the line. The star
moment is a person trying it on their own script and seeing a real bug caught in two minutes.

## Goals

- Catch, before the long run, failures that would otherwise show up hours into it.
- Point at the cause (file, line, parameter, input channel) instead of only saying something is
  wrong.
- Work on an unmodified script where it can; cost one line where it cannot.
- Fit in a 5 to 10 minute budget on one consumer GPU (reference machine: RTX 5060 Laptop, 8 GB).
- Say plainly what it did not see.

## Anti-goals

The tool fails, even if it technically works, if it cries wolf. A tool that says "dead gradient"
on a healthy script gets uninstalled after the first try and never comes back. Therefore:

- **FAIL** only for findings that are facts: a non-finite value, a trainable parameter that got no
  gradient in any probe step, code that crashed, a checkpoint that cannot be loaded back, a
  memory forecast that runs out before the run ends.
- **WARN** only with the evidence printed next to it (numbers, the line, the channel).
- **UNSEEN**: an explicit list of what was not tested and why.
- Release gate: a corpus of healthy training scripts must produce zero FAIL and zero WARN.

## Non-goals (v1)

- Multi-GPU, DDP, FSDP, `torchrun`, `accelerate launch`. No repository of the owner's uses them.
- JAX, TensorFlow.
- Static analysis as a source of findings (rejected, see Approaches). Reading the AST to print the
  condition of a line that never ran is allowed; it only explains an UNSEEN item.
- Train/serve mismatch (loss 6). No generic way to know what "serving" is.
- Watching the long run while it trains. That is `trainscope`'s job (post-mortem of spikes,
  lives in `kaelvalen/weightsmith`). README links the two as "before" and "after".
- Fixing anything automatically.

## Constraints

- Pure Python, the only runtime dependency is `torch` (>= 2.1). No C extension: per-layer
  statistics already run as torch ops on the GPU, the tool's own overhead is seconds, and a
  compiled wheel per platform would break the ten-second `pip install` first try that the stars
  depend on.
- Python >= 3.11 (3.10 reached end of life in October 2026, and its pathlib binds `os` functions at
  import time, out of the sandbox's reach). Line coverage uses `sys.monitoring` on 3.12+,
  `sys.settrace` limited to the user's files on 3.11.
- When an in-process snapshot is used (fallback for LR branches), it goes to CPU RAM, not the GPU:
  8 GB does not hold two copies of a real model.
- **No side effects on the user's files.** No file that existed before goodnight started may be
  modified or deleted by a probe. See "Side effects" below.
- Default budget 8 minutes, `--budget` changes it. Probes run in order of value; when the budget
  runs out the rest are listed as UNSEEN with the reason "budget".
- Package name `goodnight`, free on PyPI as of 2026-12-18. New standalone repository
  `kaelvalen/goodnight`, MIT like `trainscope`. Private while it is built, public at launch, so the
  first impression is the finished tool.

## Approaches

**How the tool attaches to the user's code** (decided: A with B underneath it)

- **A. Run the unmodified script** (`goodnight train.py args`). Each probe is a short subprocess
  that installs patches into torch, then runs the script with `runpy` as `__main__`. Chosen: zero
  code change is what makes the first try take ten seconds.
- **B. Python API** (`goodnight.check(model, loader, loss_fn, optimizer)` and a one-line marker,
  below). Same checks underneath as A. Needed because the owner's own loops are custom: CRDE has no
  DataLoader at all, relic has one file with a DataLoader against 12 that call an optimizer.
- **C. Static analysis.** Rejected: almost every item on the owner's checklist (initial loss, a
  gradient actually dying, LR stability, an input that is always zero) cannot be known without
  running. This is what the 24-star competitors do.

**How to catch failures that appear late** (decided: the four kinds below)

A short probe cannot wait four hours. Late failures come in four kinds and each has its own move:

1. **Slow trends: measure the slope, extrapolate.** Memory growing every step (for example
   `losses.append(loss)` keeping the graph) gives "OOM around step 6200". Same for disk filling with
   checkpoints, a GradScaler scale that keeps falling, fp16 activations approaching 65504.
2. **States not reached yet: go there now.**
   - Peak learning rate. Most schedules warm up, so the first hundred steps run at a tiny LR and a
     naive probe sees nothing: false comfort. Jumping to peak LR at initialization was considered
     and rejected: warmup exists because fresh weights cannot take peak LR, so it raises false
     alarms. Instead: branches at peak LR x {0.25, 1, 2}, each a fresh run of the script with the
     same seeds: k normal steps, then m steps ramping to the multiplier. Replaying from the start
     reproduces every piece of state (EMA weights, counters in the user's code, an NCA pool held in
     a plain tensor, data loader position), which an in-process snapshot of torch objects would
     miss. It costs one startup per branch; when that exceeds the budget, fall back to an
     in-process snapshot (state of every module seen in forward, optimizers, schedulers,
     GradScaler, RNG states) and list under UNSEEN that state outside torch objects was not
     restored. The result is a
     stability margin ("stable at 1x, diverges at 2x: thin margin"). If even the 0.25x control
     branch diverges, the result is inconclusive, not a warning, and the report suggests
     `--from-checkpoint`.
   - End of epoch. Cut the epoch to a few batches so evaluation, checkpoint saving and epoch-end
     code run in the first minute, then load the saved checkpoint back and compare its keys and
     shapes to the model.
   - The tail of the dataset. Read samples at random indices, including the last ones, for a
     map-style dataset: a corrupt file or a NaN at sample 3,000,000 shows up now.
3. **The user's own step-gated code: cannot be forced, so report it.** Record which lines of the
   user's files ran during the probes. Listing every line that never ran would be noise (argparse
   branches, error paths), so the rule is: a branch inside a loop body that ran many times, whose
   branch was never taken in any iteration of any probe. That is the shape of step-gated code. It is
   listed with the condition of the `if` ("line 212, `if it > 1500:`, never ran, not tested"),
   capped at the first 10 by file order.
4. **Real later weights: start from the user's checkpoint.** `--from-checkpoint path` measures the
   LR margin on real step-3000 weights. Most accurate, needs a checkpoint, so an option, not the
   main path.

Also considered for LR and rejected for v1: forecasting instability from sharpness (top Hessian
eigenvalue against 2/lr, or the Adam preconditioned bound). Training at the edge of stability often
stabilizes itself, so crossing the bound is not a reliable failure signal: false alarms.

**Pointing at the line.** `torch.overrides.TorchFunctionMode` sees every torch call made from
Python, including `torch.nn.functional` and tensor methods, with the Python stack at call time.
That gives the file and line of a clamp that blocks the gradient, and of the first op whose output
is non-finite. `torch.autograd.detect_anomaly` covers values that become non-finite in backward.
This is the main difference from every existing tool.

Its cost is real: every torch call goes through Python. So the mode is on only for a few sampled
steps, never for the whole baseline, and nothing that runs every step depends on it (the loss is
found by patching `Tensor.backward` directly). Under `torch.compile` a Python-level mode either
breaks the graph or sees compiled code where a line number means nothing, so: the baseline runs
the script as it is, compile included (catching compile errors and the recompile on a smaller last
batch), and the line-pointing checks run in a separate eager probe with `TORCHDYNAMO_DISABLE=1`.

## How it works

### Attachment levels

| Level | What the user does | What works |
| --- | --- | --- |
| Zero-touch | `goodnight train.py args` or `goodnight -m pkg.train args` | Everything, if the script uses `DataLoader`, HF `Trainer` or Lightning |
| One line | adds `x, y = goodnight.batch(x, y)` in their loop; the last argument is the target, `goodnight.batch(x)` means no target | Unlocks the probes that need the batch (overfit one batch, input checks, leak check) in custom loops. Outside a probe it returns its arguments unchanged and costs nothing |
| Full API | `goodnight.check(model, loader, loss_fn, optimizer, steps=...)` | Loops that fit no pattern |

Probes that need something the script does not expose are listed as UNSEEN with the reason and
the one-line fix ("add `goodnight.batch(...)` to enable").

### Hook points (zero-touch)

- Steps: the global optimizer step hooks in `torch.optim.optimizer`
  (`register_optimizer_step_pre_hook` / `register_optimizer_step_post_hook`), which fire for every
  optimizer including subclasses. Pre-step: read gradients. Post-step: count steps, stop the probe.
- Stopping: after N steps raise a private `BaseException` subclass, so a user's `except Exception`
  does not swallow it. A watchdog kills the subprocess if a probe overruns its time share.
- Model: global module forward hooks find the root modules: every module whose forward is called
  while no other module's forward is running (an encoder and a decoder called separately are two
  roots). Parameter names come from the roots' `named_parameters()` (which already gives a tied
  weight one name), matched against the optimizers' param groups; an optimizer parameter in no root
  is named `param[i] (shape)`.
- Several optimizers (GANs): steps are counted per optimizer, gradient checks run per optimizer,
  the LR margin probe does not run (UNSEEN: one margin has no clear meaning).
- Loss: patch `torch.Tensor.backward` and `torch.autograd.backward`; the tensor they are called on
  is the loss. Under AMP, divide by the `GradScaler` scale (found by wrapping `GradScaler.scale`).
- Batch: wrap `DataLoader.__iter__`; or `goodnight.batch`.
- LR schedule: wrap `LRScheduler.__init__` to find schedulers (HF Trainer creates its own; same
  hook). Peak LR comes from stepping a copy of the scheduler on a dummy optimizer for the total
  number of steps.
- Total steps: from `--steps N`, else from the scheduler when it knows (`OneCycleLR.total_steps`,
  `CosineAnnealingLR.T_max`), else from HF `TrainingArguments`, else unknown. Unknown is not an
  error: forecasts are then given per hour ("at this rate memory runs out after 3h10m") and the ETA
  is UNSEEN.
- Checkpoints: wrap `torch.save` (and the safetensors writer) to record paths and times; the files
  themselves go to the probe's temp directory (see Side effects).
- Probe results go back to the parent as a JSON file per probe.

### Side effects

A probe runs the user's real script, which may save checkpoints over the ones a previous run left,
rotate old checkpoints away (HF `save_total_limit` deletes them), open experiment-tracker runs, or
push a model to the Hugging Face Hub. None of that may happen:

- Writes: `torch.save`, the safetensors writer, and Python file opens for writing are redirected to
  a per-probe temp directory when the target is outside it; the mapping is kept so the checkpoint
  round-trip check reads the redirected file. The temp directory is removed at the end.
- Deletes and renames (`os.remove`, `os.unlink`, `shutil.rmtree`, `os.replace`, `os.rename`) on a
  path that existed before goodnight started are skipped and recorded.
- `WANDB_MODE=disabled`; Hugging Face Hub upload functions are replaced by no-ops. Other network
  side effects (a notification webhook in the user's code) are not blocked; the README says so.
- Backstop: before the first probe goodnight records size and mtime of every file under the
  script's directory and the directories the script was seen writing to; afterwards it compares.
  Any pre-existing file changed is a goodnight failure (exit 2) naming the file, so a hole in the
  redirection is found, not silent.

### Probes, in budget order

1. **Baseline** (always runs; also measures script startup time and step time). Records per step:
   loss, per-parameter gradient norm and zero fraction, None gradients, non-finite values, memory
   allocated, time waiting on the data loader vs step time, input statistics, clamp saturation,
   GradScaler scale, line coverage. Clamp saturation and activation max under fp16 come from a few
   sampled steps with `TorchFunctionMode` on, in eager mode (see Pointing at the line). Initial loss against the expected
   value when the loss is cross-entropy over C classes without label smoothing (about ln C).
2. **NaN origin** (only if baseline saw a non-finite value). Re-runs with every torch call checked
   for non-finite output and `detect_anomaly` on, until the first one; reports op, file, line.
3. **Short epoch.** Epoch cut to a few batches, two epochs: eval loop, save code, epoch-end code run.
   Checkpoint loaded back with `torch.load(map_location="cpu", weights_only=True)` and checked
   against the model. If that refuses the file because it holds non-tensor objects, it is retried
   with `weights_only=False` only because the file was written seconds ago by the user's own script
   in this probe (the same trust as running the script), and the report notes that the checkpoint
   needs full unpickling to load.
4. **Overfit one batch.** The first batch repeated; the loss must fall to a small fraction of its
   start. Failing is WARN, not FAIL (heavy regularization can slow it legitimately).
5. **LR margin.** Branches as described above (replay by default, snapshot as fallback). Only
   with a single optimizer, whose param groups are scaled together.
6. **Data tail.** Random indices across a map-style dataset, the tail included: loads without
   error, finite values, shapes consistent with the first batch. Iterable datasets: UNSEEN.
7. **Leak.** For each input channel (dim 1 for tensors of 3+ dims, the last dim for 2-D), fit a
   closed-form linear map from that channel alone to the target, where the target is known (the
   target argument of a recognized loss function, or from `goodnight.batch`). R^2 >= 0.99 is a WARN
   naming the channel, unless the target equals the input tensor itself (autoencoders).
8. **Train vs eval mode.** Same batch through `train()` and `eval()`; a large difference (BatchNorm
   with tiny batches, dropout misuse) is a WARN.

Startup cost is the main budget risk: a script that spends two minutes loading a model pays that
in every subprocess. The baseline measures it; when startup x remaining probes exceeds the budget,
probes that can share a process (data tail, leak, train vs eval) run inside the baseline process
after the baseline steps. relic (Qwen2.5-1.5B load) is the test case for this.

### Findings and their levels

| Finding | Level |
| --- | --- |
| Trainable parameter in the optimizer with a None or all-zero gradient in every probe step | FAIL |
| First non-finite value, with op and line | FAIL |
| Crash in eval, save or epoch-end code | FAIL |
| Saved checkpoint does not load or does not match the model | FAIL |
| Memory forecast runs out before the known end of the run (linear fit, good fit quality) | FAIL |
| Clamp on a gradient-carrying tensor saturating most elements, with line | WARN |
| LR margin under 2x at the schedule's peak | WARN |
| Initial loss far from the expected value | WARN |
| Cannot overfit one batch | WARN |
| Input channel predicts the target alone | WARN |
| Input channel constant over all probe batches ("never varies in training; if it varies at deploy the model has never seen it") | WARN |
| Large train vs eval mode difference | WARN |
| GradScaler scale keeps falling; fp16 activations near the limit | WARN |
| No checkpoint seen, or the work at risk between checkpoints ("if it dies you lose up to 2h10m"); only when the run is known to take more than 30 minutes, otherwise UNSEEN | WARN |
| Data loader is the bottleneck (share of step time waiting) | WARN |
| Lines never run, probes skipped, probes not applicable | UNSEEN |

Every numeric threshold in this table (saturation share, margin, "far" from ln C, overfit
fraction, fit quality, R^2, train/eval difference, loader share) is set by calibration against the
broken and healthy corpora below, not by guessing. Thresholds and their calibration evidence live
in one file in the repo.

### Output

- Terminal report: FAIL, WARN, UNSEEN sections, each finding one or two lines with its evidence,
  then ETA (when total steps are known) and the verdict line: **Safe to sleep.** or **Don't go to
  bed yet.**
- `goodnight-report.md` and `goodnight-report.json` next to the script (path changeable).
- Exit code: 0 with no FAIL, 1 with any FAIL, 2 when goodnight itself failed. Lets CI and agents
  use it.

### Suppression

`[tool.goodnight]` in `pyproject.toml` (or a `goodnight.toml`) can silence a WARN by finding id and
location, for the legitimate cases (a deliberately frozen-at-zero gate, a task that really is
near-identity). Suppressed findings are still counted in the report's last line.

## Claude Code skill

A skill (and plugin manifest, packaged the way `kaelvalen/measure` is) that tells a coding agent:
before launching any training run expected to take more than about ten minutes, run
`goodnight <script> <args>`, read the report, fix FAILs before launching, and show the user WARNs
and UNSEEN items. This is the owner's CLAUDE.md rule made automatic.

## Corpora and tests

- **Broken corpus** (also the demo): small CPU-runnable scripts, one per failure, each reproducing
  a real loss: clamp killing the gradient (1), warmup hiding an LR that diverges at peak (2), NaN
  from an unbounded op (3), a step-gated branch (4, must appear as UNSEEN), an input channel leaking
  the target (5), plus classic ones: `losses.append(loss)` memory leak, crash in the save code at
  epoch end, a checkpoint that saves but does not load, an input channel always zero, a detached
  sub-module. Each must be caught by the intended finding.
- **Healthy corpus**: small correct scripts covering the attachment levels: plain loop with
  DataLoader, custom loop with `goodnight.batch`, HF `Trainer`, Lightning, an autoencoder (target ==
  input), a model with BatchNorm, an AMP fp16 run, a run with warmup + cosine, a `torch.compile`
  run, a GAN with two optimizers, a model with tied weights, and a script that saves over an
  existing checkpoint and rotates old ones away (its directory must be byte-identical after
  goodnight). Zero FAIL and zero WARN is a release gate.
- Unit tests per check run on CPU. A small marked set runs on the GPU (AMP, memory slope).
- `goodnight demo` runs the broken corpus on CPU in about a minute and prints every report; this is
  what the README GIF records.

## README

English, for a global audience. It opens with the story of the name, which the owner asked to be
emphasized: you start the run, say good night, and wake up to a dead run; goodnight is the five
minutes before you go to bed that tell you whether you can. Then, in order: the one-line command
and a report catching a real bug (GIF), the table of the owner's real losses and what goodnight
does about each (including the one it cannot), the four kinds of late failure, attachment levels,
what it does not see, the relation to `trainscope` (before / after). No bought stars, no hype
words; the evidence is the pitch.

## Launch

Organic only: a Show HN and an r/MachineLearning post telling the story of the lost runs, with the
demo GIF. Timing is not tied to any product launch.

## Left to the builder

- Module layout, internal APIs, test framework, CLI argument parsing details.
- Exact probe step counts and how the budget is split between probes (within the constraints
  above).
- All numeric thresholds, by calibration against the corpora.
- Report wording, within the tone above.
- Which probes share a process when startup is expensive.
