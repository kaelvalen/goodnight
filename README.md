# goodnight

You start a long training run late in the evening, watch the loss fall for a minute, say good night and go to bed. In the morning the run is dead. It diverged at step 4000 and the last checkpoint is from step 2500. Or a clamp had been killing the gradient since step 1 and the model learned nothing. Or it crashed in the checkpoint code at the end of the first epoch, twenty minutes after you fell asleep.

goodnight is the five minutes before you go to bed. It runs your real training script, the same command you are about to launch, for a few minutes under a set of probes, and tells you whether you can sleep:

```
pip install goodnight
goodnight train.py --lr 3e-4 --epochs 40
```

The last line of the report is `Safe to sleep.`, `Sleep at your own risk: 2 warnings.` or `Don't go to bed yet.`, and above it are the reasons, with the file and line wherever goodnight can point at one. goodnight runs the code; it does not read it and guess.

## What a report looks like

This is one of the six scripts in `goodnight demo`: an input that grows every step, fed through a hand-written softmax.

![goodnight running unbounded_exp.py and printing its report](https://raw.githubusercontent.com/kaelvalen/goodnight/main/docs/demo.gif)

The same report as text:

```
goodnight: unbounded_exp.py

FAIL
  The loss became nan at step 11
    at unbounded_exp.py:14
    last finite loss: 0.00040658129728399217
    first NaN at unbounded_exp.py:14: div, step 11
    the first inf before it: unbounded_exp.py:14: sum gave inf at step 10

WARN
  Thin learning-rate margin: stable at its learning rate, diverges at 2x
    no scheduler: the learning rate the script set
    at 2x: loss became nan at ramp step 2

UNSEEN
  Not checked: data tail (no DataLoader fed the training steps), leak (no target seen in a loss function), train vs eval (model output is not finite)
  short epoch: needs a DataLoader to cut epochs short
  overfit one batch: needs a DataLoader, or goodnight.batch(x, y) in your loop
  The run's length is unknown: pass --steps N for an ETA and the checkpoint risk

Checked 50 optimizer steps in 10s (startup 1s); probes: baseline, NaN origin, LR margin 2x.
Don't go to bed yet.
```

Run `goodnight demo` to see all six; it takes under a minute on a laptop CPU. Five of them end in a FAIL or a warning that stops the run. The sixth gates its broken code on step 1500, which no probe of a few minutes reaches: goodnight lists that line as code that never ran, and its verdict stays `Safe to sleep.`

There are three levels in a report. FAIL is reserved for facts: something that happened while goodnight ran your script, such as a crash, a NaN, or a checkpoint that does not load back. WARN is a measured risk with its evidence, and you decide. UNSEEN is what goodnight could not check and why, so that a quiet report never pretends to cover more than it did. The verdict follows the worst level: a FAIL means `Don't go to bed yet.`, a WARN means `Sleep at your own risk`, and only a report with neither says `Safe to sleep.` Exit codes: 0 safe, 1 a FAIL, 3 warnings and no FAIL, 2 when goodnight itself could not check the run. A warning you have judged deliberate can be silenced, below.

## Why it exists

These are the runs I lost, from the git history of my own projects, and what goodnight does about each.

| Loss | What goodnight does |
| --- | --- |
| A channel clamp ran during training, blocked the gradient, and the cellular automaton collapsed to one cell | WARN with the clamp's file and line, and the share of its input outside the range |
| Divergence around step 4000, with no checkpoint before it | Runs branches at the schedule's peak learning rate times 0.25, 1 and 2, and says how much margin there is; estimates how much work a crash would lose given the checkpoint interval |
| NaN spread from unbounded channels | FAIL with the file and line of the first non-finite value, and the first inf before it |
| Pool aging switched on at iteration 1500 and filled the pool with overgrown bodies | Cannot force it. Lists the line as UNSEEN: `if it > 1500:` never ran |
| An input channel carried the target pixel | WARN naming the channel that predicts the target on its own |
| The system prompt in training differed from the one in serving | Out of scope: there is no general way to know what serving is |

## Failures that come late

A probe of a few minutes cannot wait four hours, so each kind of late failure gets its own move.

**Slow trends are measured and extrapolated.** Memory that grows every step, often `losses.append(loss)` keeping the graph alive, becomes "runs out around step 6200". The same goes for disk filling with checkpoints, a GradScaler scale that keeps halving, and fp16 activations approaching 65504.

**States the run has not reached yet are reached now.** Most schedules warm up, so the first hundred steps run at a tiny learning rate and look fine. goodnight replays your script and ramps to the peak learning rate, and to a quarter and twice of it, to find the margin. It cuts each epoch to a few batches so evaluation, checkpoint saving and the other end-of-epoch code run in the first minute, then loads the saved checkpoint back into the model. It reads samples from the end of the dataset, where a corrupt file usually hides.

**Your own step-gated code cannot be forced, so it is reported.** A branch inside the training loop that was never taken in any iteration of any probe is listed with its condition. That is the shape of `if step > 1500:`, and it is what the report means by code that never ran.

**Real weights from later in the run, when you have them.** `--from-checkpoint last.pt` tests the learning-rate margin from your step-3000 weights instead of fresh ones, for runs where warmup is what makes the peak safe.

## How it attaches to your script

Most scripts need nothing. goodnight hooks the optimizer and the model's forward from outside, so a plain loop over a `DataLoader`, the Hugging Face `Trainer` and Lightning work as they are:

```
goodnight train.py --config big.yaml
goodnight -m mypkg.train --epochs 40
```

A custom loop without a `DataLoader` adds one line, which returns its arguments unchanged when goodnight is not running:

```python
import goodnight

x, y = goodnight.batch(x, y)  # the last argument is the target
```

A loop that fits no pattern can hand goodnight the pieces. Running the file with plain `python` then checks it, and on a FAIL or a warning the script stops at that line with the same exit code as the command line, so the long run after the call never starts:

```python
goodnight.check(model, loader, loss_fn, optimizer, steps=20_000)
```

goodnight uses your project's interpreter: an active virtualenv, a `.venv` next to the script, an active conda environment, or the one you name with `--python`. While it runs, your files are safe. Writes go to a temporary copy, deletes of files that existed before are skipped, uploads to the Hugging Face Hub are blocked, and a snapshot of the folder taken before and after checks that nothing changed.

When a warning is deliberate, silence it in `pyproject.toml` or `goodnight.toml`. A rule with `where` matches only findings that show an `at file:line` location; write the path from the folder of the file that holds the rule. FAIL findings cannot be silenced.

```toml
[tool.goodnight]
ignore = [{ id = "clamp_saturates", where = "model.py:88", reason = "a hard limit by design" }]
```

## What it does not see

goodnight runs on one process and one device, and it has been tested on CPU and CUDA; Apple's MPS backend is untested. It does not support DDP, FSDP, `torchrun` or `accelerate launch`, nor JAX or TensorFlow. It cannot force code that only runs after a condition in your loop becomes true; it lists that code instead. It cannot know whether your training matches how the model will be served. Experiment trackers are kept local during the probes: Weights & Biases is disabled, MLflow writes to a temporary folder unless your script sets its own tracking URI, and Comet runs offline when started with `comet_ml.start()`; a script that sets a remote MLflow URI itself or builds a `comet_ml.Experiment` directly still logs one run per probe. A probe of a few minutes measures trends; a slope that only bends after hours is out of its reach. Each report says which of its checks did not apply to your script.

## For coding agents

The repository is also a Claude Code plugin. Its skill tells the agent to run goodnight before any training run expected to take more than about ten minutes, to fix every FAIL before launching, and to show you every WARN and UNSEEN item:

```
/plugin marketplace add kaelvalen/goodnight
/plugin install goodnight@goodnight
```

## Before and after

goodnight is the check before the run. [trainscope](https://github.com/kaelvalen/weightsmith/tree/main/trainscope) is the one after: it reads a finished or dead run and explains its loss spikes.

## License

MIT
