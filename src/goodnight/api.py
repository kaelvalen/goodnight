"""The public API, for loops goodnight cannot see on its own: goodnight.batch and goodnight.check."""

import os
import sys
from pathlib import Path


class ProbeHooks:
    """Set by the probe runner while the user's script runs under goodnight."""

    def __init__(self, repeat: bool, step_of, targets: dict):
        self.repeat = repeat  # the overfit probe: the first batch, again and again
        self.step_of = step_of
        self.targets = targets  # LossTap.targets: step -> target tensor, for the leak check
        self.first: tuple | None = None
        self.used = False

    def batch(self, args: tuple) -> tuple:
        import torch  # here, not at the top: goodnight's own process imports this module and never needs torch
        self.used = True
        if self.repeat:
            if self.first is None:
                self.first = args
            # fresh tensors each time: a loop that changes its batch in place must not change the kept one
            args = tuple(a.clone() if isinstance(a, torch.Tensor) else a for a in self.first)
        if len(args) >= 2 and isinstance(args[-1], torch.Tensor):
            step = self.step_of()
            if step < 4:
                self.targets.setdefault(step, args[-1])
        return args


HOOKS: ProbeHooks | None = None


def batch(*tensors):
    """Show goodnight the batch of a loop without a DataLoader; the last argument is the target, when
    there are two or more. Outside goodnight it returns its arguments unchanged."""
    out = tensors if HOOKS is None else HOOKS.batch(tensors)
    return out[0] if len(out) == 1 else out


def check(model, loader, loss_fn, optimizer, steps: int | None = None):
    """Run a plain training loop under goodnight. Called from a script run with plain `python`, it
    checks that script and returns the Report; under goodnight it is the loop the probes watch."""
    if HOOKS is None:
        from .cli import parse_budget
        from .report import exit_code, render_text, write_files
        from .session import Target, run_session
        script = Path(sys.argv[0]).resolve()
        report = run_session(Target(script, None, sys.argv[1:], Path.cwd(), steps),
                             parse_budget(os.environ.get("GOODNIGHT_BUDGET", "8m")))
        print(render_text(report), end="")
        write_files(report, script.parent)
        if exit_code(report):  # a FAIL, or goodnight could not check: the long run after this call must not start
            raise SystemExit(exit_code(report))
        return report
    device = next(model.parameters()).device
    done = 0
    while steps is None or done < steps:
        for item in loader:
            if not isinstance(item, (tuple, list)) or len(item) < 2:
                raise TypeError("goodnight.check needs a loader that yields (input, target) pairs")
            x, y = batch(item[0].to(device), item[1].to(device))
            loss = loss_fn(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            done += 1
            if steps is not None and done >= steps:
                break
    return None
