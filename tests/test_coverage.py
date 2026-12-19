import importlib.util
import sys
import textwrap

import pytest

from goodnight.coverage import LineCounter, step_gated

SRC = textwrap.dedent('''\
    import math


    def helper(x):
        if x > 1e9:
            return 0
        return x


    def train(n):
        total = 0.0
        for i in range(n):
            x = float(i)
            if not math.isfinite(x):
                raise ValueError("bad")
            if i >= 10_000:
                break
            if i > 1500:
                total += 1
            elif i < -5:
                total -= 1
            else:
                total += helper(x)
            if i % 7 == 100:
                total = 0
            else:
                total += 0
        return total
    ''')


def load(tmp_path):
    p = tmp_path / "user_train.py"
    p.write_text(SRC)
    spec = importlib.util.spec_from_file_location("user_train", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return str(p), mod


BACKENDS = ["settrace"] + (["monitoring"] if hasattr(sys, "monitoring") else [])


@pytest.mark.parametrize("backend", BACKENDS)
def test_line_counter(tmp_path, backend):
    path, mod = load(tmp_path)
    counter = LineCounter([str(tmp_path)], backend)
    counter.start()
    try:
        mod.train(20)
    finally:
        counter.stop()
    lines = counter.counts[path]
    assert lines[18] == 20 and 19 not in lines  # `if i > 1500:` and its body
    assert all(path == f for f in counter.counts)  # nothing from other files


def test_step_gated(tmp_path):
    path, mod = load(tmp_path)
    counter = LineCounter([str(tmp_path)])
    counter.start()
    try:
        mod.train(20)
    finally:
        counter.stop()
    items = step_gated(counter.counts)
    assert [(i["line"], i["test"]) for i in items] == [(18, "if i > 1500:"), (20, "elif i < -5:"),
                                                       (24, "if i % 7 == 100:")]
    assert items[0]["hits"] == 20 and items[0]["file"] == path
    few = {path: {k: (3 if v > 3 else v) for k, v in counter.counts[path].items()}}
    assert step_gated(few) == []  # tests that ran 3 times are not "many iterations"


def test_interpreter_files_are_not_user_files(tmp_path):
    """A Python installed under the home directory (uv, pyenv, conda) sits under the working directory."""
    import json
    import os
    counter = LineCounter([os.path.dirname(sys.base_prefix)])  # like a home directory holding the interpreter
    counter.start()
    try:
        json.loads(json.dumps({"a": [1, 2, 3]}))
        textwrap.dedent("  x\n  y")
    finally:
        counter.stop()
    assert counter.counts == {}


MODEL_SRC = textwrap.dedent('''\
    import torch


    class Net(torch.nn.Module):
        def __init__(self, ckpt):
            super().__init__()
            self.blocks = torch.nn.ModuleList([torch.nn.Linear(4, 4) for _ in range(3)])
            self.use_ckpt = ckpt

        def forward(self, x):
            for blk in self.blocks:
                if self.use_ckpt:
                    x = torch.utils.checkpoint.checkpoint(blk, x, use_reentrant=False)
                else:
                    x = blk(x)
            return x


    def train(n):
        net = Net(False)
        for i in range(n):
            loss = net(torch.randn(2, 4)).pow(2).mean()
            if not torch.isfinite(loss):
                print("loss is", loss)
                raise RuntimeError("non-finite loss")
            if i > 1000:
                print("late")
    ''')


def test_forward_and_error_branches_are_not_step_gated(tmp_path):
    p = tmp_path / "model_train.py"
    p.write_text(MODEL_SRC)
    spec = importlib.util.spec_from_file_location("model_train", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    counter = LineCounter([str(tmp_path)])
    counter.start()
    try:
        mod.train(20)
    finally:
        counter.stop()
    assert [i["test"] for i in step_gated(counter.counts)] == ["if i > 1000:"]
