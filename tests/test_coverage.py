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


@pytest.mark.skipif(not hasattr(sys, "monitoring"), reason="sys.monitoring is Python 3.12+")
def test_tool_ids_taken_is_reported():
    mon = sys.monitoring
    mine = [i for i in (mon.COVERAGE_ID, 4, 5) if mon.get_tool(i) is None]
    for i in mine:
        mon.use_tool_id(i, "someone else")
    try:
        c = LineCounter([])
        c.start()
        c.stop()
        assert c.unavailable
    finally:
        for i in mine:
            mon.free_tool_id(i)


def test_coverage_unavailable_finding(tmp_path):
    from goodnight.session import Target, _step_gated
    res = [{"measures": {"coverage": {}, "coverage_unavailable": True}}]
    [f] = _step_gated(res, Target(tmp_path / "t.py", None, [], tmp_path))
    assert (f.level, f.id) == ("UNSEEN", "coverage_unavailable")


def test_step_gated_finding_does_not_repeat_itself(tmp_path):
    from goodnight.session import Target, _step_gated
    t = tmp_path / "t.py"
    t.write_text("for it in range(99):\n    x = 1\n    if it > 1500:\n        x = 2\n    if it > 3000:\n        x = 3\n")
    res = [{"measures": {"coverage": {str(t): {1: 100, 2: 99, 3: 99, 5: 99}}}}]
    [f] = _step_gated(res, Target(t, None, [], tmp_path))
    assert f.title == "Code that never ran in 99 iterations: if it > 1500:" and f.where == "t.py:3"
    assert f.evidence == ("t.py:5 if it > 3000: also never ran",), f.evidence
