import torch

import goodnight
from goodnight import api


def test_batch_outside_goodnight():
    x, y = torch.randn(4, 3), torch.randn(4)
    assert api.HOOKS is None
    assert goodnight.batch(x) is x
    a, b = goodnight.batch(x, y)
    assert a is x and b is y
    d = {"input_ids": x}
    assert goodnight.batch(d) is d


def test_batch_in_overfit_repeats():
    targets = {}
    api.HOOKS = api.ProbeHooks(repeat=True, step_of=lambda: 0, targets=targets)
    try:
        x1, y1 = torch.randn(4, 3), torch.randn(4)
        a1, b1 = goodnight.batch(x1, y1)
        a2, b2 = goodnight.batch(torch.randn(4, 3), torch.randn(4))
        assert torch.equal(a2, x1) and torch.equal(b2, y1)
        assert targets[0] is b1 or torch.equal(targets[0], y1)
        assert api.HOOKS.used
    finally:
        api.HOOKS = None
