import pytest
import torch

from goodnight.instruments import Recorder, StopProbe, name_params


def test_records_steps_and_stops():
    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 2))
    unused = torch.nn.Linear(4, 4)
    opt = torch.optim.SGD([*model.parameters(), *unused.parameters()], lr=0.1)
    with Recorder(max_steps=3) as rec, pytest.raises(StopProbe):
        for _ in range(10):
            opt.zero_grad()
            loss = model(torch.randn(8, 4)).pow(2).mean()
            loss.backward()
            opt.step()
    assert len(rec.steps) == 3
    first = rec.steps[0]
    assert first["loss"] is not None and "0.weight" in first["grads"]
    assert any(n.startswith("param[") for n in first["none_grads"])  # unused is no root, so named by index


def test_hooks_removed_after_exit():
    model = torch.nn.Linear(2, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    with Recorder(max_steps=100):
        pass
    for _ in range(3):
        model(torch.randn(2, 2)).sum().backward()
        opt.step()  # no StopProbe, no recording


def test_names_two_roots_and_tied_weight():
    enc, dec = torch.nn.Linear(3, 3), torch.nn.Linear(3, 3)
    dec.weight = enc.weight
    names = name_params([enc, dec], [enc.weight, enc.bias, dec.bias])
    assert names[id(enc.weight)] == "Linear.weight"  # one name for the tied tensor
    assert names[id(dec.bias)] != names[id(enc.bias)]  # two roots of the same class still get distinct names


def test_channels_cover_every_root_call_of_a_step():
    """A neural CA calls its model several times per step; hidden channels start at 0 only on the first call."""
    torch.manual_seed(0)
    model = torch.nn.Conv2d(4, 4, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    with Recorder(max_steps=100) as rec:
        for _ in range(3):
            state = torch.cat([torch.randn(2, 2, 4, 4), torch.zeros(2, 2, 4, 4)], 1)
            for _ in range(3):
                state = state + model(state)
            state.sum().backward()
            opt.step()
            opt.zero_grad()
        lo, hi, n = rec.channels["input"]
    assert bool((hi > lo).all()) and n == 4  # the root hook exists from its second call on: step 0 is not seen


def test_model_can_be_copied_and_pickled_after_a_forward():
    import copy
    import io
    model = torch.nn.Sequential(torch.nn.Linear(4, 4))
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    with Recorder(max_steps=100):
        for _ in range(2):
            model(torch.randn(2, 4)).sum().backward()
            opt.step()
        ema = copy.deepcopy(model)  # EMA, AveragedModel, best-model copies
        torch.save(model, io.BytesIO())  # whole-model saves
    assert ema(torch.randn(2, 4)).shape == (2, 4)
