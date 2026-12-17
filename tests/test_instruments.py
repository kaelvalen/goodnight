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
