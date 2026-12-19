from dataclasses import dataclass

import torch

from goodnight.ckpt import roundtrip


class Net(torch.nn.Module):
    def __init__(self, hidden=16, out=4):
        super().__init__()
        self.body = torch.nn.Linear(8, hidden)
        self.head = torch.nn.Linear(hidden, out)

    def forward(self, x):
        return self.head(self.body(x))


@dataclass
class Config:
    lr: float = 0.1


def save(tmp_path, obj, name="c.pt"):
    p = tmp_path / name
    torch.save(obj, p)
    return str(p)


def test_roundtrip_state_dict(tmp_path):
    m = Net()
    r = roundtrip(save(tmp_path, m.state_dict()), "torch", [m])
    assert r["ok"] and r["matched"] == "Net" and not (r["missing"] or r["mismatched"]) and not r["full_unpickle"]
    r = roundtrip(save(tmp_path, {"model": m.state_dict(), "opt": torch.optim.SGD(m.parameters(), 0.1).state_dict(),
                                  "epoch": 3}), "torch", [m])
    assert r["ok"] and r["matched"] == "Net (key 'model')"
    r = roundtrip(save(tmp_path, {"model": m.state_dict(), "config": Config()}), "torch", [m])
    assert r["ok"] and r["full_unpickle"] and r["matched"] == "Net (key 'model')"


def test_roundtrip_mismatch(tmp_path):
    m = Net()
    sd = m.state_dict()
    del sd["head.weight"], sd["head.bias"]
    r = roundtrip(save(tmp_path, sd), "torch", [m])
    assert r["missing"] == ["head.bias", "head.weight"]
    r = roundtrip(save(tmp_path, {"model": m.state_dict(), "ema": Net(out=3).state_dict()}), "torch", [m])
    assert r["matched"] == "Net (key 'ema')" and "head.weight: saved (3, 16), model (4, 16)" in r["mismatched"]
    wrapped = {f"module._orig_mod.{k}": v for k, v in m.state_dict().items()}
    r = roundtrip(save(tmp_path, wrapped), "torch", [m])
    assert r["matched"] == "Net" and not (r["missing"] or r["mismatched"])


def test_roundtrip_unreadable(tmp_path):
    m = Net()
    p = save(tmp_path, m.state_dict())
    data = open(p, "rb").read()
    open(p, "wb").write(data[: len(data) // 2])
    r = roundtrip(p, "torch", [m])
    assert r["ok"] is False and r["error"]
    r = roundtrip(save(tmp_path, {"epoch": 3}), "torch", [m])
    assert r["ok"] and r["matched"] is None
