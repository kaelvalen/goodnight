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


def test_roundtrip_root_is_a_submodule(tmp_path):
    """model.rollout() calls self.net(...) directly: the root goodnight sees is the inner network."""
    class Outer(torch.nn.Module):
        def __init__(self, out=4):
            super().__init__()
            self.net = Net(out=out)
            self.scale = torch.nn.Parameter(torch.ones(1))

    outer = Outer()
    r = roundtrip(save(tmp_path, {"state_dict": outer.state_dict(), "epoch": 1}), "torch", [outer.net])
    assert r["matched"] == "Net (key 'state_dict', under 'net.')" and not (r["missing"] or r["mismatched"])
    r = roundtrip(save(tmp_path, {"state_dict": Outer(out=3).state_dict()}), "torch", [outer.net])
    assert "head.weight: saved (3, 16), model (4, 16)" in r["mismatched"]


def test_roundtrip_sibling_submodules_with_the_same_keys(tmp_path):
    class Two(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.perceive = torch.nn.Linear(8, 16)
            self.update = torch.nn.Linear(16, 4)

    two = Two()
    p = save(tmp_path, {"state_dict": two.state_dict()})
    for sub in (two.perceive, two.update):
        r = roundtrip(p, "torch", [sub])
        assert r["matched"] and not (r["missing"] or r["mismatched"]), r


def test_roundtrip_picks_the_model_that_fits(tmp_path):
    g = torch.nn.Sequential(torch.nn.Linear(16, 64), torch.nn.ReLU(), torch.nn.Linear(64, 8))
    d = torch.nn.Sequential(torch.nn.Linear(32, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1))
    r = roundtrip(save(tmp_path, g.state_dict()), "torch", [g, d])
    assert not (r["missing"] or r["mismatched"]), r
    r = roundtrip(save(tmp_path, g.state_dict()), "torch", [d, g])
    assert not (r["missing"] or r["mismatched"]), r


def test_roundtrips_follow_moves_and_skip_removed_files(tmp_path):
    from goodnight.runner import _roundtrips
    m = Net()
    p = save(tmp_path, m.state_dict(), "last.pt")
    gone = str(tmp_path / "rotated.pt")
    rows = _roundtrips([{"real": "/w/rotated.pt", "target": gone, "kind": "torch"},
                        {"real": "/w/last.pt", "target": p, "kind": "torch"}], [m])
    assert [(r["path"], r["ok"]) for r in rows] == [("/w/last.pt", True)]


class Config:  # a pickled object: loading it runs the unpickler, which a downloaded file must not reach
    lr = 0.1


def test_from_checkpoint_loads_weights_only(tmp_path):
    from goodnight.ckpt import load_into, read
    model = torch.nn.Linear(4, 2)
    torch.save({"model": torch.nn.Linear(4, 2).state_dict()}, tmp_path / "w.pt")
    assert load_into(read(str(tmp_path / "w.pt")), model) == "Linear (key 'model')"
    torch.save({"model": model.state_dict(), "cfg": Config()}, tmp_path / "full.pt")
    try:
        read(str(tmp_path / "full.pt"))
    except ValueError as e:
        assert "weights only" in str(e) and "Config" in str(e)
    else:
        raise AssertionError("a pickled object was unpickled")
