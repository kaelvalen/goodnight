import math

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, IterableDataset

from goodnight.post import channel_ranges, leak, tail, train_eval


def test_channel_ranges_dims():
    assert len(channel_ranges(torch.randn(4, 3, 5, 5))[0]) == 3
    lo, hi = channel_ranges(torch.tensor([[1.0, 5.0], [2.0, 5.0]]))
    assert lo == [1.0, 5.0] and hi == [2.0, 5.0]
    assert channel_ranges(torch.randn(4)) == ([], [])


def test_leak_finds_copied_channel():
    torch.manual_seed(0)
    y = torch.randn(64, 8, 8)
    x = torch.randn(64, 4, 8, 8)
    x[:, 2] = 0.5 * y + 1
    rows = {r["channel"]: r["r2"] for r in leak({"x": x}, y)}
    assert rows[2] > 0.999 and all(rows[c] < 0.1 for c in (0, 1, 3))
    tab = torch.randn(256, 6)
    target = tab[:, 3].clone()
    assert [r["channel"] for r in leak({"x": tab}, target) if r["r2"] > 0.99] == [3]
    assert leak({"x": x}, x) == {"skipped": "target is the input"}


class Fresh(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bn = torch.nn.BatchNorm1d(4, momentum=0.0)

    def forward(self, x):
        return self.bn(x)


class Drop(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(4, 4)
        self.drop = torch.nn.Dropout(0.5)

    def forward(self, x):
        return self.drop(self.lin(x))


class FunctionalDrop(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(4, 4)

    def forward(self, x):
        return F.dropout(self.lin(x), 0.5, self.training)


def test_train_eval():
    x = torch.randn(16, 4)
    assert train_eval(Drop(), (x,), {})["rel_diff"] < 1e-6
    te = train_eval(Fresh(), (torch.randn(16, 4) + 5,), {})
    assert te["rel_diff"] > 0.9 and te["batch"] == 16 and te["batchnorm"] == 1
    assert train_eval(FunctionalDrop(), (x,), {}) == {"skipped": "train mode output is random"}


class Data(Dataset):
    def __len__(self):
        return 100

    def __getitem__(self, i):
        if i == 99:
            raise ValueError("bad file\nsecond line")
        return torch.tensor([math.nan if i == 98 else float(i)]), i


class Stream(IterableDataset):
    def __iter__(self):
        yield torch.zeros(1)


def test_tail_reports_bad_samples():
    t = tail(Data(), 16, 30)
    assert t["errors"][0] == {"index": 99, "type": "ValueError", "message": "bad file"}
    assert 98 in t["nonfinite"] and t["checked"] == 16
    assert tail(Stream(), 16, 30) == {"skipped": "iterable dataset"}


def test_train_eval_skips_nonfinite_output():
    m = torch.nn.Linear(4, 4)
    with torch.no_grad():
        m.weight.fill_(float("nan"))
    assert train_eval(m, (torch.randn(2, 4),), {}) == {"skipped": "model output is not finite"}


def test_train_eval_keeps_the_modes_the_user_set():
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.BatchNorm1d(8), torch.nn.Linear(8, 2))
    model.train()
    for _ in range(3):
        model(torch.randn(16, 4) + 3)
    model[1].eval()  # frozen on purpose for tiny batches
    modes = [m.training for m in model.modules()]
    model.eval()  # the script ended in eval mode
    te = train_eval(model, (torch.randn(2, 4),), {}, modes)
    assert te["rel_diff"] < 1e-6, te
