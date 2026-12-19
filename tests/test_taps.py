import time

import pytest
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, TensorDataset

from goodnight.taps import LoaderTap, LossTap


class Slow(Dataset):
    def __len__(self):
        return 40

    def __getitem__(self, i):
        time.sleep(0.01)
        return torch.tensor([float(i)])


class Tokens(Dataset):
    def __len__(self):
        return 12

    def __getitem__(self, i):
        return {"input_ids": torch.arange(6) + i, "attention_mask": torch.ones(6, dtype=torch.bool),
                "labels": torch.tensor(i % 3)}


@pytest.fixture
def tap():
    t = LoaderTap()
    t.install()
    yield t
    t.remove()


def test_loader_tap_times_waits(tap):
    it = iter(DataLoader(Slow(), batch_size=4))
    for _ in range(3):
        next(it)
        tap.close_step()
    assert len(tap.wait_s) == 3 and all(w >= 0.035 for w in tap.wait_s)


def test_loader_tap_cut_and_repeat(tap):
    loader = DataLoader(TensorDataset(torch.randn(40, 2)), batch_size=4, shuffle=True)
    tap.mode, tap.cut_batches = "cut", 2
    assert len(loader) == 10 and len(list(loader)) == 2  # the length stays real
    tap.mode = "repeat"
    batches = list(loader)
    assert len(loader) == 10 and len(batches) == 10
    assert all(torch.equal(b[0], batches[0][0]) for b in batches)


@pytest.mark.parametrize("mode", ["plain", "cut", "repeat"])
def test_loader_tap_handles_dict_batches(tap, mode):
    tap.mode, tap.cut_batches = mode, 2
    batches = list(DataLoader(Tokens(), batch_size=4))
    assert batches and set(batches[0]) == {"input_ids", "attention_mask", "labels"}


def test_loader_tap_counts_epochs_of_the_training_loader(tap):
    seen = []
    tap.on_new_epoch = seen.append
    train, other = DataLoader(TensorDataset(torch.randn(8, 2)), batch_size=4), DataLoader(TensorDataset(torch.randn(8, 2)))
    next(iter(train))
    tap.mark_training_loader()
    for _ in range(2):
        list(train)
        list(other)
    assert tap.epochs == 3 and seen == [2, 3] and tap.datasets[tap.train_loader_id] is train.dataset


def test_loss_tap_cross_entropy():
    tap = LossTap(lambda: 0)
    tap.install()
    try:
        logits, y = torch.randn(8, 5, requires_grad=True), torch.randint(0, 5, (8,))
        torch.nn.CrossEntropyLoss(label_smoothing=0.1)(logits, y)
        F.cross_entropy(logits, y)
        F.mse_loss(logits, torch.zeros(8, 5))
        with torch.no_grad():
            F.cross_entropy(logits, y)  # eval loop: ignored
    finally:
        tap.remove()
    a, b, c = tap.calls
    assert (a["fn"], a["classes"], a["smoothing"]) == ("cross_entropy", 5, 0.1)
    assert (b["classes"], b["smoothing"]) == (5, 0.0) and abs(b["value"] - F.cross_entropy(logits, y).item()) < 1e-6
    assert (c["fn"], c["classes"]) == ("mse_loss", None)
    assert len(tap.calls) == 3 and tap.last_target is not y  # last call was mse with zeros
    assert F.cross_entropy is not None and "goodnight" not in getattr(F.cross_entropy, "__module__", "")


def test_loader_rebuilt_every_epoch_is_one_training_loader(tap):
    """for epoch ...: for xb in DataLoader(TensorDataset(x), ...): a new loader each epoch."""
    x = torch.randn(32, 2)
    seen = []
    tap.on_new_epoch = seen.append
    tap.mode = "repeat"
    batches = []
    for epoch in range(3):
        for (xb,) in DataLoader(TensorDataset(x), batch_size=4, shuffle=True):
            batches.append(xb)
            tap.mark_training_loader()
    assert all(torch.equal(b, batches[0]) for b in batches) and len(batches) == 24
    assert tap.epochs == 3 and seen == [2, 3]
    list(DataLoader(TensorDataset(x), batch_size=8))  # a validation loader: not the training one
    assert tap.epochs == 3


def test_cut_keeps_the_real_length_and_counts_cut_ends(tap):
    x = torch.randn(64, 2)
    loader = DataLoader(TensorDataset(x), batch_size=4)
    tap.mode, tap.cut_batches = "cut", 3
    assert len(loader) == 16  # `len(loader) // 10` must not become 0
    for _ in loader:
        tap.mark_training_loader()
    assert tap.cut_ends == 1


def test_repeat_hands_out_a_fresh_container(tap):
    x = torch.randn(32, 2)

    class Dicts(torch.utils.data.Dataset):
        def __len__(self):
            return 32

        def __getitem__(self, i):
            return {"x": x[i], "labels": torch.tensor(i % 2)}

    tap.mode = "repeat"
    for batch in DataLoader(Dicts(), batch_size=4):
        tap.mark_training_loader()
        batch.pop("labels")  # HF style
