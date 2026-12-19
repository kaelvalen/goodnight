import pytest
import torch
from conftest import run_goodnight
from torch.utils.data import DataLoader, TensorDataset

from goodnight.taps import LoaderTap


def test_validation_loader_is_not_the_training_loader():
    """A validation loader built like the training one (same class, batch size, sampler) is another loader."""
    train = DataLoader(TensorDataset(torch.randn(640, 3)), batch_size=64)
    val = DataLoader(TensorDataset(torch.randn(128, 3)), batch_size=64)
    tap = LoaderTap()
    tap.install()
    try:
        next(iter(train))
        tap.mark_training_loader()
        for _ in val:
            pass
    finally:
        tap.remove()
    assert tap.lengths[tap.train_loader_id] == 10 and tap.epochs == 1


def test_hf_trainer(script):
    pytest.importorskip("transformers")
    s = script("healthy_hf_trainer.py")
    old = s.parent / "out/checkpoint-500"
    old.mkdir(parents=True)
    (old / "trainer_state.json").write_text('{"from": "last night"}')
    before = {p: p.read_bytes() for p in s.parent.rglob("*") if p.is_file()}
    proc, rep = run_goodnight(str(s))
    assert not [f for f in rep["findings"] if f["level"] in ("FAIL", "WARN")], proc.stdout
    assert rep["probes"]["baseline"]["schedule"]["total_from"] == "HF Trainer", rep["probes"]["baseline"]["schedule"]
    after = {p: p.read_bytes() for p in before}
    assert after == before


def test_lightning(script):
    pytest.importorskip("lightning")
    proc, rep = run_goodnight(str(script("healthy_lightning.py")))
    assert not [f for f in rep["findings"] if f["level"] in ("FAIL", "WARN")], proc.stdout
    assert rep["probes"]["baseline"]["schedule"]["total_from"] == "Lightning Trainer"
    rows = rep["probes"]["short_epoch"]["roundtrip"]
    assert rows and rows[0]["path"].endswith(".ckpt") and rows[0]["matched"], rows
