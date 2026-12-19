from pathlib import Path

import torch

from goodnight.watch import ClampWatch

HERE = [str(Path(__file__).parent)]


def sites(fn):
    watch = ClampWatch(HERE)
    with watch:
        fn()
    return watch.sites


def test_clamp_watch_measures_saturation():
    torch.manual_seed(0)
    x = torch.randn(1000, requires_grad=True)
    [(where, row)] = sites(lambda: x.clamp(-0.1, 0.1)).items()
    assert where.startswith("test_watch.py:") and 0.88 < row["saturated"] / row["elements"] < 0.96
    assert row["bounds"] == "[-0.1, 0.1]"
    [row] = sites(lambda: torch.clamp(x, min=0)).values()
    assert 0.4 < row["saturated"] / row["elements"] < 0.6 and row["bounds"] == "[0, inf]"


def test_clamp_watch_ignores_data_and_eval_and_masking():
    x = torch.randn(100)
    assert sites(lambda: x.clamp(0, 1)) == {}
    w = torch.randn(100, requires_grad=True)

    def no_grad():
        with torch.no_grad():
            w.clamp(0, 1)
    assert sites(no_grad) == {}
    mask = torch.rand(10, 10) > 0.5
    assert sites(lambda: torch.randn(10, 10, requires_grad=True).masked_fill(mask, float("-inf")).softmax(-1)) == {}
