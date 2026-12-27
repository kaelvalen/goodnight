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


def test_nan_watch_points_at_birth():
    import pytest

    from goodnight.instruments import StopProbe
    from goodnight.watch import NanWatch
    watch = NanWatch(HERE, lambda: 7)
    x = torch.full((4,), 100.0)
    with pytest.raises(StopProbe):
        with watch:
            y = x.exp()  # line A: inf
            y - y  # line B: NaN
    assert watch.first_inf["op"] == "exp" and watch.first_inf["where"] == f"test_watch.py:{LINE_A}"
    assert watch.origin == {"kind": "nan", "op": "sub", "where": f"test_watch.py:{LINE_A + 1}", "step": 7,
                            "phase": "forward"}


LINE_A = test_nan_watch_points_at_birth.__code__.co_firstlineno + 9


def test_nan_watch_ignores_masking_and_inherited_nan():
    from goodnight.watch import NanWatch
    watch = NanWatch(HERE, lambda: 0)
    mask = torch.zeros(4, 4, dtype=torch.bool)
    mask[:, 0] = True
    with watch:
        torch.randn(4, 4).masked_fill(mask, float("-inf")).softmax(-1)
        torch.tensor([float("nan"), 1.0]) * 2
    assert watch.origin is None and watch.first_inf is None


def test_nan_watch_ignores_unfilled_memory():
    """nn.Linear allocates with torch.empty: stale NaN or inf there must not stop the search for the origin."""
    from goodnight.watch import NanWatch

    def stale(*size):
        return torch.tensor([float("nan"), float("inf")])
    stale.__name__ = "empty"
    watch = NanWatch(HERE, lambda: 0)
    out = watch.__torch_function__(stale, (), (2,))
    assert out.isnan().any() and watch.origin is None and watch.first_inf is None


def test_fp16_max():
    watch = ClampWatch(HERE)
    with watch:
        y = torch.full((4,), 20000.0, dtype=torch.half) * 1.5
        z = torch.ones(3) * 2  # float32: not recorded
    row = max(watch.fp16_rows(), key=lambda r: r["max"])
    assert row["where"].startswith("test_watch.py:") and row["max"] >= 16376 and row["op"] == "mul"


def test_fp16_masks_are_not_values():
    """Attention masks fill with -inf or finfo(fp16).min: written, not computed, so not near overflow."""
    watch = ClampWatch(HERE)
    with watch:
        scores = torch.randn(2, 4, 4).half()
        mask = torch.ones(4, 4, dtype=torch.bool).triu(1)
        a = scores.masked_fill(mask, float("-inf")).softmax(-1)
        b = torch.full((4, 4), torch.finfo(torch.float16).min, dtype=torch.half)
        c = (scores + b.triu(1)).float()
        d = torch.where(mask, torch.tensor(float("-inf"), dtype=torch.half), scores)
    assert all(r["max"] < 100 for r in watch.fp16_rows()), watch.fp16_rows()
