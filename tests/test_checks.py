from goodnight.checks import analyze_baseline


def step(i, loss, grads=None, none=(), nonfinite=(), opt=0):
    return {"i": i, "opt": opt, "t": 0.1 * i, "loss": loss, "grads": grads or {"a": [1.0, 0.0]},
            "none_grads": list(none), "nonfinite": list(nonfinite), "mem": None}


def result(status, steps, error=None):
    return {"probe": "baseline", "status": status, "startup_s": 1.0, "wall_s": 2.0, "steps": steps,
            "error": error, "side_effects": None}


def err(type_, message, where):
    return {"type": type_, "message": message, "where": where, "tail": "Traceback ..."}


def test_dead_param_needs_three_records_of_its_optimizer():
    steps = [step(i, 1.0, grads={"a": [1.0, 0.0], "head.weight": [0.0, 1.0]}) for i in range(3)]
    [f] = analyze_baseline(result("done", steps))
    assert (f.level, f.id) == ("FAIL", "dead_param") and "head.weight" in "".join(f.evidence)
    [short] = analyze_baseline(result("done", steps[:2]))
    assert (short.level, short.id) == ("UNSEEN", "dead_param_short")


def test_dead_check_needs_three_records():
    [f] = analyze_baseline(result("done", [step(0, 1.0), step(1, 1.0)]))
    assert (f.level, f.id) == ("UNSEEN", "dead_param_short")
    assert "3 steps per optimizer" in f.title and "saw 2" in f.title


def test_dead_param_is_per_optimizer():  # GAN: G's params are absent from D's records, not dead
    g = [step(i, 1.0, grads={"g.w": [1.0, 0.0]}, opt=0) for i in range(0, 6, 2)]
    d = [step(i, 1.0, grads={"d.w": [1.0, 0.0]}, opt=1) for i in range(1, 6, 2)]
    assert analyze_baseline(result("done", sorted(g + d, key=lambda s: s["i"]))) == []


def test_none_grad_every_step_is_dead():
    steps = [step(i, 1.0, grads={"a": [1.0, 0.0]}, none=("enc.weight",)) for i in range(3)]
    assert analyze_baseline(result("done", steps))[0].id == "dead_param"


def test_unused_output_is_unseen_not_a_fail():  # a pooler the pooling skips: runs, output dropped
    steps = [dict(step(i, 1.0, none=("pool.weight",)), dead_why={"pool.weight": "unused"}) for i in range(3)]
    [f] = analyze_baseline(result("done", steps))
    assert (f.level, f.id) == ("UNSEEN", "dead_param_unused") and "pool.weight" in "".join(f.evidence)


def test_detached_or_no_grad_output_stays_a_fail():
    for why in ("detached", "no_grad", "never_ran"):
        steps = [dict(step(i, 1.0, none=("enc.weight",)), dead_why={"enc.weight": w})
                 for i, w in enumerate(("unused", why, "unused"))]
        assert [(f.level, f.id) for f in analyze_baseline(result("done", steps))] == [("FAIL", "dead_param")]


def test_a_param_alive_once_is_not_dead():
    steps = [step(0, 1.0, grads={"a": [1.0, 0.0], "b": [0.5, 0.0]})] + \
            [step(i, 1.0, grads={"a": [1.0, 0.0], "b": [0.0, 1.0]}) for i in range(1, 4)]
    assert analyze_baseline(result("done", steps)) == []


def test_first_nonfinite_is_reported_once():
    steps = [step(0, 1.0), step(1, float("nan")), step(2, float("nan"))]
    [f] = analyze_baseline(result("done", steps))
    assert f.id == "nonfinite" and "step 1" in f.title


def test_nonfinite_gradient_names_the_parameter():
    steps = [step(0, 1.0), step(1, 1.0, nonfinite=("dec.bias",))]
    [f] = [x for x in analyze_baseline(result("done", steps)) if x.id == "nonfinite"]
    assert f.id == "nonfinite" and "dec.bias" in f.title + "".join(f.evidence)


def test_crash_blocked_timeout_and_no_steps():
    assert analyze_baseline(result("crashed", [], error=err("KeyError", "'x'", "t.py:4")))[0].where == "t.py:4"
    assert analyze_baseline(result("crashed", [], error=err("Blocked", "Hub call create_repo() blocked", None)))[0].id == "upload_blocked"
    assert analyze_baseline(result("timeout", []))[0].id == "probe_timeout"
    assert analyze_baseline(result("finished", []))[0].id == "no_steps"


def test_steps_before_a_crash_are_still_analyzed():
    steps = [step(i, 1.0, none=("head.weight",)) for i in range(3)]
    ids = {f.id for f in analyze_baseline(result("crashed", steps, error=err("KeyError", "'x'", "t.py:4")))}
    assert ids == {"crash", "dead_param"}


def test_cleanup_raised_after_stop_is_not_a_crash():
    e = err("OSError", "flush", "finally_raises.py:14") | {"during_stop": True}
    fs = analyze_baseline(result("done", [step(i, 1.0) for i in range(5)], e))
    assert [(f.level, f.id) for f in fs] == [("UNSEEN", "cleanup_raised")]
    assert "OSError: flush" in fs[0].title


def with_measures(steps, **measures):
    return result("done", steps) | {"measures": measures}


def test_initial_loss_warn():
    steps = [step(i, 1.0) for i in range(5)]
    ce = {"fn": "cross_entropy", "classes": 10, "smoothing": 0.0, "first": 9.0}
    [f] = analyze_baseline(with_measures(steps, loss_fn=ce))
    assert (f.level, f.id) == ("WARN", "initial_loss")
    assert "expected about ln 10 = 2.30 at initialization, got 9.00" in f.evidence
    for change in ({"first": 2.4}, {"smoothing": 0.1}, {"first": 0.3}):
        assert analyze_baseline(with_measures(steps, loss_fn=ce | change)) == []


def test_loader_bottleneck_warn():
    steps = [step(i, 1.0) for i in range(20)]
    slow = {"wait_s": [0.08] * 20, "step_s": [0.1] * 20}
    [f] = analyze_baseline(with_measures(steps, loader=slow))
    assert (f.level, f.id) == ("WARN", "loader_bottleneck")
    assert "the training loop waited for data 80% of the time (0.080 s of 0.100 s per step)" in f.evidence
    assert analyze_baseline(with_measures(steps, loader={"wait_s": [0.001] * 20, "step_s": [0.002] * 20})) == []


def test_input_checks_judged():
    steps = [step(i, 1.0) for i in range(5)]
    const = {"samples": 300, "constant": [{"arg": "x", "channel": 1, "value": 0.0}]}
    [f] = analyze_baseline(with_measures(steps, inputs=const))
    assert (f.level, f.id) == ("WARN", "constant_input") and "x channel 1" in f.title and "always 0" in f.title
    assert analyze_baseline(with_measures(steps, inputs=const | {"samples": 100})) == []
    [f] = analyze_baseline(with_measures(steps, leak=[{"arg": "x", "channel": 2, "r2": 0.99999999},
                                                      {"arg": "x", "channel": 3, "r2": 0.99999999},
                                                      {"arg": "x", "channel": 0, "r2": 0.2}]))
    assert f.id == "leak" and f.title == "Input x channels 2, 3 copy the target"
    assert "a linear map from channel 2 alone fits the target (R^2 = 1.000000)" in f.evidence
    # a persistence forecaster: the last lag predicts the next value very well, but not exactly
    assert analyze_baseline(with_measures(steps, leak=[{"arg": "x", "channel": 29, "r2": 0.9998}])) == []
    many = {"samples": 300, "constant": [{"arg": "x", "channel": c, "value": 0.0} for c in range(40)]}
    [f] = analyze_baseline(with_measures(steps, inputs=many))
    assert f.title == "Input x: 40 channels never varied in 300 samples (always 0): 0, 1, 2, 3, 4, 5, 6, 7, ..."
    [f] = analyze_baseline(with_measures(steps, train_eval={"rel_diff": 1.4, "batch": 2, "batchnorm": 1}))
    assert f.id == "train_eval" and "outputs differ by 140% between train() and eval() on the same batch (dropout off)" in f.evidence
    assert analyze_baseline(with_measures(steps, train_eval={"rel_diff": 1.4, "batch": 32, "batchnorm": 1})) == []
    assert analyze_baseline(with_measures(steps, train_eval={"rel_diff": 1.4, "batch": 2, "batchnorm": 0})) == []
    ones = {"samples": 300, "constant": [{"arg": "x", "channel": 8, "value": 1.0}]}  # alpha channel, bias column
    assert analyze_baseline(with_measures(steps, inputs=ones)) == []
    fs = analyze_baseline(with_measures(steps, tail={"checked": 64, "nonfinite": [98, 97],
                                                     "errors": [{"index": 99, "type": "ValueError", "message": "bad file"}]}))
    assert [(f.level, f.id) for f in fs] == [("FAIL", "tail_error"), ("WARN", "tail_nonfinite")]
    assert fs[0].title == "Sample 99 of the training dataset fails to load: ValueError: bad file"
    [f] = analyze_baseline(with_measures(steps, tail={"skipped": "iterable dataset"},
                                         leak={"skipped": "no target seen in a loss function"}))
    assert (f.level, f.id) == ("UNSEEN", "not_checked")
    assert f.title == "Not checked: data tail (iterable dataset), leak (no target seen in a loss function)"


def overfit(losses, lr_rising=False):
    steps = [step(i, l) for i, l in enumerate(losses)]
    return {"probe": "overfit", "status": "done", "steps": steps, "error": None, "measures": {"lr_rising": lr_rising}}


def test_overfit_judgement():
    from goodnight.checks import analyze
    falling = [2.3 * (0.97 ** i) for i in range(200)]
    assert analyze(overfit(falling)) == []
    [f] = analyze(overfit([2.3] * 195 + [2.29] * 5))
    assert (f.level, f.id) == ("WARN", "cannot_overfit")
    assert "loss went from 2.300 to 2.290 in 200 steps on one repeated batch" in f.evidence
    [f] = analyze(overfit([2.3] * 200, lr_rising=True))
    assert (f.level, f.id) == ("UNSEEN", "overfit_warmup")
    [f] = analyze(overfit([-1.0] + [2.3] * 199))
    assert (f.level, f.id) == ("UNSEEN", "overfit_not_applicable")
    [f] = analyze(overfit([2.3] * 10))
    assert (f.level, f.id) == ("UNSEEN", "overfit_short")


def test_short_epoch_crash_is_the_users_only_after_an_epoch_ended():
    from goodnight.checks import analyze

    def crashed(etype, cut_ends):
        return {"probe": "short_epoch", "status": "crashed", "steps": [step(i, 1.0) for i in range(3)],
                "error": {"type": etype, "message": "boom", "where": "train.py:9", "traceback": ""},
                "measures": {"epochs": 1, "ended_by": "crashed", "roundtrip": [], "cut_ends": cut_ends}}

    [f] = [f for f in analyze(crashed("KeyError", 1)) if f.id == "crash"]
    assert f.level == "FAIL"
    for etype, ends in (("KeyError", 0), ("StopIteration", 1)):
        fs = analyze(crashed(etype, ends))
        assert [(f.level, f.id) for f in fs] == [("UNSEEN", "short_epoch_inconclusive")], fs
        assert fs[0].title.startswith(f"The script crashed after goodnight shortened its epochs: {etype}: boom")


MB = 2**20


def timed(n, dt):
    return [step(i, 1.0) | {"t": dt * i} for i in range(n)]


def test_memory_judgement():
    grow = [[i, 2**30 + 4 * MB * i] for i in range(50)]
    mem = {"kind": "cuda", "series": grow, "limit": 16 * 2**30}
    known = {"total": 100000, "total_from": "OneCycleLR"}
    [f] = analyze_baseline(with_measures(timed(50, 1.2), memory=mem, schedule=known, train_len=16))
    assert (f.level, f.id) == ("FAIL", "memory_runs_out") and f.title == "Memory runs out around step 3840 of 100000"
    # no epoch length (a custom loop, an IterableDataset): a list freed every epoch cannot be ruled out
    [f] = analyze_baseline(with_measures(timed(50, 1.2), memory=mem, schedule=known))
    assert (f.level, f.id) == ("WARN", "memory_grows")
    assert f.title == "Memory runs out around step 3840 of 100000, unless it is freed at the end of each epoch"
    assert "grows 4.0 MB per optimizer step (R^2 = 1.000)" in f.evidence
    [f] = analyze_baseline(with_measures(timed(50, 1.2), memory=mem, schedule={"total": None}))
    assert (f.level, f.id) == ("WARN", "memory_grows") and "at this rate memory runs out after 1h15m" in f.title
    assert analyze_baseline(with_measures(timed(50, 1.2), memory=mem, schedule={"total": 3000})) == []
    small = {"kind": "rss", "series": [[i, 2**30 + 100_000 * i] for i in range(50)], "limit": 2**31}
    assert analyze_baseline(with_measures(timed(50, 1.2), memory=small, schedule=known)) == []
    warmup = {"kind": "rss", "series": [[i, 2**30 + (i * 50 * MB if i < 10 else 500 * MB)] for i in range(50)],
              "limit": 2**33}
    assert analyze_baseline(with_measures(timed(50, 1.2), memory=warmup, schedule=known)) == []


def test_scaler_judgement():
    def series(drops, n=50, s=65536.0):
        out = []
        for i in range(n):
            after = s / 2 if i in drops else s
            out.append([i, s, after])
            s = after
        return out

    assert analyze_baseline(with_measures(timed(50, 0.1), scaler=series({1, 2, 4}))) == []
    [f] = analyze_baseline(with_measures(timed(50, 0.1), scaler=series({12, 15, 19, 24})))
    assert (f.level, f.id) == ("WARN", "scaler_falling")
    assert "GradScaler scale fell from 65536 to 4096 after step 10: fp16 values overflow more and more" in f.evidence
    [f] = analyze_baseline(with_measures(timed(50, 0.1), scaler=series(set(range(1, 18)))))
    assert f.id == "scaler_falling"
    # a short growth interval: the scale doubles, overflows once and halves, again and again; it does not fall
    wave = [[i, 65536.0 * (2 if i % 8 == 7 else 1), 65536.0 * (2 if i % 8 == 6 else 1)] for i in range(50)]
    assert sum(r[2] < r[1] for r in wave if r[0] >= 10) >= 5
    assert analyze_baseline(with_measures(timed(50, 0.1), scaler=wave)) == []


def test_fp16_judgement():
    rows = [{"where": "train.py:30", "op": "linear", "max": 41000.0}, {"where": "train.py:31", "op": "relu", "max": 900.0}]
    [f] = analyze_baseline(with_measures(timed(5, 0.1), fp16_max=rows))
    assert (f.level, f.id, f.where) == ("WARN", "fp16_near_limit", "train.py:30")
    assert "float16 values reach 41000 at train.py:30 (linear); float16 overflows at 65504" in f.evidence


def test_memory_within_one_epoch_is_a_warning():
    """Memory that grows inside an epoch may be freed at its end (predictions kept for an epoch metric)."""
    grow = [[i, 2**30 + 4 * MB * i] for i in range(50)]
    mem = {"kind": "cuda", "series": grow, "limit": 16 * 2**30}
    known = {"total": 100000, "total_from": "OneCycleLR"}
    [f] = analyze_baseline(with_measures(timed(50, 1.2), memory=mem, schedule=known, train_len=2000))
    assert (f.level, f.id) == ("WARN", "memory_grows")
    assert "unless it is freed at the end of each epoch (2000 steps)" in f.title
    [f] = analyze_baseline(with_measures(timed(50, 1.2), memory=mem, schedule=known, train_len=16))
    assert (f.level, f.id) == ("FAIL", "memory_runs_out")  # grew across 3 epoch ends: not freed per epoch
    [f] = analyze_baseline(with_measures(timed(50, 1.2), memory=mem, schedule=known, train_len=3000))
    assert (f.level, f.id) == ("WARN", "memory_grows")
    [f] = analyze_baseline(with_measures(timed(50, 1.2), memory=mem, schedule=known, train_len=3900))
    assert (f.level, f.id) == ("FAIL", "memory_runs_out")  # runs out inside the first epoch: certain


def test_timeout_names_the_probe_and_no_checkpoint_line():
    from goodnight.checks import analyze
    [f] = analyze({"probe": "short_epoch", "status": "timeout", "steps": [{"i": 0}] * 7, "measures": {}})
    assert (f.id, f.title) == ("probe_timeout", "The short epoch probe ran out of time after 7 steps; later steps were not checked")
    [f] = [g for g in analyze_baseline({"status": "timeout", "steps": [], "measures": {}}) if g.id == "probe_timeout"]
    assert f.title.startswith("The baseline probe ran out of time")


def test_input_named_input_is_not_doubled():
    from goodnight.checks import _leak
    [f] = _leak({"leak": [{"arg": "input", "channel": 3, "r2": 1.0}]})
    assert f.title == "Input channel 3 copies the target"


def test_same_crash_by_type_and_place():
    from goodnight.findings import Finding
    from goodnight.session import _same_crash
    a = Finding("FAIL", "crash", "The script crashed: RuntimeError: shape [4, 3] is invalid", (), "train.py:9")
    b = Finding("FAIL", "crash", "The script crashed at the end of an epoch: RuntimeError: shape [2, 3] is invalid", (), "train.py:9")
    assert _same_crash(a, b) and not _same_crash(a, Finding("FAIL", "crash", a.title, (), "train.py:10"))


def test_checkpoint_path_shown_from_the_working_folder(tmp_path, monkeypatch):
    from goodnight.checks import analyze
    monkeypatch.chdir(tmp_path)
    row = {"path": str(tmp_path / "ckpt/last.pt"), "ok": False, "error": "EOFError"}
    [f] = [g for g in analyze({"probe": "short_epoch", "status": "done", "steps": [], "measures": {"roundtrip": [row]}})
           if g.id == "ckpt_unreadable"]
    assert f.title == "Checkpoint ckpt/last.pt does not load back: EOFError"


def test_detach_is_seen_after_the_detached_tensor_is_freed():
    # enc(x).detach() frees enc's output; a later tensor takes its id and must not erase the detach
    import torch
    from goodnight.instruments import Recorder, StopProbe

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.enc, self.dec = torch.nn.Linear(8, 8), torch.nn.Linear(8, 1)

        def forward(self, x):
            return self.dec(self.enc(x).detach())

    torch.manual_seed(0)
    model, x = Net(), torch.randn(4, 8)
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    rec = Recorder(3)
    try:
        with rec:
            for _ in range(5):
                loss = model(x).pow(2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
    except StopProbe:
        pass
    assert [r["dead_why"] for r in rec.steps] == [{"enc.weight": "detached", "enc.bias": "detached"}] * 3
