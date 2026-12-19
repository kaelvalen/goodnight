from goodnight.forecast import disk, forecast, judge

GB = 2**30


def steps(n, dt):
    return [{"i": i, "t": dt * i} for i in range(n)]


def test_forecast_cadence():
    saves = [{"real": "/w/last.pt", "step": s, "size": 10} for s in (10, 20, 30, 40)]
    fc = forecast(steps(50, 0.5), saves, None, {"total": 1000, "total_from": "OneCycleLR"}, train_len=None)
    assert fc["ckpt_every_s"] == 5.0 and fc["eta_s"] == 500.0 and fc["total_from"] == "OneCycleLR"
    short = {"saves": [{"real": "/w/last.pt", "step": 3, "size": 10}, {"real": "/w/last.pt", "step": 6, "size": 10}],
             "epochs": 2}
    fc = forecast(steps(50, 0.5), [], short, {"total": 1000}, train_len=400)
    assert fc["ckpt_every_s"] == 200.0
    fc = forecast(steps(50, 0.5), [], {"saves": [], "epochs": 2}, {"total": None}, train_len=400)
    assert fc["ckpt_every_s"] is None and fc["eta_s"] is None


def test_work_at_risk():
    hour = 3600
    def fc(eta, every):
        return {"total": 10000, "total_from": "OneCycleLR", "step_s": 1.0, "eta_s": eta, "ckpt_every_s": every}
    [f] = judge(fc(5 * hour, 3 * hour), None)
    assert (f.level, f.id) == ("WARN", "work_at_risk") and f.title == "If the run dies, up to 3h00m of work is lost"
    assert "checkpoints every 3h00m of a 5h00m run" in f.evidence
    [f] = judge(fc(5 * hour, None), None)
    assert f.id == "work_at_risk" and "goodnight saw no checkpoint" in f.evidence[0]
    assert judge(fc(5 * hour, 20 * 60), None) == []
    assert judge(fc(20 * 60, None), None) == []
    [f] = judge({"total": None, "total_from": None, "step_s": 1.0, "eta_s": None, "ckpt_every_s": None}, None)
    assert (f.level, f.id) == ("UNSEEN", "run_length_unknown")
    assert f.title == "The run's length is unknown: pass --steps N for an ETA and the checkpoint risk"


def test_disk():
    per_epoch = [{"real": f"/w/epoch_{n}.pt", "size": 2 * GB, "exists": True} for n in range(2)]
    d = disk(per_epoch, epochs=2, total_epochs=40, free=31 * GB)
    assert d == {"per_epoch": 2 * GB, "need": 76 * GB, "free": 31 * GB}
    [f] = judge({"total": 400, "total_from": "--steps", "step_s": 1.0, "eta_s": 400.0, "ckpt_every_s": 10.0}, d)
    assert (f.level, f.id) == ("WARN", "disk_runs_out")
    assert f.title == "Checkpoints need about 76 GB more by the end of the run; 31 GB are free"
    last = [{"real": "/w/last.pt", "size": 2 * GB, "exists": True}] * 2
    assert disk(last, epochs=2, total_epochs=40, free=31 * GB) is None
    rotated = [{"real": f"/w/epoch_{n}.pt", "size": 2 * GB, "exists": n == 1} for n in range(2)]
    assert disk(rotated, epochs=2, total_epochs=40, free=31 * GB) is None
