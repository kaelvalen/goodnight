from goodnight.trends import fit_line


def test_fit_line():
    slope, icept, r2 = fit_line(list(range(10, 50)), [100 + 4 * x for x in range(10, 50)])
    assert abs(slope - 4) < 1e-9 and abs(icept - 100) < 1e-6 and abs(r2 - 1) < 1e-9
    noisy = [1000 + (7 if x % 2 else -7) for x in range(10, 50)]
    slope, _, r2 = fit_line(list(range(10, 50)), noisy)
    assert abs(slope) < 0.5 and r2 < 0.1
