import subprocess
import sys

import pytest


@pytest.mark.slow
def test_demo_stops_five_and_lists_the_sixth(tmp_path):
    proc = subprocess.run([sys.executable, "-m", "goodnight.cli", "demo"], cwd=tmp_path, capture_output=True, text=True,
                          timeout=1200)
    last = "goodnight stopped 5 of 6 runs before bed, and listed the code it could not reach in step_gated.py"
    assert proc.returncode == 0 and proc.stdout.rstrip().endswith(last), proc.stdout + proc.stderr
    assert proc.stdout.count("Safe to sleep.") == 1  # only step_gated.py, whose problem is code no probe can reach
    assert "lr_peak.py: Stable for the first thousand steps" in proc.stdout
    assert list(tmp_path.iterdir()) == []
