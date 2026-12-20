import subprocess
import sys

import pytest


@pytest.mark.slow
def test_demo_catches_all(tmp_path):
    proc = subprocess.run([sys.executable, "-m", "goodnight.cli", "demo"], cwd=tmp_path, capture_output=True, text=True,
                          timeout=1200)
    assert proc.returncode == 0 and proc.stdout.rstrip().endswith("goodnight caught 6 of 6"), proc.stdout + proc.stderr
    assert "lr_peak.py: Stable for the first thousand steps" in proc.stdout
    assert list(tmp_path.iterdir()) == []
