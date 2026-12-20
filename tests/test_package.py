import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent


def test_plugin_manifests_name_the_skill():
    market = json.loads((ROOT / ".claude-plugin/marketplace.json").read_text())
    plugin = json.loads((ROOT / ".claude-plugin/plugin.json").read_text())
    assert market["name"] == plugin["name"] == "goodnight"
    assert [p["name"] for p in market["plugins"]] == ["goodnight"]
    head = (ROOT / "skills/goodnight/SKILL.md").read_text().split("---")[1]
    fields = dict(line.split(": ", 1) for line in head.strip().splitlines())
    assert fields["name"] == "goodnight" and len(fields["description"]) > 80


def test_version():
    import goodnight
    proc = subprocess.run([sys.executable, "-m", "goodnight.cli", "--version"], capture_output=True, text=True)
    assert proc.returncode == 0 and proc.stdout.strip() == f"goodnight {goodnight.__version__}"


@pytest.mark.slow
def test_wheel_holds_the_demo_and_no_tests(tmp_path):
    subprocess.run(["uv", "build", "--wheel", "--out-dir", str(tmp_path)], cwd=ROOT, check=True, capture_output=True)
    [wheel] = tmp_path.glob("*.whl")
    names = zipfile.ZipFile(wheel).namelist()
    assert "goodnight/demo/lr_peak.py" in names and "goodnight/demo/__init__.py" in names
    assert not [n for n in names if n.startswith("tests/") or "/tests/" in n]


def test_cli_starts_without_torch():
    """goodnight's own process never trains: importing torch there costs a second and prints torch's warnings."""
    code = "import sys, goodnight.cli; print('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout.strip() == "False"
