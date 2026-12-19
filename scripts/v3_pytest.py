"""Run the Pilot v3 CPU unit tests inside a Slurm CPU job (writes a junit xml + summary into results/pilot_v3/audit)."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
out = ROOT / "results" / "pilot_v3" / "audit"
out.mkdir(parents=True, exist_ok=True)
args = sys.argv[1:] or [str(ROOT / "tests" / "test_v3.py")]
sys.exit(pytest.main(["-q", "-p", "no:cacheprovider", f"--junitxml={out / 'pytest_cpu.xml'}", *args]))
