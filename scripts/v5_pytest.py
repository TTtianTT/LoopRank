"""Run the Pilot v5 (and v4 / v3 regression) CPU unit tests inside a Slurm CPU job; junit xml + log in results/pilot_v5/audit."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
out = ROOT / "results" / "pilot_v5" / "audit"
out.mkdir(parents=True, exist_ok=True)
args = sys.argv[1:] or [str(ROOT / "tests" / "test_v5.py"), str(ROOT / "tests" / "test_v4.py"), str(ROOT / "tests" / "test_v3.py")]
sys.exit(pytest.main(["-q", "-p", "no:cacheprovider", "-rf", f"--junitxml={out / 'pytest_cpu.xml'}", *args]))
