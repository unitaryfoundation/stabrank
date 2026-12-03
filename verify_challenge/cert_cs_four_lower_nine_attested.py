"""Attested lower bound for four copies of CS, using the complete checked-out payload."""
from pathlib import Path
import subprocess
import sys

if not __debug__:
    raise RuntimeError("Python assertions must be enabled.")
module = Path(__file__).resolve().parents[1] / "research/cs_four_lower_nine/verify_nine.py"
raise SystemExit(subprocess.call([sys.executable, str(module), "--mode", "attested"]))
