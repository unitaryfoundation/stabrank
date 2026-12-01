"""Unitary Foundation lower-bound entry point. The research files are installed beside it."""
from pathlib import Path
import subprocess
import sys


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    driver = root / "research" / "cs_cube_lower_six" / "code" / "cert_cs3_six.py"
    raise SystemExit(subprocess.call([sys.executable, str(driver), *sys.argv[1:]]))
