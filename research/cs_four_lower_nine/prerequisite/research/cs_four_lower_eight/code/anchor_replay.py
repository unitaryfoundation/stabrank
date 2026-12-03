"""Recompute the seven-term necessary pools, per-score orbit masses, and controls."""
from pathlib import Path
import subprocess
import sys

here = Path(__file__).resolve().parent
for command in (("anchor_census.py","--physical"),("anchor_orbits.py",),("anchor_controls.py",)):
    subprocess.run([sys.executable,here/command[0],*command[1:]],check=True)
