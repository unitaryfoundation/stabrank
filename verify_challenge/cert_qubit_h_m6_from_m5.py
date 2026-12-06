"""Exact H-type lower bound at six copies, by projection monotonicity from five copies.

chi(psi (x) phi) >= chi(psi) when phi has a nonzero computational amplitude
(CONTRIBUTING.md; Lean: stabRankP_powVecP_mono). For |H> = cos(pi/8)|0> + sin(pi/8)|1>,
<0|H> = cos(pi/8) != 0. This wrapper verifies that amplitude symbolically, runs
Jonas Helsen's exact five-copy Gaussian-plane certificate cert_qubit_h5_gaussian_base.py
afresh, requires its claim line, and prints the six-copy bound.

Printed claim: CERTIFIED chi(qubit_H^6) >= 6
"""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import sympy as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stabrank_verify import orbit_state  # noqa: E402

SOURCE = "cert_qubit_h5_gaussian_base.py"
NEEDED = "CERTIFIED chi(H_5) >= 6"


def main() -> int:
    amp0 = sp.simplify(orbit_state("qubit_H")[0])
    if amp0 == 0:
        raise RuntimeError("<0|H> unexpectedly vanished")
    script = Path(__file__).with_name(SOURCE)
    result = subprocess.run([sys.executable, str(script)], stdout=subprocess.PIPE,
                            text=True, check=True)
    print(result.stdout, end="")
    if NEEDED not in result.stdout.splitlines():
        raise RuntimeError(f"source certificate did not print {NEEDED!r}")
    print(f"Verified <0|H> = {amp0} != 0; projection monotonicity gives chi(qubit_H^6) >= chi(qubit_H^5).")
    print("CERTIFIED chi(qubit_H^6) >= 6")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
