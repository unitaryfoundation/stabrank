"""Exact H-type lower bound of nine at eight copies, by projection monotonicity from seven copies.

chi(psi (x) phi) >= chi(psi) when phi has a nonzero computational amplitude
(CONTRIBUTING.md; Lean: stabRankP_powVecP_mono). For |H> = cos(pi/8)|0> + sin(pi/8)|1>,
<0|H> = cos(pi/8) != 0. This wrapper verifies that amplitude symbolically, runs
the exact seven-copy certificate cert_qubit_h_m7_rank9.py afresh, requires its
claim line, and prints the eight-copy bound.

Printed claim: CERTIFIED chi(qubit_H^8) >= 9
"""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import sympy as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stabrank_verify import orbit_state  # noqa: E402

SOURCE = "cert_qubit_h_m7_rank9.py"
NEEDED = "CERTIFIED chi(qubit_H^7) >= 9"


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
    print(f"Verified <0|H> = {amp0} != 0; projection monotonicity gives chi(qubit_H^8) >= chi(qubit_H^7).")
    print("CERTIFIED chi(qubit_H^8) >= 9")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
