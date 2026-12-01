"""Exact H-type lower bounds at eight and ten copies, by projection monotonicity.

chi(psi (x) phi) >= chi(psi) when phi has a nonzero computational amplitude
(CONTRIBUTING.md; Lean: stabRankP_powVecP_mono). The single-copy amplitude
used is cos(pi/8) > 0. This wrapper runs the seven- and nine-copy certificate
cert_qubit_h_m7_m9_bell.py afresh, requires its two claim lines, and prints
the two derived ones, so the claims inherit that certificate's exactness.

Printed claims: CERTIFIED chi(qubit_H^8) >= 8
                CERTIFIED chi(qubit_H^10) >= 10
"""

from pathlib import Path
import subprocess
import sys

SOURCE = "cert_qubit_h_m7_m9_bell.py"
NEEDED = ("CERTIFIED chi(qubit_H^7) >= 8", "CERTIFIED chi(qubit_H^9) >= 10")


def main():
    script = Path(__file__).with_name(SOURCE)
    result = subprocess.run([sys.executable, str(script)], stdout=subprocess.PIPE,
                            text=True, check=True)
    print(result.stdout, end="")
    lines = result.stdout.splitlines()
    for claim in NEEDED:
        if claim not in lines:
            raise RuntimeError(f"source certificate did not print {claim!r}")
    print("CERTIFIED chi(qubit_H^8) >= 8")
    print("CERTIFIED chi(qubit_H^10) >= 10")


if __name__ == "__main__":
    main()
