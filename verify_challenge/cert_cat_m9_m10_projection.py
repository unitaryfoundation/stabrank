"""Exact lower bounds chi(cat_9) >= 6 and chi(cat_10) >= 6 by projection.

Applying <0| to the last qubit of cat_{m+1} gives 2^(-1/2) cat_m exactly
(the Z basis, not X: the even-weight strings with last bit 0 are those of
cat_m with the same phases). Each stabilizer term goes to a stabilizer ray or
zero, so chi(cat_{m+1}) >= chi(cat_m). This wrapper checks the identity for
m = 8 and 9 in exact arithmetic, runs the eight-qubit certificate
cert_cat_m8_pauli.py afresh, requires its claim line, and prints the two
derived ones.

Printed claims: CERTIFIED chi(cat_9) >= 6
                CERTIFIED chi(cat_10) >= 6
"""

from pathlib import Path
import subprocess
import sys

import sympy as sp

from stabrank_verify import target_vector

SOURCE = "cert_cat_m8_pauli.py"
NEEDED = "CERTIFIED chi(cat_8) >= 6"


def check_projection(m):
    small = target_vector("cat", m)
    big = target_vector("cat", m + 1)
    if big[::2, :] != small / sp.sqrt(2):
        raise ValueError(f"<0| on the last qubit of cat_{m + 1} did not give cat_{m}")


def main():
    for m in (8, 9):
        check_projection(m)
    script = Path(__file__).with_name(SOURCE)
    result = subprocess.run([sys.executable, str(script)], stdout=subprocess.PIPE,
                            text=True, check=True)
    print(result.stdout, end="")
    if NEEDED not in result.stdout.splitlines():
        raise RuntimeError(f"source certificate did not print {NEEDED!r}")
    print("CERTIFIED chi(cat_9) >= 6")
    print("CERTIFIED chi(cat_10) >= 6")


if __name__ == "__main__":
    main()
