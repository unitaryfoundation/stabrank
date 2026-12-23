"""Exclude ten stabilizer terms at 9 copies. See research/h9_rank11/proof.md."""

from pathlib import Path
import subprocess
import sys

import cert_qubit_h_m7_m9_bell as bell


def main():
    source = Path(__file__).with_name("cert_qubit_h_m7_rank9.py")
    result = subprocess.run([sys.executable, str(source)], check=True,
                            stdout=subprocess.PIPE, text=True)
    print(result.stdout, end="")
    bell.require("CERTIFIED chi(qubit_H^7) >= 9" in result.stdout.splitlines(),
                 "missing 7-copy lower bound")

    bell.check_peeling()
    bell.check_local_obstruction()
    lower = bell.certify_increment(9, 9)
    bell.require(lower == 11, "unexpected rank increment")
    print("CERTIFIED chi(qubit_H^9) >= 11")


if __name__ == "__main__":
    main()
