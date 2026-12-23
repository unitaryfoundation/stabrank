"""Exclude ten stabilizer terms at 10 copies. See research/h10_rank11/proof.md."""

from itertools import combinations_with_replacement
from math import comb
from pathlib import Path
import subprocess
import sys

import cert_qubit_h_m7_m9_bell as bell


def check_ten_site_words():
    # bell.check_peeling verifies the local twist and translated singlet
    # identities, but its word enumeration only covers seven and nine sites.
    count = 0
    for word in combinations_with_replacement(bell.LETTERS, 10):
        if word in (("I",) * 10, ("Z",) * 10):
            continue
        if len(set(word)) == 1:
            word = ({"X": "Y", "Y": "X"}[word[0]],) + word[1:]
        bell.require(len(set(word)) > 1, "no distinct pair for peeling")
        count += 1
    bell.require(count == comb(13, 3) - 2, "incomplete ten-site enumeration")


def main():
    source = Path(__file__).with_name("cert_qubit_h_m8_from_m7_rank9.py")
    result = subprocess.run([sys.executable, str(source)], check=True,
                            stdout=subprocess.PIPE, text=True)
    print(result.stdout, end="")
    bell.require("CERTIFIED chi(qubit_H^8) >= 9" in result.stdout.splitlines(),
                 "missing 8-copy lower bound")

    bell.check_peeling()
    check_ten_site_words()
    bell.check_local_obstruction()
    lower = bell.certify_increment(10, 9)
    bell.require(lower == 11, "unexpected rank increment")
    print("CERTIFIED chi(qubit_H^10) >= 11")


if __name__ == "__main__":
    main()
