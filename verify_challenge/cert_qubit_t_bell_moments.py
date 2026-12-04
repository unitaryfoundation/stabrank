"""Exact face-centre lower bounds by the cyclic-Clifford Bell moment.

The new five-copy two-parity rank-five exclusion is rerun. No offline batch data.
See research/product_bell_moments/proof.md for the argument.
"""

from cert_product_bell_moments import geometry, increment, replay
from cert_qubit_face5_exact import __file__ as base_certificate


def main():
    orbit = "qubit_T"
    lower = {5: 6, 6: 6}
    replay(base_certificate, [f"CERTIFIED chi({orbit}^{n}) >= {r}" for n, r in lower.items()])
    data = geometry(orbit)
    for n in range(7, 11):
        lower[n] = increment(n, lower[n - 2], data)
        print(f"CERTIFIED chi({orbit}^{n}) >= {lower[n]}")


if __name__ == "__main__":
    main()
