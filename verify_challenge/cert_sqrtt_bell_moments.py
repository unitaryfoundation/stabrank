"""Exact sqrt(T) lower bounds at 6..10 copies, by a four-endpoint Bell moment.

The base census at 4 and 5 copies is replayed, not taken from a receipt.
The induction is independent of the offline rank-6 census at five copies.
See research/product_bell_moments/proof.md for the argument.
"""

from cert_product_bell_moments import geometry, increment, replay
from cert_sqrtt_galois_census import __file__ as base_certificate


def main():
    orbit = "qubit_sqrtT"
    lower = {4: 5, 5: 6}
    replay(base_certificate, [f"CERTIFIED chi({orbit}^{n}) >= {r}" for n, r in lower.items()])
    data = geometry(orbit)
    for n in range(6, 11):
        lower[n] = increment(n, lower[n - 2], data)
        print(f"CERTIFIED chi({orbit}^{n}) >= {lower[n]}")


if __name__ == "__main__":
    main()
