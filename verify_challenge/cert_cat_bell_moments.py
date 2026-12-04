"""Exact Bell/second-moment exclusions for the nine- and ten-qubit magic cats.

Replay the seven-qubit rank-five exclusion, lift its floor to eight qubits,
and check the ordinary trace bounds and the weighted-Gram exclusion of seven
terms at nine sites. See research/cat_bell_moments/proof.md for the proof.
No stored search output is used.
"""

from fractions import Fraction
from itertools import combinations, combinations_with_replacement, product
from math import comb
from pathlib import Path
from tempfile import TemporaryDirectory

import sympy as sp
from cert_cat_m8_pauli import verify_base
from cert_qubit_h_m7_m9_bell import (
    LETTERS,
    PAIR_WORDS,
    SINGLET,
    TT,
    ZERO,
    label,
    local_subspaces,
    overlap,
    pairing,
    pauli_action,
    require,
    signed,
    squared_norm,
)
from stabrank_verify import target_vector

ZZTT = pauli_action("ZZ", TT)


def cat_phases(n, s):
    """Exponents of omega, or None for zero. Common scale 2**((1-n)/2)."""
    return tuple(
        w % 8 if (-1) ** w == s else None
        for w in (x.bit_count() for x in range(1 << n))
    )


def check_targets():
    t = (0, 1)
    zt = pauli_action("Z", t)
    require(overlap(t, zt) == ZERO, "the local endpoints must be orthogonal")
    require(pauli_action("C", t) == t and pauli_action("C", zt) == signed(zt, -1),
            "wrong eigenvectors for C")
    for a, b, sign in (("I", "I", 1), ("X", "Y", 1), ("Y", "X", 1), ("Z", "Z", -1)):
        for basis in ((0, None), (None, 0)):
            conjugate = pauli_action("C", pauli_action(a, pauli_action("C", basis)))
            require(conjugate == signed(pauli_action(b, basis), sign), "wrong Clifford twist")

    for n in (7, 8, 9, 10):
        plus = cat_phases(n, 1)
        minus = cat_phases(n, -1)
        # The even branch only uses Gaussian units omega**(2j) = i**j.
        scale = sp.Integer(2) ** sp.Rational(1 - n, 2)
        target = target_vector("cat", n)
        require(all(target[x] == (0 if e is None else scale * sp.I ** (e // 2))
                    for x, e in enumerate(plus)), f"challenge cat_{n} mismatch")
        for s, branch, other in ((1, plus, minus), (-1, minus, plus)):
            require(pauli_action("Z" * n, branch) == signed(branch, s), "wrong parity")
            require(pauli_action("C" + "I" * (n - 1), branch) == other, "cat twist failed")
            if n in (8, 10):
                require(branch[::2] == cat_phases(n - 1, s), "wrong zero postselection phases")
        if n in (8, 10):
            require(target[::2, :] == target_vector("cat", n - 1) / sp.sqrt(2),
                    "wrong normalized cat projection")
    print("Challenge targets, both parity branches, Clifford sign switch and <0| lift checked.")


def check_bell_branch(bra, word):
    """Local factors for (bra tensor I)(I-P)/2 on both product components."""
    eigenvalues = [v for v in (1, -1) if pauli_action("ZZ", bra) == signed(bra, v)]
    require(len(eigenvalues) == 1, "Bell bra is not a parity eigenray")
    alpha = overlap(bra, TT)
    require(alpha != ZERO, "the untranslated component is dark")
    require(overlap(bra, ZZTT) == tuple(eigenvalues[0] * a for a in alpha),
            "wrong relative sign between the two surviving components")
    for pair in (TT, ZZTT):
        require(overlap(bra, pauli_action(word, pair)) == ZERO,
                "a Pauli-translated component survived the contraction")


def check_shared_checks():
    for word in PAIR_WORDS:
        if word[0] != word[1]:
            check_bell_branch(pauli_action(word, SINGLET), word)
    for n in (9, 10):
        exceptional = []
        for word in combinations_with_replacement(LETTERS, n):
            if len(set(word)) == 1 and word[0] in "XY":
                word = ({"X": "Y", "Y": "X"}[word[0]], *word[1:])
            if len(set(word)) == 1:
                exceptional.append(word)
        require(exceptional == [("I",) * n, ("Z",) * n], "unexpected constant word types")
    print("Translated Bell bras checked on both components for every unequal letter pair.")


def check_local_checks():
    spaces = local_subspaces()  # all 67 local images, including the zero and full spaces
    for word in product("XY", repeat=2):
        other = tuple({"X": "Y", "Y": "X"}[a] for a in word)
        q, qp = label(word), label(other)
        require(not pairing(q, qp) and q ^ qp == label("ZZ"), "wrong slot labels")
        # Transport the singlet from XX,YY by the independent sign-preserving swaps.
        twists = tuple("C" if a == "Y" else "I" for a in word)
        dark = pauli_action(twists, SINGLET)
        require(all(pauli_action(w, dark) == signed(dark, -1) for w in (word, other)),
                "wrong dark Bell eigenvalues")
        require(all(overlap(dark, pair) == ZERO for pair in (TT, ZZTT)), "Bell ray not dark")
        for rw in PAIR_WORDS:
            r = label(rw)
            if pairing(r, q) or not pairing(r, qp):
                continue
            bright = pauli_action(rw, dark)
            require(pauli_action(word, bright) == signed(bright, -1)
                    and pauli_action(other, bright) == bright, "wrong bright Bell eigenvalues")
            # The squared norms of the unnormalized bright ray and TT are 2 and 4.
            require(squared_norm(overlap(bright, TT)) == (2, 0, 0, 0),
                    "wrong bright Bell probability (expected 1/4)")
            check_bell_branch(bright, rw)
        for space in spaces:
            carries_other = all(not pairing(r, qp) for r in space)
            carries_product = all(not pairing(r, q ^ qp) for r in space)
            can_eliminate = any(not pairing(r, q) and pairing(r, qp) for r in space)
            require(can_eliminate == (not carries_other and not carries_product),
                    "local commutation alternative failed")
    print("All four positive equatorial checks, both components and 67 local spaces checked.")


def check_hypotheses(n, k, r):
    require(n > 2 and 2 <= k <= 2 ** (n - 1), "cannot pad inside the parity sector")
    require(k - 2 < r and k - 1 > 4, "elimination or the signed-slot pigeonhole fails")


def certify_row(n, k, r):
    check_hypotheses(n, k, r)
    # The complete squared spectrum of M in the local C eigenbasis, by minus weight.
    e = min((n - 2 * w) ** 2 for w in range(1, n))
    upper = Fraction(k * (n - e), n * n - e)
    mu2 = Fraction(2, 2**n)  # identity and the chosen signed global parity only
    gram_error2 = (k - 1) ** 2 * mu2  # centered rank-one endpoint in the parity sector
    gap2 = (1 - upper) ** 2 - gram_error2
    require(upper < 1 and gap2 > 0, f"insufficient spectral separation at n={n}, K={k}")
    print(f"n={n}, K={k}, r={r}: trace upper {upper}, mu^2={mu2}, squared gap {gap2}")
    return k + 1


def certify_weighted_gram(n, k, r):
    """Diagonal dominance of S†FS, F = average of I-C_j C_k, which kills the cat."""
    check_hypotheses(n, k, r)
    basis = [tuple(0 if i == j else None for i in range(4)) for j in range(4)]
    for v in basis:
        for q, qp, sign in (("XX", "YY", -1), ("XY", "YX", 1)):
            require(pauli_action(q, pauli_action(qp, v)) == signed(pauli_action("ZZ", v), sign),
                    "wrong signed product of complementary equatorial words")
        for u in basis:
            entries = [overlap(u, pauli_action(w, v)) for w in product("XY", repeat=2)]
            require(tuple(map(sum, zip(*entries))) == tuple(2 * a for a in overlap(u, pauli_action("CC", v))),
                    "wrong equatorial expansion of 2 C_j C_k")

    # At nonzero overlap, w(Q)=<A|Q|B>/<A|B> is a Gaussian unit. The
    # two-column Bell test implies w(QQ')=1 whenever w(Q)=w(Q')=-1.
    # The opposite products above forbid simultaneous -1 on all four words.
    units = ((1, 0), (0, 1), (-1, 0), (0, -1))
    nonzero_bound2 = max(
        Fraction((2 - sum(x for x, _ in w)) ** 2 + sum(y for _, y in w) ** 2, 4)
        for w in product(units, repeat=4) if w != ((-1, 0),) * 4
    )
    require(nonzero_bound2 == Fraction(13, 2), "wrong nonorthogonal-pair bound")

    # At zero overlap a nonzero translated entry has squared magnitude 2 mu^2
    # and must anticommute with a disagreeing check. Enumerate its local word
    # types and count anticommuting equatorial probes over every site pair.
    def anticommutes(g, a):
        return g != "I" and g != a  # a is always X or Y

    probes = tuple(product("XY", repeat=2))
    max_count = max(
        sum(anticommutes(g, a) != anticommutes(h, b)
            for g, h in combinations(word, 2) for a, b in probes)
        for word in combinations_with_replacement(LETTERS, n)
    )
    require(max_count == 4 * (n * n // 4), "wrong count of anticommuting probes")
    zero_bound2 = 2 * Fraction(max_count, 2 * comb(n, 2)) ** 2
    mu2 = Fraction(2, 2**n)
    row_margin = 1 - (k - 1) ** 2 * mu2 * max(nonzero_bound2, zero_bound2)
    require(row_margin > 0, "the filtered Gram need not be strictly diagonally dominant")
    print(f"n={n}, K={k}, r={r}: weighted Gram bounds squared / mu^2 = "
          f"{nonzero_bound2} (nonorthogonal), {zero_bound2} (orthogonal); "
          f"squared row margin {row_margin}")
    return k + 1


def main():
    # This is the *seven*-qubit exclusion inside the eight-qubit verifier.
    # Do not infer a seven-qubit floor by reversing the <0| projection.
    with TemporaryDirectory(prefix="cat-bell-base-") as temporary:
        verify_base(Path(temporary))
    print("Replayed exact chi(cat_7) >= 6 base.")
    check_targets()
    check_shared_checks()
    check_local_checks()
    for n, k in ((9, 6), (10, 7)):
        lower = certify_row(n, k, 6)  # cat_7 floor, and its lift to cat_8
        print(f"CERTIFIED chi(cat_{n}) >= {lower}")
    lower9 = certify_weighted_gram(9, 7, 6)
    print(f"CERTIFIED chi(cat_9) >= {lower9}")


if __name__ == "__main__":
    main()
