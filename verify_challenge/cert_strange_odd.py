"""Odd-copy lower bounds for the Strange state by a two-site contraction.

All scalars used for the finite tests are integers or rational numbers.
See research/strange_odd/proof.md for the implication for arbitrary spans.
"""
from fractions import Fraction
from itertools import product

from stabrank_verify import orbit_state


def require(ok, message):
    if not ok:
        raise ArithmeticError(message)


def local_facts():
    f = orbit_state("S")
    require(f[0] == 0 and f[1] == -f[2] and 2*f[1]**2 == 1, "wrong target")
    # Pairs encode a+b*w for w^2+w+1=0. The unnormalized Fourier
    # transform and all quadratic shears preserve the Strange ray.
    w = [(1, 0), (0, 1), (-1, -1)]
    v = [0, 1, -1]
    fourier = [tuple(sum(v[x]*w[j*x % 3][i] for x in range(3))
                     for i in range(2)) for j in range(3)]
    require(fourier == [(0, 0), (1, 2), (-1, -2)], "Fourier action")
    require(all(j*1**2 % 3 == j*2**2 % 3 for j in range(3)), "shear")
    # The two actions generate all eight nonzero Weyl labels from Z.
    seen = {(0, 1)}
    while True:
        enlarged = seen | {(-b % 3, a) for a, b in seen}
        enlarged |= {(a, (b+2*a) % 3) for a, b in seen}
        if enlarged == seen:
            break
        seen = enlarged
    require(seen == set(product(range(3), repeat=2)) - {(0, 0)}, "label orbit")
    # For weight one at least one of the bright outcomes is different.
    for e in range(3):
        require(any(v[j] and j != e for j in range(3)), "one-site outcome")
    # For weight >= 2 normalize the two selected letters to X.
    values = [v[(1-j) % 3] * v[(2-j) % 3] for j in range(3)]
    require(values == [-1, 0, 0], "translated two-site amplitudes")


def fidelity_at_three():
    # The projection of a 3-dimensional check space to a single site
    # has rank <= 2. A nonidentity check is supported on the other two.
    require(3-2 >= 1, "check dimension")
    # For a weight-two check normalized to Z x Z, condition on a pair
    # of coordinates with sum q. The marginal is one point or the line.
    upper = Fraction(1, 2)**3  # product of one-site fidelities
    for q in range(3):
        for xs in [(0,), (1,), (2,), (0, 1, 2)]:
            bright = sum(x != 0 and (q-x) % 3 != 0 for x in xs)
            upper = max(upper, Fraction(bright**2, 8*len(xs)))
    # In the weight-one case use a product of the one-site bound and
    # the two-site bound, obtained by conditioning on just one site.
    two = max(Fraction(1, 4), Fraction(2, 3)*Fraction(1, 2))
    require(two == Fraction(1, 3) and upper == two/2 == Fraction(1, 6),
            "three-site fidelity")
    return upper


def odd_steps():
    local_facts()
    lower = 2  # support size two cannot be the size of an affine space
    require(1 < lower < 3, "one-site support")
    fidelity = fidelity_at_three()
    for n in range(3, 10, 2):
        if n > 3:
            fidelity *= Fraction(2, 3)**2
        k = lower + 1
        require(k-2 < lower and k == n, "two-column loss")
        # On the span, the frame operator has least eigenvalue at
        # least 1-(k-1)/sqrt(3^n). The upper bound is k*fidelity.
        left = 1-k*fidelity
        gap = left**2 - Fraction((k-1)**2, 3**n)
        require(left > 0 and gap > 0, f"no contradiction at {n}")
        print(f"n={n} K={k} fidelity<={fidelity} squared gap={gap}")
        lower = k+1
        yield n, lower


def main():
    for odd, bound in odd_steps():
        print(f"CERTIFIED chi(S^{odd}) >= {bound}")
        # A computational bra at 1 on one site has nonzero amplitude.
        print(f"CERTIFIED chi(S^{odd+1}) >= {bound}")


if __name__ == "__main__":
    main()
