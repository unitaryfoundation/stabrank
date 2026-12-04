"""Exact two-copy rank-increment test, shared by the face and sqrt(T) certificates.

The argument (including why the local checks suffice) is in
research/product_bell_moments/proof.md. Based on the H-orbit Bell peeling
argument of research/h7_h9_bell/proof.md; the endpoint frame used here need
not be an orthogonal projector. No call to a numerical eigensolver or search.
"""

import subprocess
import sys
from fractions import Fraction
from itertools import combinations, combinations_with_replacement, product
from math import gcd
from pathlib import Path

import sympy as sp
from cert_qubit_h_m7_m9_bell import (
    PAIR_WORDS,
    SINGLET,
    label,
    local_subspaces,
    pairing,
    pauli_action,
    require,
    signed,
)
from stabrank_verify import orbit_state

AXES = "XYZ"
LETTERS = "I" + AXES


def exact(x):
    return sp.simplify(sp.expand_complex(x))


def bloch(v):
    a, b = v
    ab = a.conjugate() * b
    norm = a.conjugate() * a + b.conjugate() * b
    return tuple(exact(p / norm) for p in (2 * sp.re(ab), 2 * sp.im(ab),
                                           a.conjugate() * a - b.conjugate() * b))


def geometry(orbit):
    if orbit == "qubit_sqrtT":
        # The four automorphisms of Q(zeta_16) fixing i=zeta_16^4.
        ks = [k for k in range(16) if gcd(k, 16) == 1 and 4 * k % 16 == 4]
        require(ks == [1, 5, 9, 13], "wrong cyclotomic orbit")
        points = [bloch((sp.S.One, sp.exp(sp.I * sp.pi * k / 8))) for k in ks]
        axes = points[:2]
        rotations = {p: p for p in LETTERS}  # no independent local twist used
    elif orbit == "qubit_T":
        # The nontrivial automorphism of Q(i,sqrt(3))/Q(i) negates sqrt(3).
        points = [bloch((sp.S.One, (1 + sp.I) * (v - 1) / 2))
                  for v in (sp.sqrt(3), -sp.sqrt(3))]
        axes = points[:1]
        # SH sends the unsigned labels X -> Z -> Y -> X, all with sign +.
        p = dict(zip(LETTERS, [sp.eye(2), sp.Matrix([[0, 1], [1, 0]]),
                               sp.Matrix([[0, -sp.I], [sp.I, 0]]), sp.diag(1, -1)]))
        sh = sp.Matrix([[1, 1], [sp.I, -sp.I]]) / sp.sqrt(2)
        rotations = dict(zip(LETTERS, "IZXY"))
        require(all(sh * p[a] * sh.H == p[b] for a, b in rotations.items()),
                "single-site Clifford has wrong action")
        require(len(set(points[0])) == 1, "SH does not fix the face Bloch vector")
    else:
        raise ValueError(orbit)
    require(points[0] == bloch(orbit_state(orbit)), "orbit_state/projective target mismatch")
    require(points[len(axes):] == [tuple(-x for x in d) for d in axes],
            "Galois endpoints not antipodally paired")
    d = points[0]
    require(exact(sum(x*x for x in d)) == 1 and all((1 - x*x).is_positive for x in d),
            "peeling requires a pure, non-Pauli input")

    def twists(letter):
        return {letter, rotations[letter], rotations[rotations[letter]]}

    # For unequal local letters a,b, (a,b) times the singlet kills (a|f>,b|f>)
    # but not |ff>: its probability on |ff> is (1-|<f|ab|f>|^2)/2.
    # Absolute squares of Hermitian Pauli expectations are just d[a]^2.
    for a, b in PAIR_WORDS:
        if a == b:
            continue
        c = label((a, 'I')) ^ label((b, 'I'))
        letter = next(v for v in AXES if label((v, 'I')) == c)
        require(exact(1 - d[AXES.index(letter)]**2).is_positive,
                "translated singlet killed target on unequal letters")

    # A pair of independently twisted identical labels suffices for the local
    # Bell obstruction. Check all two-site local symplectic images, not just
    # isotropic ones: the restriction of a global Lagrangian need not be so.
    spaces = local_subspaces()
    for a, b in (("X", "Y"), ("Y", "X")):
        q, t = label((a, a)), label((b, b))
        c = next(x for x in AXES if x not in (a, b))
        require(not pairing(q, t) and (q ^ t) == label((c, c)), "bad Bell checks")
        require(pauli_action(a+a, SINGLET) == signed(SINGLET, -1)
                and pauli_action(b+b, SINGLET) == signed(SINGLET, -1), "wrong dark state")
        x, y, z = (d[AXES.index(j)] for j in (a, b, c))
        # (a⊗a)(b⊗b) = -c⊗c. Pair eigenvalues (-,-) and (-,+).
        require(exact(1 - x*x - y*y - z*z) == 0 and exact(1-x*x+y*y+z*z).is_positive,
                "dark/bright branch probabilities failed")
        for w in PAIR_WORDS:
            u = label(w)
            if pairing(u, q) or not pairing(u, t):
                continue
            bright = pauli_action(w, SINGLET)
            require(pauli_action(a+a, bright) == signed(bright, -1)
                    and pauli_action(b+b, bright) == bright,
                    "Pauli translate is not in the required bright sector")
        for space in spaces:
            other_supported = all(not pairing(u, t) for u in space)
            product_supported = all(not pairing(u, q ^ t) for u in space)
            eliminator = any(not pairing(u, q) and pairing(u, t) for u in space)
            require(eliminator == (not other_supported and not product_supported),
                    "local commutation alternative failed")

    # If the coefficient of P_j Q_k in sum_D M_D^2 is positive, we must
    # have ruled out signed +P_j Q_k. Zero cross terms need no obstruction.
    for i, j in product(range(3), repeat=2):
        coefficient = exact(sum(v[i] * v[j] for v in axes))
        if coefficient != 0:
            require(coefficient.is_positive and (twists(AXES[i]) & twists(AXES[j]) & {'X', 'Y'}),
                    "uncontrolled term in second moment")

    # |<f_a|f_b>|^2 = (1+d_a.d_b)/2, including diagonals and antipodes.
    gram2 = [Fraction(exact((1 + sum(x*y for x, y in zip(a, b))) / 2))
             for a, b in product(points, repeat=2)]
    return axes, twists, gram2


def increment(n, previous_lower, data):
    """Exclude K = previous_lower+1 independent atoms at n from a floor at n-2."""
    axes, twists, gram2 = data
    k = previous_lower + 1
    require(k - 1 > 4 and k < 2**n and n > 2, "invalid slot or padding count")
    # Only signs on the exceptional words can fix a pair of atoms. Enumerate
    # multisets since site labels can be permuted. All nonconstant words have
    # unequal letters already; a constant word may be broken by a local twist.
    exceptions = set()
    for word in combinations_with_replacement(LETTERS, n):
        if not any(x != y for a, b in combinations(word, 2) for x in twists(a) for y in twists(b)):
            require(len(set(word)) == 1, "unexpected nonconstant exceptional word")
            exceptions.add(word[0])
    require('I' in exceptions, "identity must be exceptional")
    # A commuting intersection of two unsigned stabilizer groups can only
    # contain these labels if the rays are not orthogonal. Distinct nonidentity
    # constant words commute exactly at even n.
    maximum = max(len(subset) for size in range(1, len(exceptions) + 1)
                  for subset in combinations(exceptions, size)
                  if all(a == 'I' or b == 'I' or n % 2 == 0 for a, b in combinations(subset, 2)))
    mu2 = Fraction(maximum, 2**n)
    h = len(axes)
    d = 2 * h  # trace of the sum A of endpoint projectors
    a2 = sum(x**n for x in gram2)  # Tr(A^2), no endpoint-orthogonality assumption
    e = min((n - 2*j)**2 for j in range(1, n))
    upper = Fraction(h * k * (n - e), n*n - e)
    # Center A and B=SS* on the putative K-dimensional span. Tr((B-I)^2)
    # is the sum of the off-diagonal squared overlaps.
    square_error = (a2 - Fraction(d*d, k)) * k * (k-1) * mu2
    margin = (d - upper)**2 - square_error
    require(square_error >= 0 and d > upper and margin > 0,
            f"no trace contradiction at n={n}, K={k}")
    print(f"n={n}, K={k}: overlap^2 <= {mu2}, Tr(AB) <= {upper}; squared gap {margin}")
    return k + 1


def replay(filename, claims):
    proc = subprocess.run([sys.executable, str(Path(filename).resolve())], check=True,
                          capture_output=True, text=True)
    print(proc.stdout, end="")
    require(set(claims) <= set(proc.stdout.splitlines()), "base replay omitted a required claim")
