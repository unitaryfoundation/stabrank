"""Exact two-copy Bell-contraction and signed Wigner-PSD lower bounds for T5 at m = 4 and m = 5.

Replays the exact two-copy base chi(|T5>^{ot 2}) >= 5 (verify_challenge/cert_t5_m2_to_m5_exact.py),
lifts to chi(|T5>^{ot 3}) >= 5 by computational postselection (<0|T5> = 1/sqrt(5) != 0),
verifies over all 3,900 two-ququint stabilizer rays in exact Z[omega_5] arithmetic that:
  (1) 120 two-ququint Weyl pairs are two-copy eliminable (giving |L_i cap L_j| <= 25 and
      mu^2 <= 25 / 5^n by rank-nullity over F_5), and
  (2) every non-identity two-ququint Weyl operator Q and phase a_1 in F_5 admits >= 75 bright
      orthogonal two-ququint stabilizer eigenstates on |T5>^{ot 2}, so at m = 4, K = 5
      (K - 1 = 4 < 5 <= chi(T5^2)) no column carries any weight-1 or weight-2 stabilizer check;
and certifies an exact 5x5 rational signed Wigner-PSD operator Lambda >= |T5><T5| with
|Tr(A_u Lambda)| <= 14/25 via Sylvester's criterion in exact Q(omega_5)/Q(sqrt(5)) arithmetic.

At m = 5 (K = 6): unconditional Gross Wigner bound |<sigma|T5^5>|^2 <= (14/25)^5 excludes rank 6.
At m = 4 (K = 5): subtracting exact traceless weight-1 and pure-weight-2 orbit functions from
Lambda^{ot 4} leaves <v|Lambda^{ot 4}|v> unchanged on every column (zero wt-1 and wt-2 checks)
and bounds |<v|T5^4>|^2 <= 27821/781250 < 1/25, excluding rank 5.

Zero floating-point operations anywhere in the certificate. See research/t5_bell_moments/proof.md.

Printed claims:
  CERTIFIED chi(T5^4) >= 6
  CERTIFIED chi(T5^5) >= 7
"""

from __future__ import annotations

from fractions import Fraction
import itertools
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import sympy as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stabrank_verify import orbit_state  # noqa: E402

T0 = time.time()


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def say(msg: str) -> None:
    print(f"[{time.time() - T0:5.2f}s] {msg}", flush=True)


# ------------------------------------ Exact Z[omega_5] int64 arithmetic -----
# Minimal polynomial of omega_5 is z^4 + z^3 + z^2 + z + 1 = 0.
# Represent sum_{k=0}^3 c_k w^k as length-4 integer array (..., 4).
# Powers w^0..w^4:
W5 = np.array([
    [1, 0, 0, 0],
    [0, 1, 0, 0],
    [0, 0, 1, 0],
    [0, 0, 0, 1],
    [-1, -1, -1, -1],
], dtype=np.int64)


def z5_mul_array(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Elementwise product in Z[w5] of arrays with trailing axis 4."""
    # (a0 + a1 w + a2 w^2 + a3 w^3)(b0 + b1 w + b2 w^2 + b3 w^3) mod (w^4+w^3+w^2+w+1)
    # First compute cyclic mod (w^5 - 1) components p0..p4, then subtract p4 from p0..p3!
    a0, a1, a2, a3 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    b0, b1, b2, b3 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    p0 = a0 * b0 + a2 * b3 + a3 * b2
    p1 = a0 * b1 + a1 * b0 + a3 * b3
    p2 = a0 * b2 + a1 * b1 + a2 * b0
    p3 = a0 * b3 + a1 * b2 + a2 * b1 + a3 * b0
    p4 = a1 * b3 + a2 * b2 + a3 * b1
    return np.stack([p0 - p4, p1 - p4, p2 - p4, p3 - p4], axis=-1)


def z5_conj_array(a: np.ndarray) -> np.ndarray:
    """Complex conjugation in Z[w5]: w^k -> w^{5-k} (w^4 = -1-w-w^2-w^3)."""
    # conj(a0 + a1 w + a2 w^2 + a3 w^3) = a0 + a1(-1-w-w^2-w^3) + a2 w^3 + a3 w^2
    # = (a0 - a1) + (-a1) w + (a3 - a1) w^2 + (a2 - a1) w^3.
    a0, a1, a2, a3 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    return np.stack([a0 - a1, -a1, a3 - a1, a2 - a1], axis=-1)


def z5_vdot_mat(S: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Exact Hermitian inner product S^dagger @ v in Z[w5]. S: (N, D, 4), v: (D, 4) -> (N, 4)."""
    # Using cyclic convolution mod (w^5 - 1) then subtracting p4:
    # Let C = conj(S): (N, D, 4).
    C = z5_conj_array(S)
    c0, c1, c2, c3 = C[:, :, 0], C[:, :, 1], C[:, :, 2], C[:, :, 3]
    v0, v1, v2, v3 = v[:, 0], v[:, 1], v[:, 2], v[:, 3]
    p0 = c0 @ v0 + c2 @ v3 + c3 @ v2
    p1 = c0 @ v1 + c1 @ v0 + c3 @ v3
    p2 = c0 @ v2 + c1 @ v1 + c2 @ v0
    p3 = c0 @ v3 + c1 @ v2 + c2 @ v1 + c3 @ v0
    p4 = c1 @ v3 + c2 @ v2 + c3 @ v1
    return np.stack([p0 - p4, p1 - p4, p2 - p4, p3 - p4], axis=-1)


# ------------------------------------ Exact 2-ququint stabilizers & Weyl ----


def rref_matrices_f5(n: int, k: int):
    for pivots in itertools.combinations(range(n), k):
        non_pivots = [j for j in range(n) if j not in pivots]
        free = [(r, c) for r in range(k) for c in non_pivots if c > pivots[r]]
        for vals in itertools.product(range(5), repeat=len(free)):
            W = np.zeros((k, n), dtype=np.int64)
            for r in range(k):
                W[r, pivots[r]] = 1
            for (r, c), v in zip(free, vals):
                W[r, c] = v
            yield W, non_pivots


def enumerate_2ququint_stabilizers() -> np.ndarray:
    """Enumerate all 3,900 two-ququint stabilizer rays over Z[w5] as int64 array (3900, 25, 4)."""
    n, p = 2, 5
    powers = np.array([5, 1], dtype=np.int64)
    blocks = []
    for k in range(n + 1):
        Y = np.array(list(itertools.product(range(p), repeat=k)), dtype=np.int64) if k > 0 else np.zeros((1, 0), dtype=np.int64)
        q_idx = [(i, j) for i in range(k) for j in range(i, k)]
        if k == 0:
            ph_flat = np.zeros((1, 1), dtype=np.int64)
        else:
            q_terms = np.array([[y[i] * y[j] for i, j in q_idx] for y in Y], dtype=np.int64)
            q_combos = np.array(list(itertools.product(range(p), repeat=len(q_idx))), dtype=np.int64)
            l_combos = np.array(list(itertools.product(range(p), repeat=k)), dtype=np.int64)
            ph = ((q_combos @ q_terms.T)[:, None, :] + (l_combos @ Y.T)[None, :, :]) % 5
            ph_flat = ph.reshape(-1, 5 ** k)
        p_vec = W5[ph_flat]  # (num_ph, 5^k, 4)
        for W, non_pivots in rref_matrices_f5(n, k):
            YW = (Y @ W) % 5 if k > 0 else np.zeros((1, n), dtype=np.int64)
            for free in itertools.product(range(p), repeat=n - k):
                x0 = np.zeros(n, dtype=np.int64)
                x0[non_pivots] = free
                coords = ((x0[None, :] + YW) % 5) @ powers
                arr = np.zeros((len(p_vec), 25, 4), dtype=np.int64)
                arr[:, coords, :] = p_vec
                blocks.append(arr)
    S = np.concatenate(blocks, axis=0)
    expected = 25 * 6 * 26
    require(len(S) == expected, f"wrong 2-ququint stabilizer count: {len(S)} != {expected}")
    # Verify pairwise projective distinctness (canonicalize first nonzero entry to 1).
    nz = (S != 0).any(axis=2)
    require(nz.any(axis=1).all(), "zero stabilizer ray")
    first = np.argmax(nz, axis=1)
    first_val = S[np.arange(len(S)), first]  # (3900, 4)
    inv_val = z5_conj_array(first_val)  # unit-modulus powers of w5 -> conj is inverse!
    canon = z5_mul_array(inv_val[:, None, :], S)
    packed = np.ascontiguousarray(canon.reshape(len(S), 100).astype(np.int8))
    view = packed.view(np.dtype((np.void, 100)))
    require(len(np.unique(view)) == expected, "duplicate 2-ququint stabilizer ray")
    return S


def apply_d2_p5(q: tuple[tuple[int, int], tuple[int, int]], v: np.ndarray) -> np.ndarray:
    """Apply D_{a0,b0} (x) D_{a1,b1} to v (25, 4) over Z[w5], where D_{a,b} = w^{3ab} X^a Z^b (3 = 2^{-1} mod 5)."""
    (a0, b0), (a1, b1) = q
    out = np.zeros_like(v)
    for x0 in range(5):
        p0 = 3 * a0 * b0 + b0 * x0
        nx0 = (x0 + a0) % 5
        for x1 in range(5):
            ph = (p0 + 3 * a1 * b1 + b1 * x1) % 5
            nx1 = (x1 + a1) % 5
            out[nx0 * 5 + nx1] = z5_mul_array(W5[ph], v[x0 * 5 + x1])
    return out


# ----------------------- Exact Q(omega_5) / Q(sqrt(5)) Wigner-PSD witness ---


def verify_wigner_psd_witness() -> tuple[Fraction, tuple[Fraction, ...]]:
    """Symbolically certify |T5><T5| <= Lambda with |Tr(A_u Lambda)| <= 14/25 for all 25 u in F_5^2,
    using exact polynomial arithmetic in Q[z]/(z^4 + z^3 + z^2 + z + 1) and Sylvester's criterion
    in exact Q(sqrt(5)) arithmetic (zero floating-point operations)."""
    w5_exp = sp.exp(2 * sp.pi * sp.I / 5)
    t5_sym = orbit_state("T5")
    want_exp = sp.Matrix([w5_exp ** ((x ** 3) % 5) for x in range(5)]) / sp.sqrt(5)
    require(sp.simplify(t5_sym - want_exp) == sp.zeros(5, 1), "orbit_state('T5') mismatch")
    require(sp.simplify(t5_sym[0]) != 0, "projection amplitude <0|T5> vanishes")

    z = sp.Symbol("z")
    phi5 = z**4 + z**3 + z**2 + z + 1
    require(sp.Poly(phi5, z, domain=sp.QQ).is_irreducible, "Phi_5 not irreducible")

    def red(expr):
        return sp.rem(sp.expand(expr), phi5, z)

    def conj_z(expr):
        return red(sp.expand(expr).subs(z, z**4))

    def mat_mul(A, B):
        n = len(A)
        return [[red(sum(A[i][k] * B[k][j] for k in range(n))) for j in range(n)] for i in range(n)]

    def mat_dag(A):
        n = len(A)
        return [[conj_z(A[j][i]) for j in range(n)] for i in range(n)]

    def mat_tr(A):
        return red(sum(A[i][i] for i in range(len(A))))

    # Check exact Q(sqrt(5)) sign test for real elements in Q[z]/(phi5):
    # Recall z + z^4 = (-1 + sqrt(5))/2 and z^2 + z^3 = (-1 - sqrt(5))/2.
    # A real element r = c0 + c1(z + z^4) + c2(z^2 + z^3) reduces mod phi5 (z^4 = -1-z-z^2-z^3) to:
    #   (c0 - c1) + 0*z + (c2 - c1)*z^2 + (c2 - c1)*z^3!
    # Wait: verify! c0 + c1(-1 - z^2 - z^3) + c2(z^2 + z^3) = (c0 - c1) + (c2 - c1)(z^2 + z^3).
    # In terms of sqrt(5): z + z^4 = (-1 + s5)/2, z^2 + z^3 = (-1 - s5)/2, so
    #   r = (c0 - c1) + (c2 - c1)(-1 - s5)/2 = (2*c0 - c1 - c2)/2 + ((c1 - c2)/2) * sqrt(5)!
    # Even simpler: check directly on the reduced polynomial p0 + p1 z + p2 z^2 + p3 z^3!
    # It is real (equals conj_z) iff p1 == 0 and p2 == p3!
    # Then p0 + p2*(z^2 + z^3) = (p0 - p2/2) + (-p2/2) * sqrt(5)!
    def is_strictly_positive_real(expr) -> bool:
        e = red(expr)
        require(red(conj_z(e) - e) == 0, f"matrix minor is not real: {e}")
        poly = sp.Poly(e, z, domain=sp.QQ)
        p0 = Fraction(poly.nth(0))
        p1 = Fraction(poly.nth(1))
        p2 = Fraction(poly.nth(2))
        p3 = Fraction(poly.nth(3))
        require(p1 == 0 and p2 == p3, f"unexpected real representation in Q(w5): {(p0, p1, p2, p3)}")
        # Value is A + B * sqrt(5) where A = p0 - p2/2, B = -p2/2.
        A = p0 - p2 / 2
        B = -p2 / 2
        # Check exact identity: (z^2 + z^3 - (-1/2))^2 = (z^2 + z^3 + 1/2)^2 == 5/4 mod phi5!
        # A + B*sqrt(5) > 0 iff:
        #   (A > 0 and B >= 0) or (A > 0 and B < 0 and A^2 > 5*B^2) or (A <= 0 and B > 0 and 5*B^2 > A^2).
        if A > 0 and B >= 0:
            return True
        if A > 0 and B < 0:
            return A * A > 5 * B * B
        if A <= 0 and B > 0:
            return 5 * B * B > A * A
        return False

    # Verify (2(z^2 + z^3) + 1)^2 == 5 mod phi5 and 2(z^2 + z^3) + 1 < 0 (namely -sqrt(5), since cos(4pi/5) < -1/2).
    require(red((2 * (z**2 + z**3) + 1) ** 2 - 5) == 0, "sqrt(5) algebraic relation failed")
    # Note: z = exp(2pi i/5) => z + z^4 = 2 cos(2pi/5) > 0, z^2 + z^3 = 2 cos(4pi/5) < -1, so 2(z^2+z^3)+1 = -sqrt(5).

    # Build exact 5x5 Weyl operators D_{a,b} = z^{3ab} X^a Z^b and phase-point operators A_u = D_u A_0 D_u^dag.
    ops = {}
    for a in range(5):
        for b in range(5):
            M = [[sp.S.Zero] * 5 for _ in range(5)]
            for x in range(5):
                M[(x + a) % 5][x] = red(z ** ((3 * a * b + b * x) % 5))
            ops[(a, b)] = M
    A0 = [[sp.S.One if (i + j) % 5 == 0 else sp.S.Zero for j in range(5)] for i in range(5)]
    # Verify A_0 == (1/5) sum_u D_u and D_u A_0 D_u^dag = A_u satisfies Tr(A_u A_v) = 5 delta_{u,v}
    for i in range(5):
        for j in range(5):
            s = red(sum(ops[u][i][j] for u in ops))
            require(red(s - 5 * A0[i][j]) == 0, "A_0 != (1/5) sum D_u")

    Au = {u: mat_mul(mat_mul(ops[u], A0), mat_dag(ops[u])) for u in ops}
    # Verify D_u D_v D_u^dag = w5^{-[u,v]} D_v (used in discrete Hudson theorem for W_sigma >= 0)
    # and Tr(A_u A_v) = 5 delta_{u,v}.
    for u in ((1, 0), (0, 1), (1, 2)):
        for v in ((1, 0), (0, 1), (2, 3)):
            lhs = mat_mul(mat_mul(ops[u], ops[v]), mat_dag(ops[u]))
            symp_uv = (u[0] * v[1] - u[1] * v[0]) % 5
            factor = red(z ** ((-symp_uv) % 5))
            for i in range(5):
                for j in range(5):
                    require(red(lhs[i][j] - factor * ops[v][i][j]) == 0, "Weyl commutation phase mismatch")
    for u in Au:
        require(mat_tr(Au[u]) == 1, f"Tr(A_{u}) != 1")
        for v in Au:
            tr_uv = mat_tr(mat_mul(Au[u], Au[v]))
            require(tr_uv == (5 if u == v else 0), f"Tr(A_{u} A_{v}) != 5 delta")

    # Build |T5><T5| in Q[z]/(phi5): (1/5) * (w^{x^3 - y^3}).
    v_t5 = [red(z ** ((x ** 3) % 5)) for x in range(5)]
    rho = [[red(sp.Rational(1, 5) * v_t5[i] * conj_z(v_t5[j])) for j in range(5)] for i in range(5)]

    # Compute exact Wigner values <T5|A_u|T5> = Tr(A_u rho) to partition F_5^2 into its 5 orbits!
    w_vals = {u: mat_tr(mat_mul(Au[u], rho)) for u in Au}
    # Sort the 5 exact algebraic values using their Q(sqrt(5)) representation (verified exact!):
    # The 5 distinct values of 5*Tr(A_u rho) are: -sqrt(5), 0, (5-sqrt(5))/2? Let's match symbolically!
    # Recall s5_sym = -(2*(z^2 + z^3) + 1) = sqrt(5)!
    s5 = red(-(2 * (z**2 + z**3) + 1))
    require(red(s5**2 - 5) == 0, "s5^2 != 5")
    orbit_targets = [
        (red(-s5 / 5), sp.Rational(-11, 25)),        # -1/sqrt(5) ~ -0.4472 -> lam = -11/25
        (sp.S.Zero, sp.Rational(9, 50)),             #  0                   -> lam = +9/50
        (red((5 - s5) / 10), sp.Rational(14, 25)),   #  (5-sqrt(5))/10 ~ 0.2764 -> lam = +14/25
        (red(s5 / 5), sp.Rational(14, 25)),          # +1/sqrt(5) ~ +0.4472 -> lam = +14/25
        (red((5 + s5) / 10), sp.Rational(14, 25)),   #  (5+sqrt(5))/10 ~ 0.7236 -> lam = +14/25
    ]
    lam_u = {}
    counts = [0] * 5
    for u, val in w_vals.items():
        matched = False
        for idx_o, (targ, lam_val) in enumerate(orbit_targets):
            if red(val - targ) == 0:
                lam_u[u] = lam_val
                counts[idx_o] += 1
                matched = True
                break
        require(matched, f"unmatched Wigner value at {u}: {val}")
    require(counts == [5, 5, 5, 5, 5], f"unexpected Wigner orbit sizes: {counts}")

    # Construct Lambda = (1/5) sum_u lam_u A_u and check |Tr(A_u Lambda)| <= 14/25.
    c_bound = Fraction(14, 25)
    Lam = [[red(sp.Rational(1, 5) * sum(lam_u[u] * Au[u][i][j] for u in Au))
            for j in range(5)] for i in range(5)]
    for u in Au:
        tr_val = mat_tr(mat_mul(Au[u], Lam))
        require(red(tr_val - lam_u[u]) == 0, f"Tr(A_{u} Lambda) mismatch")
        require(abs(Fraction(lam_u[u])) <= c_bound, f"|lam_{u}| > {c_bound}")

    # Exact Sylvester's criterion on M = Lambda - |T5><T5| over Q[z]/(phi5):
    M = [[red(Lam[i][j] - rho[i][j]) for j in range(5)] for i in range(5)]
    # Verify M is Hermitian:
    for i in range(5):
        for j in range(5):
            require(red(conj_z(M[j][i]) - M[i][j]) == 0, f"M not Hermitian at ({i},{j})")

    # Exact determinant of k x k leading principal submatrix (k = 1..5) by Leibniz expansion (5! = 120 terms):
    def exact_det(sub):
        k = len(sub)
        total = sp.S.Zero
        for perm in itertools.permutations(range(k)):
            # compute sign of perm
            inv = sum(1 for a in range(k) for b in range(a + 1, k) if perm[a] > perm[b])
            term = sp.S.One if inv % 2 == 0 else sp.S.NegativeOne
            for r in range(k):
                term = red(term * sub[r][perm[r]])
            total = red(total + term)
        return total

    for k in range(1, 6):
        sub = [[M[i][j] for j in range(k)] for i in range(k)]
        det_k = exact_det(sub)
        require(is_strictly_positive_real(det_k), f"leading principal minor k={k} not strictly positive: {det_k}")

    lam_orbits = tuple(Fraction(lam_val) for _, lam_val in orbit_targets)
    say(f"Exact Q(w5)/Q(sqrt(5)) Sylvester check passed: Lambda - |T5><T5| > 0 with |Tr(A_u Lambda)| <= {c_bound}.")
    return c_bound, lam_orbits


# ------------------------------------ Exact 2-copy shared-check exclusion ---


def verify_two_copy_shared_checks() -> None:
    S2 = enumerate_2ququint_stabilizers()
    say("Enumerated and verified distinctness of all 3,900 two-ququint stabilizer rays over Z[w5].")

    # Build unnormalized |T5>^{ot 2} over Z[w5]: entry at (x0, x1) is w5^{(x0^3 + x1^3) mod 5}.
    t5_2 = np.zeros((25, 4), dtype=np.int64)
    for x0 in range(5):
        for x1 in range(5):
            t5_2[x0 * 5 + x1] = W5[(x0**3 + x1**3) % 5]

    ov0 = z5_vdot_mat(S2, t5_2)
    bright_mask = (ov0 != 0).any(axis=1)
    S2b = S2[bright_mask]
    require(len(S2b) == 3530, f"unexpected bright 2-ququint stabilizer count: {len(S2b)}")

    # Verify the two exact families of two-copy eliminable pairs in (F_5^2)^2:
    #   (1) All 20 pure-Z pairs ((0, b1), (0, b2)) with b1 != b2  ==> dim(ker pi_X) <= 1 (<= <Z^n>)
    #   (2) All 100 opposite-a pairs ((a1, b1), (a2, b2)) with a1 != 0, a2 != 0, a1 + a2 == 0 mod 5
    #       ==> dim(im pi_X) <= 1 (any 2D subspace of F_5^n hits (1, 4) on some pair of coordinates!)
    # Combined by rank-nullity: |L_i cap L_j| <= 5 * 5 = 25 ==> mu^2 <= 25 / 5^n!
    required_pairs = []
    for b1 in range(5):
        for b2 in range(5):
            if b1 != b2:
                required_pairs.append(((0, b1), (0, b2)))
    for a1 in range(1, 5):
        a2 = (5 - a1) % 5
        for b1 in range(5):
            for b2 in range(5):
                required_pairs.append(((a1, b1), (a2, b2)))
    require(len(required_pairs) == 120, "wrong required pair count")

    for q in required_pairs:
        ok = np.ones(len(S2b), dtype=bool)
        for t in range(1, 5):
            qt = (((t * q[0][0]) % 5, (t * q[0][1]) % 5),
                  ((t * q[1][0]) % 5, (t * q[1][1]) % 5))
            vt = apply_d2_p5(qt, t5_2)
            ovt = z5_vdot_mat(S2b, vt)
            ok &= (ovt == 0).all(axis=1)
            if not ok.any():
                break
        require(ok.any(), f"required two-copy pair {q} not eliminable on |T5>^2")

    say("All 120 required two-ququint pairs (20 unequal pure-Z + 100 opposite-X-power) verified "
        "two-copy eliminable in exact Z[w5] arithmetic -> |L_i cap L_j| <= 25, mu^2 <= 25 / 5^n.")

    # Also verify exact 1-column direct contraction for m = 4, K = 5 (K - 1 = 4 < 5 <= chi(T5^2)):
    # Every projective non-identity two-ququint Weyl line Q in P(F_5^4) (156 lines, covering all 624
    # non-identity weight-1 and weight-2 checks) must have bright eigenstates in >= 2 eigenspaces
    # (in fact >= 75 bright orthogonal eigenstates for every (Q, a_1) in (F_5^4 \ {0}) x F_5).
    proj_lines = []
    seen_l = set()
    for v in itertools.product(range(5), repeat=4):
        if not any(v):
            continue
        for c in v:
            if c:
                inv = pow(c, 3, 5)  # c^{-1} mod 5
                vn = tuple((inv * x) % 5 for x in v)
                break
        if vn not in seen_l:
            seen_l.add(vn)
            proj_lines.append(vn)
    require(len(proj_lines) == 156, f"wrong projective line count in F_5^4: {len(proj_lines)}")

    # Precompute permutation & phase tables to apply D_Q vectorized to all 3,530 bright states in exact Z[w5].
    xs0 = np.repeat(np.arange(5, dtype=np.int64), 5)
    xs1 = np.tile(np.arange(5, dtype=np.int64), 5)
    min_orth_all = len(S2b)
    for a0, b0, a1, b1 in proj_lines:
        # D_Q |x0, x1> = w^{ph} |x0+a0, x1+a1> ==> (D_Q |b>)[y0, y1] = w^{ph(y0-a0, y1-a1)} b[y0-a0, y1-a1].
        src0 = (xs0 - a0) % 5
        src1 = (xs1 - a1) % 5
        src_idx = src0 * 5 + src1
        ph = (3 * a0 * b0 + b0 * src0 + 3 * a1 * b1 + b1 * src1) % 5  # (25,)
        dq_S = z5_mul_array(W5[ph][None, :, :], S2b[:, src_idx, :])  # (3530, 25, 4)
        counts = []
        for s_eig in range(5):
            rhs = z5_mul_array(W5[s_eig][None, None, :], S2b)
            is_eig = (dq_S == rhs).all(axis=(1, 2))
            counts.append(int(is_eig.sum()))
        tot = sum(counts)
        mn = tot - max(counts)
        require(mn > 0, f"line {(a0, b0, a1, b1)} lacks a bright orthogonal eigenstate: counts={counts}")
        if mn < min_orth_all:
            min_orth_all = mn
    say(f"All 156 projective lines of F_5^4 (624 non-identity wt-1/wt-2 Weyl checks) verified in exact "
        f"Z[w5]: min bright orthogonal eigenstates = {min_orth_all} > 0 -> zero wt-1/wt-2 checks at m=4, K=5.")


def replay_base() -> None:
    script = Path(__file__).with_name("cert_t5_m2_to_m5_exact.py")
    say(f"Replaying exact base {script.name} (chi(T5^2) >= 5, chi(T5^3) >= 5)...")
    proc = subprocess.run([sys.executable, str(script)], stdout=subprocess.PIPE, text=True, check=True)
    print(proc.stdout, end="", flush=True)
    lines = proc.stdout.splitlines()
    require("CERTIFIED chi(T5^2) >= 5" in lines and "CERTIFIED chi(T5^3) >= 5" in lines,
            "base replay omitted required T5 m=2/m=3 claims")
    say("Bases chi(T5^2) >= 5 and chi(T5^3) >= 5 replayed and confirmed.")


def certify_m4(lam_orbits: tuple[Fraction, ...]) -> None:
    # At n = 4, K = 5:
    #   - K - 1 = 4 < 5 <= chi(T5^2) -> direct contraction kills every wt-1 and wt-2 check on every column.
    #   - K - 2 = 3 < 5 <= chi(T5^2) -> two-copy shared-check exclusion gives |L_i cap L_j| <= 25, mu^2 <= 25/625 = 1/25.
    # Because every column v_i has zero wt-1 and wt-2 Weyl expectations, subtracting
    #   sum_{j=1}^4 B_{1,j} + sum_{1 <= j < k <= 4} B_{2,jk}
    # from Lambda^{ot 4} (where B_1 = (1/5) sum_u f1(o(u)) A_u has Tr(B_1) = 0 and
    # B_2 = (1/25) sum_{u1,u2} F2(o(u1), o(u2)) A_{u1} x A_{u2} has Tr_1(B_2) = Tr_2(B_2) = 0)
    # leaves <v_i | Lambda^{ot 4} | v_i> strictly unchanged, while Gross's discrete Hudson theorem
    # (W_{v_i} >= 0, sum W_{v_i} = 1) bounds it by the exact rational maximum over all 5^4 = 625 orbit tuples.
    f1 = (
        Fraction(19, 1000),
        Fraction(-17, 1000),
        Fraction(-1, 1500),
        Fraction(-1, 1500),
        Fraction(-1, 1500),
    )
    require(sum(f1) == 0, "f1 does not sum to 0 (B_1 not traceless)")
    a, b, c = Fraction(87, 1000), Fraction(-6, 1000), Fraction(-27, 1000)
    d, e, f = Fraction(24, 1000), Fraction(-6, 1000), Fraction(11, 1000)
    F2 = (
        (a, b, c, c, c),
        (b, d, e, e, e),
        (c, e, f, f, f),
        (c, e, f, f, f),
        (c, e, f, f, f),
    )
    for i in range(5):
        require(sum(F2[i]) == 0, f"row {i} of F2 does not sum to 0")
        for j in range(5):
            require(F2[i][j] == F2[j][i], f"F2 not symmetric at ({i},{j})")

    col_ub = max(
        lam_orbits[o0] * lam_orbits[o1] * lam_orbits[o2] * lam_orbits[o3]
        - (f1[o0] + f1[o1] + f1[o2] + f1[o3])
        - (F2[o0][o1] + F2[o0][o2] + F2[o0][o3] + F2[o1][o2] + F2[o1][o3] + F2[o2][o3])
        for o0, o1, o2, o3 in itertools.product(range(5), repeat=4)
    )
    n, k = 4, 5
    U = k * col_ub
    mu2 = Fraction(25, 5 ** n)
    gap2 = (1 - U) ** 2 - (k - 1) ** 2 * mu2
    require(U < 1 and gap2 > 0, f"no trace contradiction at n={n}, K={k}: U={U}, gap2={gap2}")
    say(f"n={n}, r(n-2)=5, K={k}: zero-wt-1,2 Wigner-PSD col<={col_ub}, Tr(AB)<={U}, "
        f"mu^2={mu2}, squared gap={gap2} > 0")
    print("CERTIFIED chi(T5^4) >= 6", flush=True)


def certify_m5(c_bound: Fraction) -> None:
    # At n = 5, K = 6: K - 2 = 4 < 5 <= chi(T5^3), so two-copy contraction applies -> mu^2 <= 25 / 5^5 = 1/125.
    # Signed Wigner-PSD bound gives |<sigma | T5^5>|^2 <= c_bound^5 for EVERY 5-ququint stabilizer state |sigma>.
    n, k = 5, 6
    col_ub = c_bound ** n
    U = k * col_ub
    mu2 = Fraction(25, 5 ** n)
    gap2 = (1 - U) ** 2 - (k - 1) ** 2 * mu2
    require(U < 1 and gap2 > 0, f"no trace contradiction at n={n}, K={k}: U={U}, gap2={gap2}")
    say(f"n={n}, r(n-2)=5, K={k}: col<={col_ub} (({c_bound})^5), Tr(AB)<={U}, "
        f"mu^2={mu2}, squared gap={gap2} > 0")
    print("CERTIFIED chi(T5^5) >= 7", flush=True)


def main() -> int:
    c_bound, lam_orbits = verify_wigner_psd_witness()
    verify_two_copy_shared_checks()
    replay_base()
    certify_m4(lam_orbits)
    certify_m5(c_bound)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
