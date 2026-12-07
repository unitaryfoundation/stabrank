"""Exact three-copy Bell-contraction and Galois second-moment lower bounds for H3.

Replays the exact base chi(|H3>^{ot 4}) >= 5 (and chi(|H3>^{ot 3}) >= 4 inside
verify_challenge/cert_h3_m4_to_m6_rank5_exact.py, ~13 s), then uses exact
three-qutrit stabilizer contractions over Z[omega_3] (via the Galois split
h_+^{ot 3} = psi_0 + sqrt(3) psi_1 over Q(omega_3)) and the two-endpoint Galois
second moment M^2 = (sum_j (F_j + F_j^dag)/2)^2 with the disjoint-matching bound
to certify:
  chi(|H3>^{ot 6}) >= 6
  chi(|H3>^{ot 7}) >= 7
  chi(|H3>^{ot 8}) >= 7
  chi(|H3>^{ot 9}) >= 8
  chi(|H3>^{ot 10}) >= 9

Zero floating-point operations anywhere in the certificate. See research/h3_bell_moments/proof.md.

Printed claims:
  CERTIFIED chi(H3^6) >= 6
  CERTIFIED chi(H3^7) >= 7
  CERTIFIED chi(H3^8) >= 7
  CERTIFIED chi(H3^9) >= 8
  CERTIFIED chi(H3^10) >= 9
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


# ------------------------------------------- Exact Z[w3] int64 arithmetic ---

W3_A = np.array([1, 0, -1], dtype=np.int64)
W3_B = np.array([0, 1, -1], dtype=np.int64)


def zdot_mat(sa: np.ndarray, sb: np.ndarray, va: np.ndarray, vb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact Hermitian inner product S^dagger @ V in Z[w3] using int64 matrix multiply."""
    ra = (sa - sb) @ va + sb @ vb
    rb = sa @ vb - sb @ va
    return ra, rb


def rref_matrices_f3(n: int, k: int):
    for pivots in itertools.combinations(range(n), k):
        non_pivots = [j for j in range(n) if j not in pivots]
        free = [(r, c) for r in range(k) for c in non_pivots if c > pivots[r]]
        for vals in itertools.product(range(3), repeat=len(free)):
            W = np.zeros((k, n), dtype=np.int64)
            for r in range(k):
                W[r, pivots[r]] = 1
            for (r, c), v in zip(free, vals):
                W[r, c] = v
            yield W, non_pivots


def enumerate_3qutrit_stabilizers() -> tuple[np.ndarray, np.ndarray]:
    """Enumerate all 30,240 three-qutrit stabilizer rays over Z[w3] as int64 (SA, SB)."""
    n, p = 3, 3
    powers = np.array([9, 3, 1], dtype=np.int64)
    blocks_a, blocks_b = [], []
    for k in range(n + 1):
        Y = np.array(list(itertools.product(range(p), repeat=k)), dtype=np.int64) if k > 0 else np.zeros((1, 0), dtype=np.int64)
        q_idx = [(i, j) for i in range(k) for j in range(i, k)]
        if k == 0:
            ph_flat = np.zeros((1, 1), dtype=np.int64)
        else:
            q_terms = np.array([[y[i] * y[j] for i, j in q_idx] for y in Y], dtype=np.int64)
            q_combos = np.array(list(itertools.product(range(p), repeat=len(q_idx))), dtype=np.int64)
            l_combos = np.array(list(itertools.product(range(p), repeat=k)), dtype=np.int64)
            ph = ((q_combos @ q_terms.T)[:, None, :] + (l_combos @ Y.T)[None, :, :]) % 3
            ph_flat = ph.reshape(-1, 3 ** k)
        pa, pb = W3_A[ph_flat], W3_B[ph_flat]
        for W, non_pivots in rref_matrices_f3(n, k):
            YW = (Y @ W) % 3 if k > 0 else np.zeros((1, n), dtype=np.int64)
            for free in itertools.product(range(p), repeat=n - k):
                x0 = np.zeros(n, dtype=np.int64)
                x0[non_pivots] = free
                coords = ((x0[None, :] + YW) % 3) @ powers
                va = np.zeros((len(pa), 27), dtype=np.int64)
                vb = np.zeros((len(pb), 27), dtype=np.int64)
                va[:, coords] = pa
                vb[:, coords] = pb
                blocks_a.append(va)
                blocks_b.append(vb)
    SA = np.concatenate(blocks_a, axis=0)
    SB = np.concatenate(blocks_b, axis=0)
    expected = 27 * 4 * 10 * 28
    require(len(SA) == expected, f"wrong 3-qutrit stabilizer count: {len(SA)}")
    nz = (SA != 0) | (SB != 0)
    require(nz.any(axis=1).all(), "zero stabilizer ray")
    first = np.argmax(nz, axis=1)
    idx = np.arange(len(SA))
    fa, fb = SA[idx, first], SB[idx, first]
    ca, cb = fa - fb, -fb
    canon_a = ca[:, None] * SA - cb[:, None] * SB
    canon_b = ca[:, None] * SB + cb[:, None] * SA - cb[:, None] * SB
    packed = np.ascontiguousarray(np.concatenate([canon_a.astype(np.int8), canon_b.astype(np.int8)], axis=1))
    view = packed.view(np.dtype((np.void, packed.shape[1])))
    require(len(np.unique(view)) == expected, "duplicate 3-qutrit stabilizer ray")
    return SA, SB


# ----------------------------------------- 3-qutrit Weyl operators (exact) --


def build_weyl3_action(r: tuple[int, int, int, int, int, int]) -> tuple[np.ndarray, np.ndarray]:
    a0, b0, a1, b1, a2, b2 = r
    dst = np.empty(27, dtype=np.int64)
    ph = np.empty(27, dtype=np.int64)
    for x0 in range(3):
        p0 = 2 * a0 * b0 + b0 * x0
        nx0 = (x0 + a0) % 3
        for x1 in range(3):
            p1 = p0 + 2 * a1 * b1 + b1 * x1
            nx1 = (x1 + a1) % 3
            for x2 in range(3):
                idx = x0 * 9 + x1 * 3 + x2
                dst[idx] = nx0 * 9 + nx1 * 3 + ((x2 + a2) % 3)
                ph[idx] = (p1 + 2 * a2 * b2 + b2 * x2) % 3
    return dst, ph


def apply_weyl3_cols(r: tuple[int, int, int, int, int, int],
                     va: np.ndarray, vb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dst, ph = build_weyl3_action(r)
    wa, wb = W3_A[ph][:, None], W3_B[ph][:, None]
    out_a = np.zeros_like(va)
    out_b = np.zeros_like(vb)
    out_a[dst] = wa * va - wb * vb
    out_b[dst] = wa * vb + wb * va - wb * vb
    return out_a, out_b


def eigenphases_on_rows(r: tuple[int, int, int, int, int, int],
                        SA: np.ndarray, SB: np.ndarray) -> np.ndarray:
    dst, ph = build_weyl3_action(r)
    wa, wb = W3_A[ph][None, :], W3_B[ph][None, :]
    img_a = np.empty_like(SA)
    img_b = np.empty_like(SB)
    img_a[:, dst] = wa * SA - wb * SB
    img_b[:, dst] = wa * SB + wb * SA - wb * SB
    out = np.full(len(SA), -1, dtype=np.int64)
    for c in range(3):
        ca, cb = int(W3_A[c]), int(W3_B[c])
        sa_c = ca * SA - cb * SB
        sb_c = ca * SB + cb * SA - cb * SB
        match = (img_a == sa_c).all(axis=1) & (img_b == sb_c).all(axis=1)
        out[match] = c
    return out


def symp1(u: tuple[int, int], v: tuple[int, int]) -> int:
    return (u[0] * v[1] - u[1] * v[0]) % 3


def symp2(u: tuple[tuple[int, int], tuple[int, int]],
          v: tuple[tuple[int, int], tuple[int, int]]) -> int:
    return (symp1(u[0], v[0]) + symp1(u[1], v[1])) % 3


def canon6(v: tuple[int, ...]) -> tuple[int, ...]:
    for c in v:
        if c != 0:
            return v if c == 1 else tuple((2 * x) % 3 for x in v)
    return v


# ------------------------------------ Symbolic geometry & matching bound ----


ORB_A = frozenset({(0, 1), (0, 2), (1, 0), (2, 0)})
ORB_B = frozenset({(1, 1), (1, 2), (2, 1), (2, 2)})


def check_target_and_matching_bound() -> tuple[np.ndarray, np.ndarray]:
    """Symbolically verify |H3>, Galois conjugate |H3->, H_op = (F+F^dag)/2,
    orbit symplectic disjointness, and the exact matching bound <(H_j + H_k)^2> <= 2."""
    r3 = sp.sqrt(3)
    w3 = sp.Rational(-1, 2) + sp.I * r3 / 2
    h3 = orbit_state("H3")
    hp = sp.Matrix([1 + r3, 1, 1]) / sp.sqrt(6 + 2 * r3)
    hm = sp.Matrix([1 - r3, 1, 1]) / sp.sqrt(6 - 2 * r3)
    require(sp.simplify(h3 - hp) == sp.zeros(3, 1), "orbit_state('H3') mismatch")
    require(sp.simplify(h3[0]) != 0, "projection amplitude <0|H3> vanishes")
    require(sp.simplify((hp.H * hp)[0] - 1) == 0 and sp.simplify((hm.H * hm)[0] - 1) == 0,
            "endpoints not normalized")
    require(sp.simplify((hp.H * hm)[0]) == 0, "Galois endpoints not orthogonal")

    # Qutrit Fourier transform F and Hermitian H_op = (F + F^dag)/2
    F = sp.Matrix([[w3 ** ((x * y) % 3) for y in range(3)] for x in range(3)]) / r3
    require(sp.simplify(F.H * F - sp.eye(3)) == sp.zeros(3, 3), "F not unitary")
    H_op = sp.simplify((F + F.H) / 2)
    # Eigenvalues: +1 on |H3+>, -1 on |H3->, 0 on |S> = (0, 1, -1)/sqrt(2) (since F|S> = i|S>!).
    s_vec = sp.Matrix([0, 1, -1]) / sp.sqrt(2)
    require(sp.simplify(H_op * hp - hp) == sp.zeros(3, 1), "H_op |H3+> != +|H3+>")
    require(sp.simplify(H_op * hm + hm) == sp.zeros(3, 1), "H_op |H3-> != -|H3->")
    require(sp.simplify(H_op * s_vec) == sp.zeros(3, 1), "H_op |S> != 0")

    # Verify Weyl expansion of H_op and H_op^2:
    #   H_op = (1 / (2 sqrt(3))) (sum_{u in A} D_u - sum_{v in B} D_v)
    #   H_op^2 = (2/3) I + (1/6) sum_{u != 0} D_u = I - |S><S|.
    X = sp.Matrix([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
    Z = sp.diag(1, w3, w3**2)
    ops1 = {(a, b): sp.simplify((w3 ** ((2 * a * b) % 3)) * (X**a) * (Z**b))
            for a in range(3) for b in range(3)}
    H2 = sp.simplify(H_op * H_op)
    for u, D in ops1.items():
        c1 = sp.simplify(sp.trace(D.H * H_op) / 3)
        c2 = sp.simplify(sp.trace(D.H * H2) / 3)
        want1 = sp.S.Zero if u == (0, 0) else (1 / (2 * r3) if u in ORB_A else -1 / (2 * r3))
        want2 = sp.Rational(2, 3) if u == (0, 0) else sp.Rational(1, 6)
        require(sp.simplify(c1 - want1) == 0, f"H_op coeff mismatch at {u}: {c1}")
        require(sp.simplify(c2 - want2) == 0, f"H_op^2 coeff mismatch at {u}: {c2}")

    # Verify symplectic separation of orbits A and B:
    # Any two non-parallel vectors in F_3^2 have nonzero pairing, so in particular:
    #   - Every u in A and v in B satisfy [u, v] != 0.
    #   - Two vectors in A commute iff they are proportional (same projective line).
    #   - Two vectors in B commute iff they are proportional.
    for u in ORB_A:
        for v in ORB_B:
            require(symp1(u, v) != 0, f"A and B commute at {u}, {v}")
    for orb in (ORB_A, ORB_B):
        for u in orb:
            for v in orb:
                prop = (v == u) or (v == ((2 * u[0]) % 3, (2 * u[1]) % 3))
                require((symp1(u, v) == 0) == prop, f"intra-orbit commutation check failed: {u}, {v}")

    # Exhaustively verify the exact 2-site bound Tr(rho * (H_j + H_k)^2) <= 11/6 < 2
    # for EVERY isotropic subgroup S_{jk} <= F_3^4 avoiding (A x A) U (B x B) and EVERY character phi: S_{jk} -> F_3!
    # Using exact Weyl coefficients:
    #   (H_j + H_k)^2 = H_j^2 + H_k^2 + 2 H_j H_k
    #                 = (4/3) I + (1/6) sum_{u != 0} (D_{u,j} + D_{u,k})
    #                   + (1/6) sum_{u,v != 0} sgn(u) sgn(v) D_{u,j} D_{v,k}
    # where sgn(u) = +1 for u in A, -1 for u in B.
    # For a stabilizer density matrix rho = (1/9) sum_{w in S} w^{-phi(w)} D_w:
    #   Tr(rho * D_w) = w^{phi(w)} if w in S, else 0.
    # Note: since S is closed under negation and phi(-w) = -phi(w), paired terms (w, -w) give
    #   w^{phi(w)} + w^{-phi(w)} = 2 if phi(w) == 0 else -1!
    def hsum_coeff(w: tuple[tuple[int, int], tuple[int, int]]) -> Fraction:
        u, v = w
        if u == (0, 0) and v == (0, 0):
            return Fraction(4, 3)
        if u == (0, 0) or v == (0, 0):
            return Fraction(1, 6)
        su = 1 if u in ORB_A else -1
        sv = 1 if v in ORB_A else -1
        return Fraction(su * sv, 6)

    # Enumerate ALL isotropic subgroups S <= F_3^4 (dim 0: 1, dim 1: 40, dim 2: 40) avoiding (A x A) U (B x B):
    p2_all = [(u, v) for u in itertools.product(range(3), repeat=2)
              for v in itertools.product(range(3), repeat=2)]
    p2_nz = [w for w in p2_all if w != ((0, 0), (0, 0))]

    def scale2(w, c):
        return (((w[0][0] * c) % 3, (w[0][1] * c) % 3), ((w[1][0] * c) % 3, (w[1][1] * c) % 3))

    def add2(x, y):
        return (((x[0][0] + y[0][0]) % 3, (x[0][1] + y[0][1]) % 3),
                ((x[1][0] + y[1][0]) % 3, (x[1][1] + y[1][1]) % 3))

    def is_forbidden(w):
        u, v = w
        return (u in ORB_A and v in ORB_A) or (u in ORB_B and v in ORB_B)

    def canon2(w):
        for x in (w[0][0], w[0][1], w[1][0], w[1][1]):
            if x != 0:
                return w if x == 1 else scale2(w, 2)
        return w

    lines2 = sorted({canon2(w) for w in p2_nz})
    require(len(lines2) == 40, "wrong line count in F_3^4")

    max_pair_val = Fraction(0, 1)
    checked_pairs = 0
    # dim 0: {0} -> val = 4/3
    max_pair_val = max(max_pair_val, Fraction(4, 3))
    checked_pairs += 1
    # dim 1: <g> avoiding forbidden
    for g in lines2:
        if is_forbidden(g):
            continue
        for c in range(3):
            real_sum = 2 if c == 0 else -1  # w^c + w^{-c}
            val = Fraction(4, 3) + hsum_coeff(g) * real_sum
            max_pair_val = max(max_pair_val, val)
            checked_pairs += 1
    # dim 2: Lagrangians avoiding forbidden
    seen_lag = set()
    for i, g1 in enumerate(lines2):
        for g2 in lines2[i + 1:]:
            if symp2(g1, g2) != 0:
                continue
            S_set = frozenset(add2(scale2(g1, a), scale2(g2, b)) for a in range(3) for b in range(3))
            if len(S_set) != 9 or S_set in seen_lag:
                continue
            seen_lag.add(S_set)
            if any(is_forbidden(w) for w in S_set):
                continue
            # Evaluate over all 9 linear characters phi(a*g1 + b*g2) = (a*c1 + b*c2) mod 3:
            proj_in_S = sorted({canon2(w) for w in S_set if w != ((0, 0), (0, 0))})
            require(len(proj_in_S) == 4, "bad Lagrangian")
            for c1 in range(3):
                for c2 in range(3):
                    # Compute phi on all elements of S_set
                    phi_map = {}
                    for a in range(3):
                        for b in range(3):
                            phi_map[add2(scale2(g1, a), scale2(g2, b))] = (a * c1 + b * c2) % 3
                    val = Fraction(4, 3)
                    for ln in proj_in_S:
                        ph_ln = phi_map[ln]
                        val += hsum_coeff(ln) * (2 if ph_ln == 0 else -1)
                    max_pair_val = max(max_pair_val, val)
                    checked_pairs += 1
    require(max_pair_val == Fraction(11, 6), f"unexpected max <(H_j+H_k)^2>: {max_pair_val}")
    require(max_pair_val < 2, "pair bound exceeded 2")

    # Build exact Z[sqrt(3)] decomposition of unnormalized h_+^{ot 3} = psi_0 + sqrt(3) psi_1.
    # For x in {0,1,2}^3, let z0 = count of zeros in x; entry is (1 + sqrt(3))^{z0}.
    # (1+r3)^0 = 1, (1+r3)^1 = 1 + r3, (1+r3)^2 = 4 + 2 r3, (1+r3)^3 = 10 + 6 r3.
    pow_a = (1, 1, 4, 10)
    pow_b = (0, 1, 2, 6)
    psi_a = np.zeros((27, 2), dtype=np.int64)
    psi_b = np.zeros((27, 2), dtype=np.int64)  # imaginary w3 part is 0 (entries are in Z!)
    hp_raw = [1 + r3, sp.S.One, sp.S.One]
    for x0 in range(3):
        for x1 in range(3):
            for x2 in range(3):
                idx = x0 * 9 + x1 * 3 + x2
                z0 = (x0 == 0) + (x1 == 0) + (x2 == 0)
                psi_a[idx, 0] = pow_a[z0]
                psi_a[idx, 1] = pow_b[z0]
                want = sp.expand(hp_raw[x0] * hp_raw[x1] * hp_raw[x2])
                require(sp.simplify(int(psi_a[idx, 0]) + int(psi_a[idx, 1]) * r3 - want) == 0,
                        f"h_+^3 split mismatch at {idx}")

    say(f"Symbolic |H3> geometry, H_op expansion, and exact matching bound "
        f"(max <(H_j+H_k)^2> = {max_pair_val} <= 2 over {checked_pairs} allowed local states) verified.")
    return psi_a, psi_b


# ----------------------------------------- 3-copy obstructions (exact) ------


def verify_algebra_and_obstructions() -> None:
    psi_a, psi_b = check_target_and_matching_bound()
    SA, SB = enumerate_3qutrit_stabilizers()
    say("Enumerated and verified distinctness of all 30,240 three-qutrit stabilizer rays over Z[w3].")

    # Bright 3-qutrit stabilizer bras: <b | H3^3> != 0 iff (<b|psi_0>, <b|psi_1>) != (0, 0).
    oa, ob = zdot_mat(SA, SB, psi_a, psi_b)
    bright_mask = ((oa != 0) | (ob != 0)).any(axis=1)
    SAb, SBb = SA[bright_mask], SB[bright_mask]
    require(len(SAb) == 29840, f"unexpected bright 3-qutrit stabilizer count: {len(SAb)}")

    # Build all 364 projective lines of F_3^6 and exact symplectic commutation table.
    all_r = [r for r in itertools.product(range(3), repeat=6) if r != (0, 0, 0, 0, 0, 0)]
    proj_lines = sorted({canon6(r) for r in all_r})
    require(len(proj_lines) == 364, "wrong projective line count in F_3^6")
    line_to_idx = {l: i for i, l in enumerate(proj_lines)}

    Pmat = np.array(proj_lines, dtype=np.int8)
    J = np.array([
        [0, 1, 0, 0, 0, 0],
        [-1, 0, 0, 0, 0, 0],
        [0, 0, 0, 1, 0, 0],
        [0, 0, -1, 0, 0, 0],
        [0, 0, 0, 0, 0, 1],
        [0, 0, 0, 0, -1, 0],
    ], dtype=np.int8)
    comm = ((Pmat @ J @ Pmat.T) % 3) == 0

    # Verify 3-qutrit Weyl algebra on basis generators.
    eye_a = np.eye(27, dtype=np.int64)
    eye_b = np.zeros((27, 27), dtype=np.int64)
    gens = [(1,0,0,0,0,0), (0,1,0,0,0,0), (0,0,1,0,0,0), (0,0,0,1,0,0), (0,0,0,0,1,0), (0,0,0,0,0,1)]
    for g in gens:
        a1, b1 = apply_weyl3_cols(g, eye_a, eye_b)
        a2, b2 = apply_weyl3_cols(g, a1, b1)
        a3, b3 = apply_weyl3_cols(g, a2, b2)
        g2a, g2b = apply_weyl3_cols(tuple((2 * x) % 3 for x in g), eye_a, eye_b)
        require((a2 == g2a).all() and (b2 == g2b).all() and (a3 == eye_a).all() and (b3 == eye_b).all(),
                f"Weyl order check failed for {g}")

    # 1. Shared-check census on ALL 364 projective lines (728 Paulis): ALL 364/364 eliminable -> mu^2 = 3^-n!
    both_zero_mask: list[np.ndarray] = []
    for r in proj_lines:
        r2 = tuple((2 * x) % 3 for x in r)
        v1a, v1b = apply_weyl3_cols(r, psi_a, psi_b)
        o1a, o1b = zdot_mat(SAb, SBb, v1a, v1b)
        m1 = ((o1a == 0) & (o1b == 0)).all(axis=1)
        if m1.any():
            v2a, v2b = apply_weyl3_cols(r2, psi_a, psi_b)
            o2a, o2b = zdot_mat(SAb[m1], SBb[m1], v2a, v2b)
            m2_sub = ((o2a == 0) & (o2b == 0)).all(axis=1)
            mask = np.zeros(len(SAb), dtype=bool)
            mask[np.flatnonzero(m1)[m2_sub]] = True
        else:
            mask = m1
        require(mask.any(), f"shared 3-site Pauli {r} not eliminable on H3")
        both_zero_mask.append(mask)
    say("Exact 3-copy shared-check census: ALL 364/364 projective lines (728/728 Paulis) eliminable -> mu^2 = 3^-n.")

    # 2. Enumerate ALL 5,125 coisotropic subspaces of F_3^6:
    #    dim 6 (1), dim 5 (364), dim 4 (3,640), dim 3 Lagrangians (1,120).
    iso2_set = set()
    iso2_list = []
    for i in range(364):
        for j in np.flatnonzero(comm[i]):
            if j <= i:
                continue
            v1, v2 = proj_lines[i], proj_lines[int(j)]
            v3 = canon6(tuple((v1[t] + v2[t]) % 3 for t in range(6)))
            v4 = canon6(tuple((v1[t] + 2 * v2[t]) % 3 for t in range(6)))
            key = tuple(sorted((i, int(j), line_to_idx[v3], line_to_idx[v4])))
            if key not in iso2_set:
                iso2_set.add(key)
                iso2_list.append(key)
    require(len(iso2_list) == 3640, f"expected 3640 isotropic 2-spaces, got {len(iso2_list)}")

    lag_set = set()
    lag_list = []
    for a, b, c, d in iso2_list:
        common = comm[a] & comm[b]
        for k in np.flatnonzero(common):
            if k in (a, b, c, d):
                continue
            va, vb, vk = proj_lines[a], proj_lines[b], proj_lines[int(k)]
            lines_l = set()
            for ca, cb, ck in itertools.product(range(3), repeat=3):
                if ca == 0 and cb == 0 and ck == 0:
                    continue
                vv = tuple((ca * va[t] + cb * vb[t] + ck * vk[t]) % 3 for t in range(6))
                lines_l.add(line_to_idx[canon6(vv)])
            key = tuple(sorted(lines_l))
            if key not in lag_set:
                lag_set.add(key)
                lag_list.append(key)
    require(len(lag_list) == 1120, f"expected 1120 Lagrangians, got {len(lag_list)}")

    perp4 = np.array([comm[a] & comm[b] for a, b, _, _ in iso2_list], dtype=bool)
    lag_mask = np.zeros((1120, 364), dtype=bool)
    for idx_l, L in enumerate(lag_list):
        lag_mask[idx_l, list(L)] = True

    # 3. Exhaustively verify ALL 16 projective weight-2 checks in (A x A) U (B x B) x ALL 3 phases:
    #    ZERO coisotropic subspaces of ANY dimension (6, 5, 4, or 3) avoid good_R(Q, a1)!
    #    (Every Lagrangian of F_3^6 hits good_R, which implies every dim 3, 4, 5, 6 coisotropic subspace hits good_R!)
    wt2_forbid = sorted({
        canon6(u + v + (0, 0))
        for orb in (ORB_A, ORB_B)
        for u in orb for v in orb
    })
    require(len(wt2_forbid) == 16, f"expected 16 projective checks in (AxA)U(BxB), got {len(wt2_forbid)}")

    for Q in wt2_forbid:
        q_idx = line_to_idx[Q]
        qp_indices = np.flatnonzero(comm[q_idx])
        require(len(qp_indices) == 121, "wrong |P(Q^perp)|")
        ph_q = eigenphases_on_rows(Q, SAb, SBb)
        for a1 in range(3):
            other_q = (ph_q >= 0) & (ph_q != a1)
            good_mask = np.zeros(364, dtype=bool)
            for idx_r in qp_indices:
                if (other_q & both_zero_mask[int(idx_r)]).any():
                    good_mask[int(idx_r)] = True
            require(good_mask.any(), f"empty good_mask for Q={Q}, a1={a1}")
            require((comm @ good_mask).all(), f"dim-5 coisotropic survived for Q={Q}, a1={a1}")
            require((perp4 @ good_mask).all(), f"dim-4 coisotropic survived for Q={Q}, a1={a1}")
            require((lag_mask @ good_mask).all(), f"dim-3 Lagrangian survived for Q={Q}, a1={a1}")

    say("All 16 projective weight-2 checks in (A x A) U (B x B) x 3 phases verified across all 5,125 "
        "coisotropic subspaces of F_3^6: ZERO surviving spaces (0 slots, K >= 2).")


def certify_ladder(base_m3: int = 4, base_m4: int = 5) -> None:
    """Certify exact H3 lower bounds from verified bases chi(H3^3) >= 4 and chi(H3^4) >= 5."""
    floors: dict[int, int] = {1: 2, 2: 3, 3: base_m3, 4: base_m4, 5: base_m4}
    for n in range(6, 11):
        floors[n] = floors[n - 1]
        r = floors[n - 3]
        k = r + 1
        require(k >= 2 and k < 3 ** n, "invalid K")
        # M = sum_j H_{op,j}. Matching bound gives <v_i | M^2 | v_i> <= n,
        # while M^2 = n^2 on the two orthonormal Galois endpoints (d = Tr(A) = Tr(A^2) = 2).
        # Hence Tr(A |v_i><v_i|) <= n / n^2 = 1 / n.
        col_ub = Fraction(1, n)
        U = k * col_ub
        mu2 = Fraction(1, 3 ** n)
        gap2 = (2 - U) ** 2 - (2 - Fraction(4, k)) * k * (k - 1) * mu2
        if U < 2 and gap2 > 0:
            floors[n] = max(floors[n], k + 1)
            say(f"n={n:2d}, r(n-3)={r}, K={k:2d}: col<={col_ub}, Tr(AB)<={U}, "
                f"mu^2=1/{3**n}, squared gap={gap2} -> chi(H3^{n}) >= {k + 1}")
        else:
            say(f"n={n:2d}: projection from n={n-1} gives chi(H3^{n}) >= {floors[n]}")
        print(f"CERTIFIED chi(H3^{n}) >= {floors[n]}", flush=True)


def replay_base() -> None:
    script = Path(__file__).with_name("cert_h3_m4_to_m6_rank5_exact.py")
    say(f"Replaying exact base {script.name} (chi(H3^3) >= 4 and chi(H3^4) >= 5)...")
    proc = subprocess.run([sys.executable, str(script)], stdout=subprocess.PIPE, text=True, check=True)
    print(proc.stdout, end="", flush=True)
    lines = proc.stdout.splitlines()
    require("m=3 rank-3 excluded in 0 pivots modulo 2D Galois plane V_3(H3)" in lines,
            "base replay omitted m=3 rank-3 exclusion")
    require("CERTIFIED chi(H3^4) >= 5" in lines,
            "base replay omitted CERTIFIED chi(H3^4) >= 5")
    say("Bases chi(H3^3) >= 4 and chi(H3^4) >= 5 replayed and confirmed.")


def main() -> int:
    verify_algebra_and_obstructions()
    replay_base()
    certify_ladder(base_m3=4, base_m4=5)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
