"""Exact three-copy Bell-contraction and matching second-moment lower bounds for Norrell (N).

Replays the exact bases chi(|N>^{ot 3}) >= 4 and chi(|N>^{ot 4}) >= 5
(verify_challenge/cert_s_n_rank5_exact.py), then uses exact three-qutrit stabilizer
contractions over Z[omega_3], exhaustive F_3^6 coisotropic exclusion of all
(X x X) U (O x O) weight-2 checks, and the disjoint-matching quadratic second-moment
Gram bound to certify:
  chi(|N>^{ot 6}) >= 6
  chi(|N>^{ot 7}) >= 7
  chi(|N>^{ot 8}) >= 7
  chi(|N>^{ot 9}) >= 8
  chi(|N>^{ot 10}) >= 9

Zero floating-point operations anywhere in the certificate. See research/n_bell_moments/proof.md.

Printed claims:
  CERTIFIED chi(N^6) >= 6
  CERTIFIED chi(N^7) >= 7
  CERTIFIED chi(N^8) >= 7
  CERTIFIED chi(N^9) >= 8
  CERTIFIED chi(N^10) >= 9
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


# ------------------------------------ Symbolic geometry & covariance bound --


ORB_X = frozenset({(1, 0), (2, 0)})
ORB_O = frozenset({(0, 1), (0, 2), (1, 1), (1, 2), (2, 1), (2, 2)})


def check_target_and_covariance_bound() -> tuple[np.ndarray, np.ndarray]:
    """Symbolically verify |N>, single-qutrit stabilizer spectrum, weight-1 X elimination,
    non-existence of pure entangled Lagrangians avoiding (X x X) U (O x O), and Cov <= 1/36."""
    w3 = sp.Rational(-1, 2) + sp.I * sp.sqrt(3) / 2
    n_sym = orbit_state("N")
    n_want = sp.Matrix([1, 1, -2]) / sp.sqrt(6)
    require(sp.simplify(n_sym - n_want) == sp.zeros(3, 1), "orbit_state('N') mismatch")
    require(sp.simplify(n_sym[0]) != 0, "projection amplitude <0|N> vanishes")

    X = sp.Matrix([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
    Z = sp.diag(1, w3, w3**2)
    ops1 = {(a, b): sp.simplify((w3 ** ((2 * a * b) % 3)) * (X**a) * (Z**b))
            for a in range(3) for b in range(3)}
    PN = sp.simplify(n_want * n_want.H)

    # Check single-qutrit Weyl expectations <N|D_u|N> and 12 single-qutrit stabilizer overlaps:
    # For X: eigs c=0,1,2 give overlaps {0, 1/2, 1/2} (TWO bright eigenstates -> weight-1 shared X eliminable!).
    # For O (Z, XZ, XZ^2): eigs give overlaps {1/6, 1/6, 2/3} (THREE bright eigenstates!).
    exp_u = {}
    for u, D in ops1.items():
        val = sp.simplify(sp.trace(D.H * PN))
        exp_u[u] = val
    for u in ((1, 0), (0, 1), (1, 1), (1, 2)):
        D = ops1[u]
        probs = []
        for c in range(3):
            Pi = sp.simplify((sp.eye(3) + (w3 ** ((-c) % 3)) * D + (w3 ** ((-2 * c) % 3)) * (D**2)) / 3)
            pr = sp.simplify(sp.trace(Pi * PN))
            probs.append(pr)
        if u == (1, 0):
            require(sorted(probs) == [sp.S.Zero, sp.Rational(1, 2), sp.Rational(1, 2)],
                    f"wrong X-eigenstate probs on |N>: {probs}")
        else:
            require(sorted(probs) == [sp.Rational(1, 6), sp.Rational(1, 6), sp.Rational(2, 3)],
                    f"wrong {u}-eigenstate probs on |N>: {probs}")

    # Verify symplectic separation: every u in X and v in O anticommute, and within O distinct lines anticommute.
    for u in ORB_X:
        for v in ORB_O:
            require(symp1(u, v) != 0, "X and O commuted")
    for u in ORB_O:
        for v in ORB_O:
            prop = (v == u) or (v == ((2 * u[0]) % 3, (2 * u[1]) % 3))
            require((symp1(u, v) == 0) == prop, "O intra-orbit commutation check failed")

    # Verify NO two-qutrit Lagrangian avoids wt-1, (X x X), and (O x O),
    # and for EVERY single weight-2 generator Q in (X x O) U (O x X) and phase c in {0, 1, 2},
    # exact Tr(rho_Q * (P_N x P_N)) - 1/9 <= 1/36!
    p2_nz = [(u, v) for u in itertools.product(range(3), repeat=2)
             for v in itertools.product(range(3), repeat=2) if (u, v) != ((0, 0), (0, 0))]

    def scale2(w, c):
        return (((w[0][0] * c) % 3, (w[0][1] * c) % 3), ((w[1][0] * c) % 3, (w[1][1] * c) % 3))

    def add2(x, y):
        return (((x[0][0] + y[0][0]) % 3, (x[0][1] + y[0][1]) % 3),
                ((x[1][0] + y[1][0]) % 3, (x[1][1] + y[1][1]) % 3))

    def canon2(w):
        for x in (w[0][0], w[0][1], w[1][0], w[1][1]):
            if x != 0:
                return w if x == 1 else scale2(w, 2)
        return w

    def is_bad2(w):
        u, v = w
        if u == (0, 0) or v == (0, 0):
            return True
        return (u in ORB_X and v in ORB_X) or (u in ORB_O and v in ORB_O)

    lines2 = sorted({canon2(w) for w in p2_nz})
    seen_lag = set()
    for i, g1 in enumerate(lines2):
        for g2 in lines2[i + 1:]:
            if symp2(g1, g2) != 0:
                continue
            S_set = frozenset(add2(scale2(g1, a), scale2(g2, b)) for a in range(3) for b in range(3))
            if len(S_set) != 9 or S_set in seen_lag:
                continue
            seen_lag.add(S_set)
            require(any(is_bad2(w) for w in S_set if w != ((0, 0), (0, 0))),
                    f"found pure entangled Lagrangian avoiding (XxX)U(OxO): {S_set}")

    # Exact covariance check for all 12 projective weight-2 lines Q in (X x O) U (O x X) x 3 phases:
    # P_N x P_N = (1/9) sum_{u,v} exp_u[u] exp_u[v] D_u x D_v.
    # For rho_Q = (1/9)(I + w^{-c} D_Q + w^{-2c} D_Q^2), Tr(rho_Q * (P_N x P_N)) =
    #   1/9 + (1/9) * (w^c * exp_u[-Q0]*exp_u[-Q1] + w^{-c} * exp_u[Q0]*exp_u[Q1])!
    # Check directly via 9x9 exact SymPy matrices to be completely transparent.
    PP = sp.kronecker_product(PN, PN)
    xo_lines = sorted({canon2((u, v)) for u in ORB_X for v in ORB_O}
                      | {canon2((u, v)) for u in ORB_O for v in ORB_X})
    require(len(xo_lines) == 12, f"expected 12 projective lines in (XxO)U(OxX), got {len(xo_lines)}")
    max_cov = sp.S.Zero
    for q in xo_lines:
        DQ = sp.kronecker_product(ops1[q[0]], ops1[q[1]])
        DQ2 = DQ * DQ
        for c in range(3):
            rho = (sp.eye(9) + (w3 ** ((-c) % 3)) * DQ + (w3 ** ((-2 * c) % 3)) * DQ2) / 9
            val = sp.simplify(sp.trace(rho * PP) - sp.Rational(1, 9))
            require(val.is_rational, f"non-rational covariance {val}")
            if val > max_cov:
                max_cov = val
    require(max_cov == sp.Rational(1, 36), f"unexpected max covariance: {max_cov}")

    # Build unnormalized |N>^{ot 3} in Z^{27} (entries in {-8, -4, -2, 1, 2, 4}).
    n_raw = (1, 1, -2)
    vec_a = np.zeros((27, 1), dtype=np.int64)
    vec_b = np.zeros((27, 1), dtype=np.int64)
    for x0 in range(3):
        for x1 in range(3):
            for x2 in range(3):
                vec_a[x0 * 9 + x1 * 3 + x2, 0] = n_raw[x0] * n_raw[x1] * n_raw[x2]

    say("Symbolic |N> geometry, 1-qutrit overlaps, non-existence of (XxO) Lagrangians, and max Cov = 1/36 verified.")
    return vec_a, vec_b


# ----------------------------------------- 3-copy obstructions (exact) ------


def verify_algebra_and_obstructions() -> None:
    vec_a, vec_b = check_target_and_covariance_bound()
    SA, SB = enumerate_3qutrit_stabilizers()
    say("Enumerated and verified distinctness of all 30,240 three-qutrit stabilizer rays over Z[w3].")

    oa, ob = zdot_mat(SA, SB, vec_a, vec_b)
    bright_mask = ((oa != 0) | (ob != 0)).any(axis=1)
    SAb, SBb = SA[bright_mask], SB[bright_mask]
    require(len(SAb) == 28691, f"unexpected bright 3-qutrit stabilizer count for N: {len(SAb)}")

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

    # Verify 3-qutrit Weyl generator algebra.
    eye_a = np.eye(27, dtype=np.int64)
    eye_b = np.zeros((27, 27), dtype=np.int64)
    for g in [(1,0,0,0,0,0), (0,1,0,0,0,0), (0,0,1,0,0,0), (0,0,0,1,0,0), (0,0,0,0,1,0), (0,0,0,0,0,1)]:
        a1, b1 = apply_weyl3_cols(g, eye_a, eye_b)
        a2, b2 = apply_weyl3_cols(g, a1, b1)
        a3, b3 = apply_weyl3_cols(g, a2, b2)
        g2a, g2b = apply_weyl3_cols(tuple((2 * x) % 3 for x in g), eye_a, eye_b)
        require((a2 == g2a).all() and (b2 == g2b).all() and (a3 == eye_a).all() and (b3 == eye_b).all(),
                f"Weyl order check failed for {g}")

    # 1. Shared-check census on ALL 364 projective lines:
    #    357/364 are eliminable; ONLY the 3 weight-1 X lines and 4 full-weight X lines survive!
    both_zero_mask: list[np.ndarray] = []
    non_elim = []
    for r in proj_lines:
        r2 = tuple((2 * x) % 3 for x in r)
        v1a, v1b = apply_weyl3_cols(r, vec_a, vec_b)
        o1a, o1b = zdot_mat(SAb, SBb, v1a, v1b)
        m1 = ((o1a == 0) & (o1b == 0)).all(axis=1)
        if m1.any():
            v2a, v2b = apply_weyl3_cols(r2, vec_a, vec_b)
            o2a, o2b = zdot_mat(SAb[m1], SBb[m1], v2a, v2b)
            m2_sub = ((o2a == 0) & (o2b == 0)).all(axis=1)
            mask = np.zeros(len(SAb), dtype=bool)
            mask[np.flatnonzero(m1)[m2_sub]] = True
        else:
            mask = m1
        both_zero_mask.append(mask)
        if not mask.any():
            non_elim.append(r)

    expected_non_elim = sorted([
        (1, 0, 0, 0, 0, 0),
        (0, 0, 1, 0, 0, 0),
        (0, 0, 0, 0, 1, 0),
        (1, 0, 1, 0, 1, 0),
        (1, 0, 1, 0, 2, 0),
        (1, 0, 2, 0, 1, 0),
        (1, 0, 2, 0, 2, 0),
    ])
    require(non_elim == expected_non_elim, f"unexpected non-eliminable lines for N: {non_elim}")
    say("Exact 3-copy shared-check census: 357/364 projective lines eliminable; "
        "only weight-1 X (eliminated by 1-site bright eigs) and full-weight pure-X survive -> mu^2 <= 3^{1-n}.")

    # 2. Enumerate all 5,125 coisotropic subspaces of F_3^6.
    iso2_set, iso2_list = set(), []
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
    require(len(iso2_list) == 3640, "wrong isotropic 2-space count")

    lag_set, lag_list = set(), []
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
    require(len(lag_list) == 1120, "wrong Lagrangian count")

    perp4 = np.array([comm[a] & comm[b] for a, b, _, _ in iso2_list], dtype=bool)
    lag_mask = np.zeros((1120, 364), dtype=bool)
    for idx_l, L in enumerate(lag_list):
        lag_mask[idx_l, list(L)] = True

    # Cache eigenphases of lines only on demand (huge speedup!).
    eig_cache: dict[int, np.ndarray] = {}

    def get_eig(lidx: int) -> np.ndarray:
        if lidx not in eig_cache:
            eig_cache[lidx] = eigenphases_on_rows(proj_lines[lidx], SAb, SBb)
        return eig_cache[lidx]

    # 3A. Verify X x X checks: Q = (1,0,1,0,0,0) and (1,0,2,0,0,0), all 3 phases.
    #     For a1 in {1, 2}: 0 surviving slots; for a1 == 0: ONLY the single weight-2 slot (partner, 0) survives!
    for Q, partner in [((1, 0, 1, 0, 0, 0), (1, 0, 2, 0, 0, 0)),
                       ((1, 0, 2, 0, 0, 0), (1, 0, 1, 0, 0, 0))]:
        q_idx = line_to_idx[Q]
        p_idx = line_to_idx[partner]
        qp_indices = np.flatnonzero(comm[q_idx])
        ph_q = get_eig(q_idx)
        # Expected bad set = {X_1, X_2}^perp (40 lines) -> bad_perp = span{X_1, X_2} (4 lines: X1, X2, X1X2, X1X2^2).
        x1, x2 = (1, 0, 0, 0, 0, 0), (0, 0, 1, 0, 0, 0)
        x1_idx, x2_idx = line_to_idx[x1], line_to_idx[x2]
        expected_bad = sorted(int(r) for r in qp_indices if comm[x1_idx, r] and comm[x2_idx, r])
        require(len(expected_bad) == 40, "wrong |P({X1,X2}^perp)|")
        for a1 in range(3):
            other_q = (ph_q >= 0) & (ph_q != a1)
            bad = sorted(int(r) for r in qp_indices if not (other_q & both_zero_mask[int(r)]).any())
            require(bad == expected_bad, f"bad set mismatch for Q={Q} a1={a1}")
            # Since V_2 cap Q^perp <= {X1, X2}^perp ==> span{X1, X2} <= V_2^perp + <Q>,
            # at least one of {X1, X2, partner} lies in V_2^perp!
            # Check direct killing on X1, X2, and partner:
            for lidx in (x1_idx, x2_idx, p_idx):
                ph_l = get_eig(lidx)
                for c in range(3):
                    killed = (other_q & (ph_l >= 0) & (ph_l != c)).any()
                    if a1 == 0 and lidx == p_idx and c == 0:
                        require(not killed, "expected unique partner slot (partner, 0)")
                    else:
                        require(killed, f"unexpected surviving slot for Q={Q} a1={a1}: line={proj_lines[lidx]} c={c}")

    # 3B. Verify ALL 18 projective weight-2 checks in O x O x ALL 3 phases:
    #     across all 5,125 coisotropic subspaces of F_3^6, ZERO survive after direct killing!
    oo_checks = sorted({canon6(u + v + (0, 0)) for u in ORB_O for v in ORB_O})
    require(len(oo_checks) == 18, f"expected 18 projective checks in O x O, got {len(oo_checks)}")
    for Q in oo_checks:
        q_idx = line_to_idx[Q]
        qp_indices = np.flatnonzero(comm[q_idx])
        ph_q = get_eig(q_idx)
        for a1 in range(3):
            other_q = (ph_q >= 0) & (ph_q != a1)
            good_mask = np.zeros(364, dtype=bool)
            for r in qp_indices:
                if (other_q & both_zero_mask[int(r)]).any():
                    good_mask[int(r)] = True
            require(good_mask.any(), f"empty good_mask for Q={Q}, a1={a1}")
            surv5 = np.flatnonzero(~(comm @ good_mask))
            surv4 = np.flatnonzero(~(perp4 @ good_mask))
            surv3 = np.flatnonzero(~(lag_mask @ good_mask))
            needed = set(int(i) for i in surv5)
            for j in surv4:
                needed.update(iso2_list[int(j)])
            for k in surv3:
                needed.update(lag_list[int(k)])
            # For each line L in needed, find which phases c in {0, 1, 2} are NOT directly killed by other_q
            # (and note: if L == Q and c == a1, that's a forbidden shared weight-2 check!).
            surv_eigs: dict[int, list[int]] = {}
            for lidx in needed:
                if not comm[q_idx, lidx]:
                    surv_eigs[lidx] = [0, 1, 2]
                else:
                    ph_l = get_eig(lidx)
                    ok_c = []
                    for c in range(3):
                        if lidx == q_idx and c == a1:
                            continue  # forbidden shared weight-2 check (weight-2 lines are 3-copy eliminable!)
                        if not (other_q & (ph_l >= 0) & (ph_l != c)).any():
                            ok_c.append(c)
                    surv_eigs[lidx] = ok_c
            # A surviving space V is eliminated if ANY line in V^perp has ZERO surviving phases!
            require(all(not surv_eigs[int(i)] for i in surv5), f"dim-5 survived for Q={Q}, a1={a1}")
            require(all(any(not surv_eigs[l] for l in iso2_list[int(j)]) for j in surv4),
                    f"dim-4 survived for Q={Q}, a1={a1}")
            require(all(any(not surv_eigs[l] for l in lag_list[int(k)]) for k in surv3),
                    f"dim-3 survived for Q={Q}, a1={a1}")

    say("All 2 (X x X) and 18 (O x O) projective weight-2 checks x 3 phases verified across all 5,125 "
        "coisotropic subspaces of F_3^6: <= 1 forced weight-2 slot (excluded for K >= 3).")


def column_upper_bound_N(n: int) -> tuple[Fraction, tuple[int, int]]:
    """Exact upper bound on |<N^n | sigma>|^2 under no (X x X) U (O x O) weight-2 checks."""
    best: Fraction | None = None
    best_ab = (0, 0)
    for a in range(n):
        for b in (a, a + 1):
            if b >= n:
                continue
            denom = (n - a) * (n - b)
            worst = Fraction(0, 1)
            for pa in (Fraction(0, 1), Fraction(1, 3), Fraction(1, 2)):
                for pb in (Fraction(1, 6), Fraction(1, 3), Fraction(2, 3)):
                    rem = n - int(pa != Fraction(1, 3)) - int(pb != Fraction(1, 3))
                    mu = pa + pb + Fraction(n - 2, 3)
                    var = (pa * (1 - pa) + pb * (1 - pb)
                           + Fraction(2 * (n - 2), 9)
                           + 2 * (rem // 2) * Fraction(1, 36))
                    val = (var + (mu - a) * (mu - b)) / denom
                    if val > worst:
                        worst = val
            if best is None or worst < best:
                best = worst
                best_ab = (a, b)
    assert best is not None
    return best, best_ab


def certify_ladder(base_m3: int = 4, base_m4: int = 5) -> None:
    floors: dict[int, int] = {1: 2, 2: 3, 3: base_m3, 4: base_m4, 5: base_m4}
    for n in range(6, 11):
        floors[n] = floors[n - 1]
        r = floors[n - 3]
        k = r + 1
        require(k >= 3 and k < 3 ** n, "slot or padding requirement failed")
        col_ub, ab = column_upper_bound_N(n)
        U = k * col_ub
        mu2 = Fraction(3, 3 ** n)
        gap2 = (1 - U) ** 2 - (k - 1) ** 2 * mu2
        if U < 1 and gap2 > 0:
            floors[n] = max(floors[n], k + 1)
            say(f"n={n:2d}, r(n-3)={r}, K={k:2d}: (a,b)={ab}, col<={col_ub}, Tr<={U}, "
                f"mu^2=3/{3**n}, squared gap={gap2} -> chi(N^{n}) >= {k + 1}")
        else:
            say(f"n={n:2d}: projection from n={n-1} gives chi(N^{n}) >= {floors[n]}")
        print(f"CERTIFIED chi(N^{n}) >= {floors[n]}", flush=True)


def replay_base() -> None:
    script = Path(__file__).with_name("cert_s_n_rank5_exact.py")
    say(f"Replaying exact base {script.name} (chi(N^3) >= 4 and chi(N^4) >= 5)...")
    proc = subprocess.run([sys.executable, str(script)], stdout=subprocess.PIPE, text=True, check=True)
    print(proc.stdout, end="", flush=True)
    lines = proc.stdout.splitlines()
    require(any("m=3 rank-3 exclusions passed" in line for line in lines),
            "base replay omitted m=3 rank-3 exclusion")
    require("CERTIFIED chi(N^4) >= 5" in lines,
            "base replay omitted CERTIFIED chi(N^4) >= 5")
    say("Bases chi(N^3) >= 4 and chi(N^4) >= 5 replayed and confirmed.")


def main() -> int:
    verify_algebra_and_obstructions()
    replay_base()
    certify_ladder(base_m3=4, base_m4=5)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
