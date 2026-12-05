"""Exact three-copy Bell-contraction and Galois second-moment lower bounds for T3.

Replays the exact three-copy base chi(|T3>^{ot 3}) >= 7 (verify_challenge/cert_t3m3_rank7.py),
then uses exact three-qutrit stabilizer contractions over Z[omega_3] (using the Galois
decomposition |T3>^{ot 3} = psi_0 + omega_9 psi_1 + omega_9^2 psi_2 over Q(omega_3)) and
the three-endpoint Galois second moment M = |sum_j C_j|^2 to certify:
  chi(|T3>^{ot 6}) >= 9   (strictly beats the 8a record and upgrades to verified)
  chi(|T3>^{ot 7}) >= 9
  chi(|T3>^{ot 8}) >= 9
  chi(|T3>^{ot 9}) >= 11
  chi(|T3>^{ot 10}) >= 11

Zero floating-point operations anywhere in the certificate. See research/t3_bell_moments/proof.md.

Printed claims:
  CERTIFIED chi(T3^6) >= 9
  CERTIFIED chi(T3^7) >= 9
  CERTIFIED chi(T3^8) >= 9
  CERTIFIED chi(T3^9) >= 11
  CERTIFIED chi(T3^10) >= 11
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
# Element a + b * omega_3 represented by integer pair (a, b), omega_3^2 = -1 - omega_3.
# For arrays SA, SB (N, D) and VA, VB (D, M):
#   conj(a + b w) = (a - b) - b w.
#   conj(a + b w) * (c + d w) = ((a-b)c + b d) + ((a-b)d - b c + b d) w
#                             = (a c - b c + b d) + (a d - b c) w.
# Wait: check!
#   ((a-b) - b w)(c + d w) = (a-b)c + ((a-b)d - bc) w - bd w^2
#                          = (a-b)c + bd + ((a-b)d - bc + bd) w
#                          = (ac - bc + bd) + (ad - bc) w. Exact!

W3_A = np.array([1, 0, -1], dtype=np.int64)
W3_B = np.array([0, 1, -1], dtype=np.int64)


def zdot_mat(sa: np.ndarray, sb: np.ndarray, va: np.ndarray, vb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact Hermitian inner product S^dagger @ V in Z[w3] using int64 matrix multiply."""
    # Real/1-part: (sa - sb) @ va + sb @ vb
    # w-part:      sa @ vb - sb @ va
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
    """Enumerate all 30,240 three-qutrit stabilizer rays over Z[w3] as int64 (SA, SB) of shape (30240, 27)."""
    n, p = 3, 3
    powers = np.array([9, 3, 1], dtype=np.int64)
    blocks_a = []
    blocks_b = []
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
        pa = W3_A[ph_flat]
        pb = W3_B[ph_flat]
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
    require(len(SA) == expected, f"wrong 3-qutrit stabilizer count: {len(SA)} != {expected}")
    # Verify pairwise projective distinctness (canonicalize first nonzero entry to 1).
    nz = (SA != 0) | (SB != 0)
    require(nz.any(axis=1).all(), "zero stabilizer ray")
    first = np.argmax(nz, axis=1)
    idx = np.arange(len(SA))
    fa, fb = SA[idx, first], SB[idx, first]
    # Multiply each row by conj(first) = (fa - fb) - fb w:
    # (ca + cb w)(a + b w) = (ca*a - cb*b) + (ca*b + cb*a - cb*b) w.
    ca, cb = fa - fb, -fb
    canon_a = ca[:, None] * SA - cb[:, None] * SB
    canon_b = ca[:, None] * SB + cb[:, None] * SA - cb[:, None] * SB
    # Pack rows to bytes for exact uniqueness check.
    packed = np.ascontiguousarray(np.concatenate([canon_a.astype(np.int8), canon_b.astype(np.int8)], axis=1))
    view = packed.view(np.dtype((np.void, packed.shape[1])))
    require(len(np.unique(view)) == expected, "duplicate 3-qutrit stabilizer ray")
    return SA, SB


# ----------------------------------------- 3-qutrit Weyl operators (exact) --


def build_weyl3_action(r: tuple[int, int, int, int, int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Return permutation `dst` and phase `ph` (mod 3) so D_r |x> = w^{ph[x]} |dst[x]>."""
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
    """Apply D_r to column matrix (27, M) over Z[w3]."""
    dst, ph = build_weyl3_action(r)
    wa, wb = W3_A[ph][:, None], W3_B[ph][:, None]
    out_a = np.zeros_like(va)
    out_b = np.zeros_like(vb)
    out_a[dst] = wa * va - wb * vb
    out_b[dst] = wa * vb + wb * va - wb * vb
    return out_a, out_b


def eigenphases_on_rows(r: tuple[int, int, int, int, int, int],
                        SA: np.ndarray, SB: np.ndarray) -> np.ndarray:
    """For each row s of (SA, SB), return c in {0, 1, 2} if D_r |s> = w^c |s>, else -1."""
    dst, ph = build_weyl3_action(r)
    wa, wb = W3_A[ph][None, :], W3_B[ph][None, :]
    # D_r |s> has entry at dst[x] equal to w^{ph[x]} s[x].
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


def symp6(x: tuple[int, ...], y: tuple[int, ...]) -> int:
    return (x[0] * y[1] - x[1] * y[0]
            + x[2] * y[3] - x[3] * y[2]
            + x[4] * y[5] - x[5] * y[4]) % 3


def canon6(v: tuple[int, ...]) -> tuple[int, ...]:
    for c in v:
        if c != 0:
            return v if c == 1 else tuple((2 * x) % 3 for x in v)
    return v


# --------------------------------------------- Symbolic geometry checks -----


def check_target_and_clifford_geometry() -> tuple[np.ndarray, np.ndarray]:
    """Symbolically verify |T3>, its 3 Galois endpoints, C = diag(w3^-1, 1, 1) X, and Pauli support of C^dag x C.

    All cyclotomic identities are checked exactly in Q[z]/(z^6 + z^3 + 1) where z = omega_9 and w3 = z^3.
    """
    w9_exp = sp.exp(2 * sp.pi * sp.I / 9)
    t3 = orbit_state("T3")
    want_exp = sp.Matrix([1, w9_exp, w9_exp**2]) / sp.sqrt(3)
    require(sp.simplify(t3 - want_exp) == sp.zeros(3, 1), "orbit_state('T3') mismatch")
    require(sp.simplify(t3[0]) != 0, "projection amplitude <0|T3> vanishes")

    # Exact cyclotomic field Q(omega_9) = Q[z]/(z^6 + z^3 + 1), with conj(z) = z^8 = -z^2 - z^5 and w3 = z^3.
    z = sp.Symbol("z")
    phi9 = z**6 + z**3 + 1
    require(sp.Poly(phi9, z, domain=sp.QQ).is_irreducible, "Phi_9 not irreducible")

    def red(expr):
        return sp.rem(sp.expand(expr), phi9, z)

    def conj_z(expr):
        return red(sp.expand(expr).subs(z, z**8))

    w3 = z**3
    require(red(w3**2 + w3 + 1) == 0 and red(w3**3 - 1) == 0, "w3 = z^3 relation failed")

    # Unnormalized endpoints (scaled by sqrt(3)) in Q[z]/(phi9):
    v0 = [sp.S.One, z, z**2]
    # Galois conjugates under Gal(Q(w9)/Q(w3)): z -> z, z^4 = w3*z, z^7 = w3^2*z.
    Z_diag = [sp.S.One, w3, w3**2]
    v1 = [red(Z_diag[i] * v0[i]) for i in range(3)]
    v2 = [red(Z_diag[i]**2 * v0[i]) for i in range(3)]
    endpoints = (v0, v1, v2)
    for j, vj in enumerate(endpoints):
        zj = red(z ** (1 + 3 * j))
        want_j = [sp.S.One, zj, red(zj**2)]
        require(all(red(a - b) == 0 for a, b in zip(vj, want_j)), f"Galois conjugate {j} mismatch")
    # Orthogonality & norm 3 (so normalized vectors are orthonormal):
    for i, vi in enumerate(endpoints):
        for j, vj in enumerate(endpoints):
            ip = red(sum(conj_z(a) * b for a, b in zip(vi, vj)))
            require(ip == (3 if i == j else 0), f"endpoints ({i},{j}) inner product mismatch: {ip}")

    # Single-qutrit Clifford C = diag(w3^2, 1, 1) * X:
    # C[i, j] = w3^2 if (i,j)=(0,2), 1 if (1,0) or (2,1), else 0.
    C = [
        [sp.S.Zero, sp.S.Zero, red(w3**2)],
        [sp.S.One, sp.S.Zero, sp.S.Zero],
        [sp.S.Zero, sp.S.One, sp.S.Zero],
    ]
    # Unitarity C^dag C = I:
    for i in range(3):
        for j in range(3):
            entry = red(sum(conj_z(C[k][i]) * C[k][j] for k in range(3)))
            require(entry == (1 if i == j else 0), "C not unitary")
    # Eigenvalues C |v_k> = z^8 * w3^{-k} |v_k> (so C_j^dag C_k |v_k, v_k> = +|v_k, v_k>):
    for k, vk in enumerate(endpoints):
        lam = red((z**8) * (w3 ** ((3 - k) % 3)))
        cvk = [red(sum(C[i][j] * vk[j] for j in range(3))) for i in range(3)]
        require(all(red(cvk[i] - lam * vk[i]) == 0 for i in range(3)), f"C eigenstate {k} mismatch")

    # Verify Weyl expansion of C uses ONLY D_{1, b} (a = 1), so C^dag x C + C x C^dag uses ONLY
    # the 9 projective weight-2 Pauli lines ((1, a), (2, b)) and their adjoints!
    for a in range(3):
        for b in range(3):
            # D_{a,b} |x> = w3^{2ab + bx} |x + a mod 3>, so (D_{a,b})_{(x+a)%3, x} = w3^{2ab + bx}.
            # Tr(D_{a,b}^dag C) = sum_x conj((D_{a,b})_{(x+a)%3, x}) * C[(x+a)%3][x].
            tr_val = red(sum(
                conj_z(w3 ** ((2 * a * b + b * x) % 3)) * C[(x + a) % 3][x]
                for x in range(3)
            ))
            if a != 1:
                require(tr_val == 0, f"unexpected nonzero D_{a,b} in C: {tr_val}")
            else:
                require(tr_val != 0, f"expected nonzero D_{a,b} in C")

    # Build exact Z[w3] Galois decomposition of unnormalized |T3>^{ot 3} = psi_0 + w9 psi_1 + w9^2 psi_2.
    psi_a = np.zeros((27, 3), dtype=np.int64)
    psi_b = np.zeros((27, 3), dtype=np.int64)
    for x0 in range(3):
        for x1 in range(3):
            for x2 in range(3):
                idx = x0 * 9 + x1 * 3 + x2
                f = x0 + x1 + x2
                r, q = f % 3, (f // 3) % 3
                psi_a[idx, r] = W3_A[q]
                psi_b[idx, r] = W3_B[q]
                val = red(sum((int(psi_a[idx, rr]) + int(psi_b[idx, rr]) * w3) * (z**rr) for rr in range(3)))
                want = red(v0[x0] * v0[x1] * v0[x2])
                require(red(val - want) == 0, f"psi Galois decomposition mismatch at {idx}")

    say("Symbolic |T3> geometry, 3 orthonormal Galois endpoints, C Pauli support, and psi_0,1,2 verified in Q(w9).")
    return psi_a, psi_b


# ----------------------------------------- 3-copy obstructions (exact) ------


def verify_algebra_and_obstructions() -> None:
    psi_a, psi_b = check_target_and_clifford_geometry()
    SA, SB = enumerate_3qutrit_stabilizers()
    say("Enumerated and verified distinctness of all 30,240 three-qutrit stabilizer rays over Z[w3].")

    # Bright 3-qutrit stabilizer bras: <b | T3^3> != 0 iff at least one of <b | psi_r> != 0.
    oa, ob = zdot_mat(SA, SB, psi_a, psi_b)
    bright_mask = ((oa != 0) | (ob != 0)).any(axis=1)
    SAb, SBb = SA[bright_mask], SB[bright_mask]
    require(len(SAb) == 29817, f"unexpected bright 3-qutrit stabilizer count: {len(SAb)}")

    # 0. Verify 3-qutrit Weyl algebra on basis generators and sample triples:
    #    D_r^3 = I, D_r^2 = D_{2r}, and D_q D_r = D_r D_q iff symp6(q, r) == 0.
    eye_a = np.eye(27, dtype=np.int64)
    eye_b = np.zeros((27, 27), dtype=np.int64)
    gens = [(1,0,0,0,0,0), (0,1,0,0,0,0), (0,0,1,0,0,0), (0,0,0,1,0,0), (0,0,0,0,1,0), (0,0,0,0,0,1),
            (0,1,0,1,0,1), (1,0,2,0,0,0), (1,2,2,1,0,0)]
    for g in gens:
        g2 = tuple((2 * x) % 3 for x in g)
        a1, b1 = apply_weyl3_cols(g, eye_a, eye_b)
        a2, b2 = apply_weyl3_cols(g, a1, b1)
        a3, b3 = apply_weyl3_cols(g, a2, b2)
        g2a, g2b = apply_weyl3_cols(g2, eye_a, eye_b)
        require((a2 == g2a).all() and (b2 == g2b).all(), f"D_{g}^2 != D_{g2}")
        require((a3 == eye_a).all() and (b3 == eye_b).all(), f"D_{g}^3 != I")
    for i, g in enumerate(gens):
        for h in gens[i:]:
            ga, gb = apply_weyl3_cols(g, eye_a, eye_b)
            hga, hgb = apply_weyl3_cols(h, ga, gb)
            ha, hb = apply_weyl3_cols(h, eye_a, eye_b)
            gha, ghb = apply_weyl3_cols(g, ha, hb)
            commutes = bool((hga == gha).all() and (hgb == ghb).all())
            require(commutes == (symp6(g, h) == 0), f"symp6 commutation mismatch for {g}, {h}")

    # 1. Verify shared-check elimination on ALL 728 non-identity 3-site Weyl operators:
    #    726/728 are eliminable; ONLY ZZZ = (0,1,0,1,0,1) and Z^2 Z^2 Z^2 = (0,2,0,2,0,2) survive!
    all_r = [r for r in itertools.product(range(3), repeat=6) if r != (0, 0, 0, 0, 0, 0)]
    # Check projective representatives (364 lines): r and 2r have the same {r, 2r} set!
    proj_lines = sorted({canon6(r) for r in all_r})
    require(len(proj_lines) == 364, "wrong projective line count in F_3^6")
    zzz = (0, 1, 0, 1, 0, 1)

    # Cache exact zero-overlap mask on bright states for every projective line (both t=1 and t=2 vanish).
    both_zero_mask: dict[tuple[int, ...], np.ndarray] = {}
    elim_lines = 0
    non_elim_lines = []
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
        both_zero_mask[r] = mask
        if mask.any():
            elim_lines += 1
        else:
            non_elim_lines.append(r)

    require(elim_lines == 363 and non_elim_lines == [zzz],
            f"expected only ZZZ non-eliminable, got {non_elim_lines}")
    say("Exact 3-copy shared-check census: 363/364 projective lines (726/728 Paulis) eliminable; "
        "only Z^n, (Z^2)^n survive -> mu^2 <= 3^{1-n}.")

    # 2. Verify local 3-copy weight-2 obstruction for ALL 9 projective weight-2 Paulis in C^dag x C:
    #    Q = (1, a, 2, b, 0, 0) for a, b in {0, 1, 2} and ALL 3 phases a1 in {0, 1, 2}!
    #    For each (Q, a1), we prove:
    #      (a) bad_lines = {r in Q^perp : no bright bra in Q!=a1 kills r and 2r}
    #          equals EXACTLY {r in F_3^6 : [r, Q] = 0 and [r, ZZZ] = 0} (the 40 lines of {Q, ZZZ}^perp)!
    #      (b) By symplectic duality, any coisotropic V <= F_3^6 avoiding good_lines satisfies
    #          V cap Q^perp <= {Q, ZZZ}^perp  ==>  span{Q, ZZZ} <= V^perp + <Q>
    #          ==>  at least one of {ZZZ, Q*ZZZ, Q^2*ZZZ} lies in V^perp!
    #      (c) For each L in {ZZZ, Q*ZZZ, Q^2*ZZZ} and each phase c in {0, 1, 2}, there exists
    #          a bright 3-qutrit stabilizer bra <b| with Q-eig != a1 AND L-eig != c, killing both
    #          columns directly! Thus ZERO slots survive for ALL K >= 2.
    ph_zzz = eigenphases_on_rows(zzz, SAb, SBb)
    for a in range(3):
        for b in range(3):
            Q = (1, a, 2, b, 0, 0)
            require(symp6(Q, zzz) == 0, f"Q={Q} does not commute with ZZZ")
            ph_q = eigenphases_on_rows(Q, SAb, SBb)
            q_perp_lines = [r for r in proj_lines if symp6(r, Q) == 0]
            require(len(q_perp_lines) == 121, "wrong |P(Q^perp)|")
            expected_bad = sorted(r for r in q_perp_lines if symp6(r, zzz) == 0)
            require(len(expected_bad) == 40, "wrong |P({Q, ZZZ}^perp)|")

            # Companion lines {ZZZ, Q*ZZZ, Q^2*ZZZ} and their eigenphases on SAb.
            # Since [Q, ZZZ] = 0 and D_{Q^t ZZZ} = D_Q^t D_{ZZZ} (up to power of w3? Check exact!).
            # Compute exact eigenphases directly via eigenphases_on_rows to avoid any phase-convention slip!
            comp_lines = [
                zzz,
                canon6(tuple((Q[i] + zzz[i]) % 3 for i in range(6))),
                canon6(tuple((2 * Q[i] + zzz[i]) % 3 for i in range(6))),
            ]
            ph_comp = [eigenphases_on_rows(L, SAb, SBb) for L in comp_lines]

            for a1 in range(3):
                other_q = (ph_q >= 0) & (ph_q != a1)
                bad = [r for r in q_perp_lines if not (other_q & both_zero_mask[r]).any()]
                require(bad == expected_bad, f"bad lines mismatch for Q={Q}, a1={a1}: len={len(bad)}")
                # Check direct killing for all 3 companion lines x all 3 phases c in {0, 1, 2}:
                for L, ph_l in zip(comp_lines, ph_comp):
                    for c in range(3):
                        killed = (other_q & (ph_l >= 0) & (ph_l != c)).any()
                        require(killed, f"un-killed direct slot for Q={Q} a1={a1}, L={L} c={c}")

    say("All 9 projective weight-2 Paulis in C^dag x C x 3 phases verified: "
        "bad set = {Q, ZZZ}^perp exactly and all 9 companion direct slots are killed -> 0 slots (K >= 2).")


def certify_ladder(base_m3_lower: int = 7) -> None:
    """Certify exact T3 lower bounds from chi(T3^3) >= 7 using 3-copy contraction + Galois moments."""
    floors: dict[int, int] = {1: 3, 2: 3, 3: base_m3_lower, 4: base_m3_lower, 5: base_m3_lower}
    for n in range(6, 11):
        # Projection monotonicity from n-1
        floors[n] = floors[n - 1]
        r = floors[n - 3]
        k = r + 1
        require(k >= 2 and k < 3 ** n, "invalid K")
        # M = |sum_j C_j|^2 = n I + sum_{j < k} (C_j^dag C_k + C_j C_k^dag).
        # Every weight-2 Pauli in C_j^dag C_k is excluded on every column -> <v_i | M | v_i> = n.
        # On the 3 orthonormal Galois endpoints (A = P_0 + P_1 + P_2, d = Tr(A) = Tr(A^2) = 3), M = n^2.
        # On A^perp, M >= e where e = 0 if 3 | n else 1.
        e = 0 if n % 3 == 0 else 1
        col_ub = Fraction(n - e, n * n - e)
        U = k * col_ub
        mu2 = Fraction(3, 3 ** n)
        gap2 = (3 - U) ** 2 - (3 - Fraction(9, k)) * k * (k - 1) * mu2
        if U < 3 and gap2 > 0:
            floors[n] = max(floors[n], k + 1)
            say(f"n={n:2d}, r(n-3)={r}, K={k:2d}: e={e}, col<={col_ub}, Tr(AB)<={U}, "
                f"mu^2=3/{3**n}, squared gap={gap2} -> chi(T3^{n}) >= {k + 1}")
        else:
            say(f"n={n:2d}: projection from n={n-1} gives chi(T3^{n}) >= {floors[n]}")
        print(f"CERTIFIED chi(T3^{n}) >= {floors[n]}", flush=True)


def replay_base() -> None:
    script = Path(__file__).with_name("cert_t3m3_rank7.py")
    say(f"Replaying exact base {script.name} (chi(T3^3) >= 7)...")
    proc = subprocess.run([sys.executable, str(script)], stdout=subprocess.PIPE, text=True, check=True)
    print(proc.stdout, end="", flush=True)
    require("CERTIFIED chi(T3^3) >= 7" in proc.stdout.splitlines(),
            "base replay did not print CERTIFIED chi(T3^3) >= 7")
    say("Base chi(T3^3) >= 7 replayed and confirmed.")


def main() -> int:
    verify_algebra_and_obstructions()
    replay_base()
    certify_ladder(base_m3_lower=7)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
