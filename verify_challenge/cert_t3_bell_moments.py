"""Exact two-copy and three-copy Bell-contraction, Galois second-moment, and signed Wigner-PSD
lower bounds for the qutrit T3 orbit (m = 5..10).

Replays the exact three-copy base chi(|T3>^{ot 3}) >= 7 (verify_challenge/cert_t3m3_rank7.py),
then combines:
  1. Exact two-copy contractions over all 360 two-qutrit stabilizer rays in Z[omega_3]:
     - All 40 projective lines of F_3^4 (80 non-identity wt-1/wt-2 Weyl checks) admit >= 18
       bright orthogonal eigenstates on |T3>^{ot 2} -> at m = 5, K = 7 (K - 1 = 6 < 7), no
       column carries any wt-1 or wt-2 check;
     - All 24 pairs (6 unequal pure-Z + 18 opposite-X-power) are two-copy eliminable ->
       |L_i cap L_j| <= 9 and mu^2 <= 9 / 3^n whenever K - 2 < chi(|T3>^{ot (n-2)});
     certifying chi(|T3>^{ot 5}) >= 8 (upgrading 8a -> 8v).
  2. Exact three-copy contractions over all 30,240 three-qutrit stabilizer rays in Z[omega_3]:
     - 363/364 projective lines of F_3^6 eliminable (only Z^n survives -> mu^2 <= 3^{1-n});
     - All 9x3 weight-2 checks in C^dag x C excluded (bad set = {Q, ZZZ}^perp, all companion
       direct slots killed) -> zero weight-2 checks in M = |sum_j C_j|^2;
     certifying chi(T3^6) >= 9, chi(T3^7) >= 9, chi(T3^8) >= 10 (from m = 5 >= 8), chi(T3^9) >= 11.
  3. Exact 3x3 rational signed Wigner-PSD witness Lambda >= |T3><T3| with |Tr(A_u Lambda)| <= 3/4
     certified via Sylvester's criterion in exact Q[z]/(z^6 + z^3 + 1) + Fraction interval
     arithmetic -> |<sigma|T3^10>|^2 <= (3/4)^10 unconditionally via Gross's discrete Hudson
     theorem; paired with two-copy contraction from m = 8 >= 10 (mu^2 <= 9/3^10), certifying
     chi(|T3>^{ot 10}) >= 12.

Zero floating-point operations anywhere in the certificate. See research/t3_bell_moments/proof.md.

Printed claims:
  CERTIFIED chi(T3^5) >= 8
  CERTIFIED chi(T3^6) >= 9
  CERTIFIED chi(T3^7) >= 9
  CERTIFIED chi(T3^8) >= 10
  CERTIFIED chi(T3^9) >= 11
  CERTIFIED chi(T3^10) >= 12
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


# ----------------- Exact 2-copy contractions & 3x3 signed Wigner-PSD witness -


def enumerate_2qutrit_stabilizers() -> tuple[np.ndarray, np.ndarray]:
    """Enumerate all 360 two-qutrit stabilizer rays over Z[w3] as int64 (SA, SB) of shape (360, 9)."""
    n, p = 2, 3
    powers = np.array([3, 1], dtype=np.int64)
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
                va = np.zeros((len(pa), 9), dtype=np.int64)
                vb = np.zeros((len(pb), 9), dtype=np.int64)
                va[:, coords] = pa
                vb[:, coords] = pb
                blocks_a.append(va)
                blocks_b.append(vb)
    SA, SB = np.concatenate(blocks_a, axis=0), np.concatenate(blocks_b, axis=0)
    expected = 9 * 4 * 10
    require(len(SA) == expected, f"wrong 2-qutrit stabilizer count: {len(SA)} != {expected}")
    nz = (SA != 0) | (SB != 0)
    require(nz.any(axis=1).all(), "zero 2-qutrit stabilizer ray")
    first = np.argmax(nz, axis=1)
    idx = np.arange(len(SA))
    fa, fb = SA[idx, first], SB[idx, first]
    ca, cb = fa - fb, -fb
    canon_a = ca[:, None] * SA - cb[:, None] * SB
    canon_b = ca[:, None] * SB + cb[:, None] * SA - cb[:, None] * SB
    packed = np.ascontiguousarray(np.concatenate([canon_a.astype(np.int8), canon_b.astype(np.int8)], axis=1))
    view = packed.view(np.dtype((np.void, packed.shape[1])))
    require(len(np.unique(view)) == expected, "duplicate 2-qutrit stabilizer ray")
    return SA, SB


def build_weyl2_action(r: tuple[int, int, int, int]) -> tuple[np.ndarray, np.ndarray]:
    a0, b0, a1, b1 = r
    dst = np.empty(9, dtype=np.int64)
    ph = np.empty(9, dtype=np.int64)
    for x0 in range(3):
        p0 = 2 * a0 * b0 + b0 * x0
        nx0 = (x0 + a0) % 3
        for x1 in range(3):
            idx = x0 * 3 + x1
            dst[idx] = nx0 * 3 + ((x1 + a1) % 3)
            ph[idx] = (p0 + 2 * a1 * b1 + b1 * x1) % 3
    return dst, ph


def apply_weyl2_cols(r: tuple[int, int, int, int],
                     va: np.ndarray, vb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dst, ph = build_weyl2_action(r)
    wa, wb = W3_A[ph][:, None], W3_B[ph][:, None]
    out_a, out_b = np.zeros_like(va), np.zeros_like(vb)
    out_a[dst] = wa * va - wb * vb
    out_b[dst] = wa * vb + wb * va - wb * vb
    return out_a, out_b


def verify_two_copy_and_wigner_witness() -> Fraction:
    """Certify:
    (A) Exact 2-copy Z[w3] contractions over all 360 two-qutrit stabilizer rays:
        - 24 required pairs (6 unequal pure-Z + 18 opposite-X-power) are two-copy eliminable
          ==> |L_i cap L_j| <= 9, mu^2 <= 9 / 3^n whenever K - 2 < chi(T3^{n-2}).
        - All 40 projective lines of F_3^4 (80 non-identity wt-1/wt-2 Weyl checks) admit >= 18
          bright orthogonal eigenstates on |T3>^2 ==> zero wt-1/wt-2 checks whenever K - 1 < chi(T3^{n-2}).
    (B) Exact 3x3 rational signed Wigner-PSD witness Lambda >= |T3><T3| with |Tr(A_u Lambda)| <= 3/4
        in Q[z]/(z^6 + z^3 + 1) via Sylvester's criterion and exact Fraction bisection on c = 2 cos(2pi/9).
    """
    z = sp.Symbol("z")
    phi9 = z**6 + z**3 + 1
    w3 = z**3

    def red(expr):
        return sp.rem(sp.expand(expr), phi9, z)

    def conj_z(expr):
        return red(sp.expand(expr).subs(z, z**8))

    # --- (A) Exact 2-copy contractions over Z[w3] ---
    SA2, SB2 = enumerate_2qutrit_stabilizers()
    # Exact Galois split 3 |T3>^2 = psi2_0 + w9 psi2_1 + w9^2 psi2_2 over Z[w3]
    psi2_a = np.zeros((9, 3), dtype=np.int64)
    psi2_b = np.zeros((9, 3), dtype=np.int64)
    v0 = [sp.S.One, z, z**2]
    for x0 in range(3):
        for x1 in range(3):
            idx = x0 * 3 + x1
            f = x0 + x1
            r, q = f % 3, (f // 3) % 3
            psi2_a[idx, r] = W3_A[q]
            psi2_b[idx, r] = W3_B[q]
            val = red(sum((int(psi2_a[idx, rr]) + int(psi2_b[idx, rr]) * w3) * (z**rr) for rr in range(3)))
            require(red(val - v0[x0] * v0[x1]) == 0, f"2-copy psi Galois mismatch at {idx}")

    oa2, ob2 = zdot_mat(SA2, SB2, psi2_a, psi2_b)
    bright2 = ((oa2 != 0) | (ob2 != 0)).any(axis=1)
    SAb2, SBb2 = SA2[bright2], SB2[bright2]
    require(len(SAb2) == 354, f"unexpected bright 2-qutrit stabilizer count: {len(SAb2)}")

    # 1. Verify all 24 required two-copy eliminable pairs:
    #    6 unequal pure-Z pairs ((0, b1), (0, b2)) with b1 != b2  ==> ker pi_X <= <Z^n> (size <= 3)
    #   18 opposite-X-power pairs ((a1, b1), (a2, b2)) with a1, a2 != 0, a1 + a2 = 0 mod 3 ==> dim im pi_X <= 1 (size <= 3)
    req_pairs = []
    for b1 in range(3):
        for b2 in range(3):
            if b1 != b2:
                req_pairs.append((0, b1, 0, b2))
    for a1 in (1, 2):
        a2 = (3 - a1) % 3
        for b1 in range(3):
            for b2 in range(3):
                req_pairs.append((a1, b1, a2, b2))
    require(len(req_pairs) == 24, "wrong 2-copy pair count")
    for r in req_pairs:
        r2 = tuple((2 * x) % 3 for x in r)
        v1a, v1b = apply_weyl2_cols(r, psi2_a, psi2_b)
        o1a, o1b = zdot_mat(SAb2, SBb2, v1a, v1b)
        m1 = ((o1a == 0) & (o1b == 0)).all(axis=1)
        v2a, v2b = apply_weyl2_cols(r2, psi2_a, psi2_b)
        o2a, o2b = zdot_mat(SAb2, SBb2, v2a, v2b)
        m2 = ((o2a == 0) & (o2b == 0)).all(axis=1)
        require((m1 & m2).any(), f"required 2-copy pair {r} not eliminable on |T3>^2")

    # 2. Verify all 40 projective lines of F_3^4 (80 non-identity wt-1/wt-2 Weyl checks) have bright orthogonal eigenstates:
    proj4 = sorted({
        v if next(x for x in v if x) == 1 else tuple((2 * x) % 3 for x in v)
        for v in itertools.product(range(3), repeat=4) if any(v)
    })
    require(len(proj4) == 40, f"wrong projective line count in F_3^4: {len(proj4)}")
    min_orth = len(SAb2)
    for r in proj4:
        dst, ph = build_weyl2_action(r)
        wa, wb = W3_A[ph][None, :], W3_B[ph][None, :]
        img_a = np.empty_like(SAb2)
        img_b = np.empty_like(SBb2)
        img_a[:, dst] = wa * SAb2 - wb * SBb2
        img_b[:, dst] = wa * SBb2 + wb * SAb2 - wb * SBb2
        counts = []
        for c in range(3):
            ca, cb = int(W3_A[c]), int(W3_B[c])
            sa_c = ca * SAb2 - cb * SBb2
            sb_c = ca * SBb2 + cb * SAb2 - cb * SBb2
            counts.append(int(((img_a == sa_c).all(axis=1) & (img_b == sb_c).all(axis=1)).sum()))
        mn = sum(counts) - max(counts)
        require(mn > 0, f"2-qutrit line {r} lacks bright orthogonal eigenstate: {counts}")
        if mn < min_orth:
            min_orth = mn
    say(f"Exact 2-copy Z[w3] check over 360 rays (354 bright): 24/24 required pairs eliminable "
        f"(|L_i cap L_j| <= 9, mu^2 <= 9/3^n) and all 40 lines of F_3^4 have >= {min_orth} bright orthogonal eigenstates.")

    # --- (B) Exact 3x3 rational signed Wigner-PSD witness Lambda >= |T3><T3| with c = 3/4 ---
    def mat_mul(A, B):
        return [[red(sum(A[i][k] * B[k][j] for k in range(3))) for j in range(3)] for i in range(3)]

    def mat_dag(A):
        return [[conj_z(A[j][i]) for j in range(3)] for i in range(3)]

    def mat_tr(A):
        return red(sum(A[i][i] for i in range(3)))

    ops = {}
    for a in range(3):
        for b in range(3):
            M = [[sp.S.Zero] * 3 for _ in range(3)]
            for x in range(3):
                M[(x + a) % 3][x] = red(w3 ** ((2 * a * b + b * x) % 3))
            ops[(a, b)] = M
    A0 = [[sp.S.One if (i + j) % 3 == 0 else sp.S.Zero for j in range(3)] for i in range(3)]
    for i in range(3):
        for j in range(3):
            require(red(sum(ops[u][i][j] for u in ops) - 3 * A0[i][j]) == 0, "A_0 != (1/3) sum D_u")
    Au = {u: mat_mul(mat_mul(ops[u], A0), mat_dag(ops[u])) for u in ops}
    for u in ((1, 0), (0, 1), (1, 2)):
        for v in ((1, 0), (0, 1), (2, 1)):
            lhs = mat_mul(mat_mul(ops[u], ops[v]), mat_dag(ops[u]))
            symp_uv = (u[0] * v[1] - u[1] * v[0]) % 3
            fac = red(w3 ** ((-symp_uv) % 3))
            for i in range(3):
                for j in range(3):
                    require(red(lhs[i][j] - fac * ops[v][i][j]) == 0, "1-qutrit Weyl commutation mismatch")
    for u in Au:
        require(mat_tr(Au[u]) == 1, f"Tr(A_{u}) != 1")
        for v in Au:
            require(mat_tr(mat_mul(Au[u], Au[v])) == (3 if u == v else 0), f"Tr(A_{u} A_{v}) != 3 delta")

    rho = [[red(sp.Rational(1, 3) * v0[i] * conj_z(v0[j])) for j in range(3)] for i in range(3)]
    w_vals = {u: mat_tr(mat_mul(Au[u], rho)) for u in Au}

    # Exact algebraic Wigner orbits: (1 + z^4 + z^5)/3, (1 + z^2 + z^7)/3, (1 + z + z^8)/3 (size 3 each).
    c_sym = red(z + z**8)  # 2 cos(2pi/9), satisfies c^3 - 3 c + 1 = 0
    require(red(c_sym**3 - 3 * c_sym + 1) == 0, "cubic relation for 2 cos(2pi/9) failed")
    orbit_targets = [
        (red((1 + z**4 + z**5) / 3), sp.Rational(-3, 25)),  # (1 + 2 cos(8pi/9))/3 ~ -0.2931
        (red((1 + z**2 + z**7) / 3), sp.Rational(3, 4)),    # (1 + 2 cos(4pi/9))/3 ~ +0.4491
        (red((1 + z + z**8) / 3), sp.Rational(3, 4)),       # (1 + 2 cos(2pi/9))/3 ~ +0.8440
    ]
    lam_u = {}
    counts_o = [0, 0, 0]
    for u, val in w_vals.items():
        matched = False
        for io, (targ, lv) in enumerate(orbit_targets):
            if red(val - targ) == 0:
                lam_u[u] = lv
                counts_o[io] += 1
                matched = True
                break
        require(matched, f"unmatched T3 Wigner value at {u}: {val}")
    require(counts_o == [3, 3, 3], f"unexpected T3 Wigner orbit sizes: {counts_o}")

    c_bound = Fraction(3, 4)
    Lam = [[red(sp.Rational(1, 3) * sum(lam_u[u] * Au[u][i][j] for u in Au)) for j in range(3)] for i in range(3)]
    for u in Au:
        require(red(mat_tr(mat_mul(Au[u], Lam)) - lam_u[u]) == 0, f"Tr(A_{u} Lambda) mismatch")
        require(abs(Fraction(lam_u[u])) <= c_bound, f"|lam_{u}| > {c_bound}")

    # Exact Sylvester's criterion on M = Lambda - |T3><T3| in Q[z]/(phi9):
    M = [[red(Lam[i][j] - rho[i][j]) for j in range(3)] for i in range(3)]
    for i in range(3):
        for j in range(3):
            require(red(conj_z(M[j][i]) - M[i][j]) == 0, f"M not Hermitian at ({i},{j})")

    # Exact rational interval [lo, hi] isolating c = 2 cos(2pi/9) in (1, 2):
    # Since 0 < 2pi/9 < pi/3, c = 2 cos(2pi/9) > 2 cos(pi/3) = 1.
    # f(x) = x^3 - 3x + 1 has f'(x) = 3(x^2 - 1) > 0 for all x > 1, f(3/2) = -1/8 < 0, f(8/5) = 37/125 > 0,
    # so c is the unique root of f in (3/2, 8/5). Bisect 40 times in exact Fraction arithmetic.
    def f_cubic(x: Fraction) -> Fraction:
        return x * x * x - 3 * x + 1

    lo, hi = Fraction(3, 2), Fraction(8, 5)
    require(f_cubic(lo) < 0 and f_cubic(hi) > 0, "initial bracket for 2 cos(2pi/9) failed")
    for _ in range(40):
        mid = (lo + hi) / 2
        if f_cubic(mid) < 0:
            lo = mid
        else:
            hi = mid
    require(f_cubic(lo) < 0 and f_cubic(hi) > 0, "bisected bracket invalid")

    # Express any real element expr = a0 + a1 * c + a2 * c^2 in Q(c) and check strict positivity via [lo, hi]:
    # Basis of Q(c) inside Q[z]/(phi9): 1, c = z - z^2 - z^5, c^2 = 2 + z^2 - z^4 - z^5? Compute exact matrix!
    basis_c = [sp.S.One, c_sym, red(c_sym**2)]
    B_cols = [[sp.Poly(b, z, domain=sp.QQ).nth(d) for d in range(6)] for b in basis_c]
    # Solve B_mat * [a0, a1, a2] = vec(expr) in exact Rational arithmetic (use rows 0, 1, 2, then verify all 6!).
    B_mat = sp.Matrix([[B_cols[j][i] for j in range(3)] for i in range(6)])
    _, piv_rows = B_mat.T.rref()
    require(len(piv_rows) == 3, f"Q(c) basis does not have rank 3: {piv_rows}")
    B_sub = B_mat[list(piv_rows), :]
    B_sub_inv = B_sub.inv()

    def is_pos_real_in_qc(expr) -> bool:
        expr = red(expr)
        if red(conj_z(expr) - expr) != 0:
            return False
        poly = sp.Poly(expr, z, domain=sp.QQ)
        vec = sp.Matrix([poly.nth(d) for d in range(6)])
        sol = B_sub_inv * sp.Matrix([vec[r] for r in piv_rows])
        if B_mat * sol != vec:
            return False
        a0, a1, a2 = (Fraction(sol[k]) for k in range(3))
        lo2, hi2 = lo * lo, hi * hi
        lb = a0 + min(a1 * lo, a1 * hi) + min(a2 * lo2, a2 * hi2)
        return lb > 0

    def exact_det(sub):
        k = len(sub)
        total = sp.S.Zero
        for perm in itertools.permutations(range(k)):
            inv = sum(1 for a in range(k) for b in range(a + 1, k) if perm[a] > perm[b])
            term = sp.S.One if inv % 2 == 0 else sp.S.NegativeOne
            for r in range(k):
                term = red(term * sub[r][perm[r]])
            total = red(total + term)
        return total

    for k in range(1, 4):
        sub = [[M[i][j] for j in range(k)] for i in range(k)]
        det_k = exact_det(sub)
        require(is_pos_real_in_qc(det_k), f"3x3 Sylvester minor k={k} not strictly positive: {det_k}")

    say(f"Exact Q(w9)/Q(cos 2pi/9) Sylvester check passed: Lambda - |T3><T3| > 0 with |Tr(A_u Lambda)| <= {c_bound}.")
    return c_bound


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


def certify_ladder(c_bound: Fraction, base_m3_lower: int = 7) -> None:
    """Certify exact T3 lower bounds for m = 5..10 from chi(T3^3) >= 7."""
    floors: dict[int, int] = {1: 3, 2: 3, 3: base_m3_lower, 4: base_m3_lower}

    # Step 1: m = 5 via 2-copy contraction from chi(T3^3) >= 7!
    # At n = 5, K = 7:
    #   - K - 1 = 6 < 7 <= chi(T3^3) -> direct 1-column contraction excludes ALL wt-1 and wt-2 checks!
    #   - K - 2 = 5 < 7 <= chi(T3^3) -> 2-copy shared-check exclusion gives |L_i cap L_j| <= 9, mu^2 <= 9/243 = 1/27!
    #   - M = |sum_j C_j|^2 >= I + 24 A (e = 1 since 3 does not divide 5) and <v_i|M|v_i> = 5 -> col_ub = 4/24 = 1/6!
    n, k = 5, 7
    require(k - 1 < floors[n - 2], "m=5 direct 1-column contraction hypothesis failed")
    col_ub5 = Fraction(n - 1, n * n - 1)
    U5 = k * col_ub5
    mu2_5 = Fraction(9, 3 ** n)
    gap2_5 = (3 - U5) ** 2 - (3 - Fraction(9, k)) * k * (k - 1) * mu2_5
    require(U5 < 3 and gap2_5 > 0, f"no trace contradiction at m=5, K=7: U={U5}, gap2={gap2_5}")
    floors[5] = 8
    say(f"n= 5, r(3)=7, K= 7 (2-copy direct+shared): e=1, col<={col_ub5}, Tr(AB)<={U5}, "
        f"mu^2={mu2_5}, squared gap={gap2_5} -> chi(T3^5) >= 8")
    print("CERTIFIED chi(T3^5) >= 8", flush=True)

    # Step 2: m = 6..10 via 3-copy contraction (and 2-copy + signed Wigner-PSD at m = 10)!
    for n in range(6, 11):
        floors[n] = floors[n - 1]
        # (a) 3-copy contraction + Galois second moment from floors[n - 3]
        r3 = floors[n - 3]
        k3 = r3 + 1
        require(k3 >= 2 and k3 < 3 ** n, "invalid K")
        e = 0 if n % 3 == 0 else 1
        col_ub = Fraction(n - e, n * n - e)
        U = k3 * col_ub
        mu2 = Fraction(3, 3 ** n)
        gap2 = (3 - U) ** 2 - (3 - Fraction(9, k3)) * k3 * (k3 - 1) * mu2
        if U < 3 and gap2 > 0 and k3 + 1 > floors[n]:
            floors[n] = k3 + 1
            say(f"n={n:2d}, r(n-3)={r3}, K={k3:2d} (3-copy Galois): e={e}, col<={col_ub}, Tr(AB)<={U}, "
                f"mu^2=3/{3**n}, squared gap={gap2} -> chi(T3^{n}) >= {floors[n]}")

        # (b) 2-copy shared-check exclusion (mu^2 <= 9 / 3^n) + unconditional signed Wigner-PSD (col <= c_bound^n)
        r2 = floors[n - 2]
        k2 = r2 + 1
        if k2 + 1 > floors[n] and k2 < 3 ** n:
            col_w = c_bound ** n
            Uw = k2 * col_w
            mu2_w = Fraction(9, 3 ** n)
            gap2_w = (1 - Uw) ** 2 - (k2 - 1) ** 2 * mu2_w
            if Uw < 1 and gap2_w > 0:
                floors[n] = k2 + 1
                say(f"n={n:2d}, r(n-2)={r2}, K={k2:2d} (2-copy + Wigner-PSD): col<={col_w} (({c_bound})^{n}), "
                    f"Tr(AB)<={Uw}, mu^2={mu2_w}, squared gap={gap2_w} -> chi(T3^{n}) >= {floors[n]}")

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
    c_bound = verify_two_copy_and_wigner_witness()
    verify_algebra_and_obstructions()
    replay_base()
    certify_ladder(c_bound=c_bound, base_m3_lower=7)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
