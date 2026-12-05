"""Exact two-copy Bell-contraction and second-moment lower bounds for the Strange orbit.

Proves chi(|S>^{ot n}) >= 2 * floor((n + 1) / 2) for 3 <= n <= 10 (in particular
chi >= 6 at n = 5, 6; chi >= 8 at n = 7, 8; chi >= 10 at n = 9, 10) starting
solely from the single-qutrit base chi(|S>) >= 2, using exact Z[omega_3] and
rational arithmetic with zero floating-point operations anywhere.

See research/s_bell_moments/proof.md for the complete proof.

Printed claims:
  CERTIFIED chi(S^3) >= 4
  CERTIFIED chi(S^4) >= 4
  CERTIFIED chi(S^5) >= 6
  CERTIFIED chi(S^6) >= 6
  CERTIFIED chi(S^7) >= 8
  CERTIFIED chi(S^8) >= 8
  CERTIFIED chi(S^9) >= 10
  CERTIFIED chi(S^10) >= 10
"""

from __future__ import annotations

from fractions import Fraction
import itertools
import os
import sys
import time

import sympy as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stabrank_verify import orbit_state  # noqa: E402

T0 = time.time()


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def say(msg: str) -> None:
    print(f"[{time.time() - T0:5.2f}s] {msg}", flush=True)


# ------------------------------------------------------------------ Z[w3] ---
# Elements a + b * omega_3 represented as (a, b) with Python ints, w^2 = -1 - w.

ZERO = (0, 0)
W3 = ((1, 0), (0, 1), (-1, -1))


def zadd(x: tuple[int, int], y: tuple[int, int]) -> tuple[int, int]:
    return (x[0] + y[0], x[1] + y[1])


def zsub(x: tuple[int, int], y: tuple[int, int]) -> tuple[int, int]:
    return (x[0] - y[0], x[1] - y[1])


def zmul(x: tuple[int, int], y: tuple[int, int]) -> tuple[int, int]:
    a, b = x
    c, d = y
    bd = b * d
    return (a * c - bd, a * d + b * c - bd)


def zconj(x: tuple[int, int]) -> tuple[int, int]:
    a, b = x
    return (a - b, -b)


def znorm2(x: tuple[int, int]) -> int:
    a, b = x
    return a * a - a * b + b * b


def vdot(u: tuple[tuple[int, int], ...], v: tuple[tuple[int, int], ...]) -> tuple[int, int]:
    ra = rb = 0
    for (a, b), (c, d) in zip(u, v):
        # conj(a + b w) * (c + d w) = ((a - b) - b w)(c + d w)
        ca, cb = a - b, -b
        bd = cb * d
        ra += ca * c - bd
        rb += ca * d + cb * c - bd
    return (ra, rb)


def vscale(s: tuple[int, int], v: tuple[tuple[int, int], ...]) -> tuple[tuple[int, int], ...]:
    return tuple(zmul(s, x) for x in v)


def kron_vec(u: tuple[tuple[int, int], ...], v: tuple[tuple[int, int], ...]) -> tuple[tuple[int, int], ...]:
    return tuple(zmul(x, y) for x in u for y in v)


def ray_key(v: tuple[tuple[int, int], ...]) -> tuple[tuple[int, int], ...]:
    """Canonical projective key for a nonzero Z[w3] vector with entries in {0, 1, w, w^2}."""
    for x in v:
        if x != ZERO:
            inv = zconj(x)
            require(znorm2(x) == 1, "ray_key expects unit-modulus nonzero entries")
            return vscale(inv, v)
    raise RuntimeError("zero vector in ray_key")


# ---------------------------------------------- Weyl-Heisenberg operators ---
# D_{a, b} = omega_3^{2 a b} X^a Z^b on C^3, with X|x> = |x+1>, Z|x> = w^x |x>.
# Thus D_{a, b} |x> = w^{2 a b + b x} |x + a mod 3>.


def apply_d1(u: tuple[int, int], v: tuple[tuple[int, int], ...]) -> tuple[tuple[int, int], ...]:
    a, b = u
    out = [ZERO, ZERO, ZERO]
    for x in range(3):
        ph = (2 * a * b + b * x) % 3
        out[(x + a) % 3] = zmul(W3[ph], v[x])
    return tuple(out)


def apply_d2(q: tuple[tuple[int, int], tuple[int, int]],
             v: tuple[tuple[int, int], ...]) -> tuple[tuple[int, int], ...]:
    (a0, b0), (a1, b1) = q
    out = [ZERO] * 9
    for x0 in range(3):
        p0 = 2 * a0 * b0 + b0 * x0
        nx0 = (x0 + a0) % 3
        for x1 in range(3):
            ph = (p0 + 2 * a1 * b1 + b1 * x1) % 3
            nx1 = (x1 + a1) % 3
            out[nx0 * 3 + nx1] = zmul(W3[ph], v[x0 * 3 + x1])
    return tuple(out)


def symp2(u: tuple[tuple[int, int], tuple[int, int]],
          v: tuple[tuple[int, int], tuple[int, int]]) -> int:
    return (u[0][0] * v[0][1] - u[0][1] * v[0][0]
            + u[1][0] * v[1][1] - u[1][1] * v[1][0]) % 3


def scale_q2(q: tuple[tuple[int, int], tuple[int, int]], c: int) -> tuple[tuple[int, int], tuple[int, int]]:
    return (((q[0][0] * c) % 3, (q[0][1] * c) % 3),
            ((q[1][0] * c) % 3, (q[1][1] * c) % 3))


def add_q2(u: tuple[tuple[int, int], tuple[int, int]],
           v: tuple[tuple[int, int], tuple[int, int]]) -> tuple[tuple[int, int], tuple[int, int]]:
    return (((u[0][0] + v[0][0]) % 3, (u[0][1] + v[0][1]) % 3),
            ((u[1][0] + v[1][0]) % 3, (u[1][1] + v[1][1]) % 3))


def canon_q2(q: tuple[tuple[int, int], tuple[int, int]]) -> tuple[tuple[int, int], tuple[int, int]]:
    for x in (q[0][0], q[0][1], q[1][0], q[1][1]):
        if x != 0:
            return q if x == 1 else scale_q2(q, 2)
    return q


# ----------------------------------------- Exact stabilizer enumeration -----


def rref_matrices_f3(n: int, k: int):
    for pivots in itertools.combinations(range(n), k):
        non_pivots = [j for j in range(n) if j not in pivots]
        free = [(r, c) for r in range(k) for c in non_pivots if c > pivots[r]]
        for vals in itertools.product(range(3), repeat=len(free)):
            W = [[0] * n for _ in range(k)]
            for r in range(k):
                W[r][pivots[r]] = 1
            for (r, c), v in zip(free, vals):
                W[r][c] = v
            yield W, non_pivots


def enumerate_qutrit_stabilizers(n: int) -> list[tuple[tuple[int, int], ...]]:
    """Enumerate all n-qutrit stabilizer rays over Z[w3] with entries in {0, 1, w, w^2}."""
    dim = 3 ** n
    powers = [3 ** (n - 1 - j) for j in range(n)]
    states = []
    seen = set()
    for k in range(n + 1):
        Y = list(itertools.product(range(3), repeat=k))
        q_idx = [(i, j) for i in range(k) for j in range(i, k)]
        for W, non_pivots in rref_matrices_f3(n, k):
            for free in itertools.product(range(3), repeat=n - k):
                x0 = [0] * n
                for j, val in zip(non_pivots, free):
                    x0[j] = val
                coords = []
                for y in Y:
                    x = [(x0[c] + sum(y[r] * W[r][c] for r in range(k))) % 3 for c in range(n)]
                    coords.append(sum(x[c] * powers[c] for c in range(n)))
                for qvals in itertools.product(range(3), repeat=len(q_idx)):
                    for lvals in itertools.product(range(3), repeat=k):
                        vec = [ZERO] * dim
                        for idx_y, y in enumerate(Y):
                            ph = sum(lvals[i] * y[i] for i in range(k))
                            for (i, j), qv in zip(q_idx, qvals):
                                ph += qv * y[i] * y[j]
                            vec[coords[idx_y]] = W3[ph % 3]
                        vt = tuple(vec)
                        key = ray_key(vt)
                        require(key not in seen, f"duplicate stabilizer ray at n={n}")
                        seen.add(key)
                        states.append(vt)
    expected = (3 ** n)
    for j in range(1, n + 1):
        expected *= (3 ** j) + 1
    require(len(states) == expected, f"wrong stabilizer count at n={n}: {len(states)} != {expected}")
    return states


def eigen_phase_d1(u: tuple[int, int], st: tuple[tuple[int, int], ...]) -> int:
    """Return c in {0, 1, 2} if D_u |st> = w^c |st>, else -1."""
    img = apply_d1(u, st)
    for c in range(3):
        if img == vscale(W3[c], st):
            return c
    return -1


def eigen_phase_d2(q: tuple[tuple[int, int], tuple[int, int]],
                   st: tuple[tuple[int, int], ...]) -> int:
    """Return c in {0, 1, 2} if D_q |st> = w^c |st>, else -1."""
    img = apply_d2(q, st)
    for c in range(3):
        if img == vscale(W3[c], st):
            return c
    return -1


# ------------------------------------------------------------ Main checks ---


def check_target_and_base() -> tuple[tuple[tuple[int, int], ...], list[tuple[tuple[int, int], ...]]]:
    s_sym = orbit_state("S")
    s_unnorm = (ZERO, (1, 0), (-1, 0))
    # Symbolic check against stabrank_verify.orbit_state("S")
    want = sp.Matrix([0, 1, -1]) / sp.sqrt(2)
    require(sp.simplify(s_sym - want) == sp.zeros(3, 1), "orbit_state('S') mismatch")
    require(sp.simplify(s_sym[1]) != 0, "projection amplitude <1|S> vanishes")

    st1 = enumerate_qutrit_stabilizers(1)
    # Verify chi(|S>) >= 2: no single-qutrit stabilizer is proportional to (0, 1, -1).
    for st in st1:
        # Proportional iff all 2x2 minors vanish.
        minors = (
            zsub(zmul(st[0], s_unnorm[1]), zmul(st[1], s_unnorm[0])),
            zsub(zmul(st[0], s_unnorm[2]), zmul(st[2], s_unnorm[0])),
            zsub(zmul(st[1], s_unnorm[2]), zmul(st[2], s_unnorm[1])),
        )
        require(any(m != ZERO for m in minors), "single-qutrit stabilizer equals |S>")
    # Positive control: |1> and |2> span |S>, so chi(|S>) = 2.
    e1, e2 = (ZERO, (1, 0), ZERO), (ZERO, ZERO, (1, 0))
    require(ray_key(e1) in {ray_key(x) for x in st1} and ray_key(e2) in {ray_key(x) for x in st1},
            "computational basis missing from 1-qutrit dictionary")
    require(tuple(zsub(a, b) for a, b in zip(e1, e2)) == s_unnorm, "rank-2 positive control failed")

    # Verify Weyl algebra identities, P_S = (1/3) I - (1/6) sum_{u != 0} D_u,
    # and single-site Pauli expectations & bright eigenstates.
    basis1 = [tuple((1, 0) if i == j else ZERO for i in range(3)) for j in range(3)]
    ps_sum = [[ZERO for _ in range(3)] for _ in range(3)]
    for u in itertools.product(range(3), repeat=2):
        # Verify D_u^3 = I and D_u^2 = D_{2u} on computational basis.
        u2 = ((2 * u[0]) % 3, (2 * u[1]) % 3)
        for j, ej in enumerate(basis1):
            d1_ej = apply_d1(u, ej)
            d2_ej = apply_d1(u, d1_ej)
            d3_ej = apply_d1(u, d2_ej)
            require(d3_ej == ej, f"D_{u}^3 != I")
            require(d2_ej == apply_d1(u2, ej), f"D_{u}^2 != D_{u2}")
            coeff = (2, 0) if u == (0, 0) else (-1, 0)  # 6 * P_S = 2 I - sum_{u != 0} D_u
            for i in range(3):
                ps_sum[i][j] = zadd(ps_sum[i][j], zmul(coeff, d1_ej[i]))
        if u == (0, 0):
            continue
        # Verify Tr(D_u) = 0 for all u != 0 (trace orthogonality of Weyl basis).
        tr_u = ZERO
        for j, ej in enumerate(basis1):
            tr_u = zadd(tr_u, apply_d1(u, ej)[j])
        require(tr_u == ZERO, f"D_{u} is not traceless: {tr_u}")
        # <S_unnorm | D_u | S_unnorm> = -1 (since ||S_unnorm||^2 = 2, normalized expectation is -1/2).
        ex = vdot(s_unnorm, apply_d1(u, s_unnorm))
        require(ex == (-1, 0), f"wrong <S|D_{u}|S>: {ex}")
        # Check the 3 eigenstates of D_u: c=0 dark, c=1,2 bright with |<e|S>|^2 = 1/2.
        by_phase: dict[int, list[tuple[tuple[int, int], ...]]] = {0: [], 1: [], 2: []}
        for st in st1:
            c = eigen_phase_d1(u, st)
            if c >= 0:
                by_phase[c].append(st)
        for c in range(3):
            require(len(by_phase[c]) == 1, f"wrong eigenstate count for D_{u}, c={c}")
            st = by_phase[c][0]
            ov = vdot(st, s_unnorm)
            norm_st = vdot(st, st)
            require(norm_st[1] == 0 and norm_st[0] > 0, "bad stabilizer norm")
            prob = Fraction(znorm2(ov), 2 * norm_st[0])
            if c == 0:
                require(prob == 0, f"expected dark +1 eigenstate for D_{u}")
            else:
                require(prob == Fraction(1, 2), f"expected prob 1/2 for D_{u} eig w^{c}")

    # Verify 6 * P_S = 2 I - sum_{u != 0} D_u = 3 * |S_unnorm><S_unnorm|.
    for i in range(3):
        for j in range(3):
            want_ij = zmul((3, 0), zmul(s_unnorm[i], zconj(s_unnorm[j])))
            require(ps_sum[i][j] == want_ij, f"P_S Pauli expansion mismatch at ({i},{j})")

    say("Target |S>, base chi(S^1)=2, P_S Pauli expansion, and weight-1 spectrum verified exactly.")
    return s_unnorm, st1


def check_two_copy_obstructions(s_unnorm: tuple[tuple[int, int], ...]) -> None:
    st2 = enumerate_qutrit_stabilizers(2)
    ss = kron_vec(s_unnorm, s_unnorm)
    bright_idx = [i for i, b in enumerate(st2) if vdot(b, ss) != ZERO]
    require(len(bright_idx) == 280, f"unexpected bright 2-qutrit stabilizer count: {len(bright_idx)}")

    # Precompute D_q |S, S> and overlaps with bright states for all 81 two-qutrit Paulis.
    paulis1 = list(itertools.product(range(3), repeat=2))
    paulis2 = [(u1, u2) for u1 in paulis1 for u2 in paulis1]
    paulis2_nz = [q for q in paulis2 if q != ((0, 0), (0, 0))]

    zero_on_bright: dict[tuple[tuple[int, int], tuple[int, int]], set[int]] = {}
    for q in paulis2_nz:
        vec = apply_d2(q, ss)
        zero_on_bright[q] = {i for i in bright_idx if vdot(st2[i], vec) == ZERO}

    # 1. Verify 2-qutrit Weyl algebra: D_q^3 = I, D_q^2 = D_{2q}, and commutation iff symp2 == 0.
    basis2 = [tuple((1, 0) if i == j else ZERO for i in range(9)) for j in range(9)]
    for q in paulis2_nz:
        q2 = scale_q2(q, 2)
        for ej in basis2:
            d1_ej = apply_d2(q, ej)
            d2_ej = apply_d2(q, d1_ej)
            require(d2_ej == apply_d2(q2, ej) and apply_d2(q, d2_ej) == ej, f"D_{q} order/square check failed")
    # Check commutation relation on canonical projective lines.
    proj_lines = sorted({canon_q2(q) for q in paulis2_nz})
    require(len(proj_lines) == 40, f"wrong projective line count in F_3^4: {len(proj_lines)}")
    for i, q in enumerate(proj_lines):
        for r in proj_lines[i:]:
            commutes = all(apply_d2(q, apply_d2(r, ej)) == apply_d2(r, apply_d2(q, ej)) for ej in basis2)
            require(commutes == (symp2(q, r) == 0), f"symp2 commutation mismatch for {q}, {r}")

    # 2. Shared-check elimination: every weight-2 pair (u1, u2) (both != 0) has a bright bra
    # orthogonal to both D_q |SS> and D_q^2 |SS>.
    wt2_pairs = [(u1, u2) for u1 in paulis1 if u1 != (0, 0) for u2 in paulis1 if u2 != (0, 0)]
    require(len(wt2_pairs) == 64, "wrong weight-2 pair count")
    for q in wt2_pairs:
        q2 = scale_q2(q, 2)
        witnesses = zero_on_bright[q] & zero_on_bright[q2]
        require(bool(witnesses), f"weight-2 shared check {q} lacks eliminator bra")
    say("2-qutrit Weyl algebra and all 64 weight-2 shared Pauli pairs verified exactly.")

    # 3. Precompute exact eigenphases of every canonical projective 2-qutrit Pauli on bright bras.
    eig_bright: dict[tuple[tuple[int, int], tuple[int, int]], dict[int, set[int]]] = {}
    for q in proj_lines:
        by_c: dict[int, set[int]] = {0: set(), 1: set(), 2: set()}
        for i in bright_idx:
            c = eigen_phase_d2(q, st2[i])
            if c >= 0:
                by_c[c].add(i)
        eig_bright[q] = by_c

    # 3. Enumerate all 81 coisotropic subspaces V of F_3^4 (dim 4, 3, 2) with their V^perp.
    def span_f3(vecs):
        sp_set = {((0, 0), (0, 0))}
        for vec in vecs:
            new = set()
            for x in sp_set:
                for c in range(3):
                    new.add(add_q2(x, scale_q2(vec, c)))
            sp_set = new
        return frozenset(sp_set)

    coiso: list[tuple[int, frozenset, tuple[tuple[tuple[int, int], tuple[int, int]], ...]]] = [
        (4, frozenset(paulis2), ()),
    ]
    for q in proj_lines:
        perp = frozenset(r for r in paulis2 if symp2(r, q) == 0)
        coiso.append((3, perp, (q,)))
    seen_lag = set()
    for i, q in enumerate(proj_lines):
        for r in proj_lines[i + 1:]:
            if symp2(q, r) != 0:
                continue
            V = span_f3([q, r])
            if len(V) == 9 and V not in seen_lag:
                seen_lag.add(V)
                lines_v = tuple(sorted({canon_q2(x) for x in V if x != ((0, 0), (0, 0))}))
                require(len(lines_v) == 4, "wrong line count in Lagrangian")
                coiso.append((2, V, lines_v))
    require(len(coiso) == 81, f"expected 81 coisotropic subspaces, got {len(coiso)}")

    # 4. Local weight-2 obstruction for EVERY projective weight-2 Q (32 lines) and EVERY eig a1 in {0, 1, 2}.
    wt2_proj = [q for q in proj_lines if q[0] != (0, 0) and q[1] != (0, 0)]
    require(len(wt2_proj) == 32, f"expected 32 projective weight-2 lines, got {len(wt2_proj)}")

    for q in wt2_proj:
        q_perp = [r for r in paulis2_nz if symp2(r, q) == 0]
        # Companion line L*(q) = (u1, -u2) canonized
        partner = canon_q2((q[0], ((2 * q[1][0]) % 3, (2 * q[1][1]) % 3)))
        for a1 in range(3):
            other_q = set().union(*(eig_bright[q][a] for a in range(3) if a != a1))
            good_r = {r for r in q_perp if other_q & zero_on_bright[r] & zero_on_bright[scale_q2(r, 2)]}
            surv_spaces = [(dim, V, vperp_lines) for (dim, V, vperp_lines) in coiso if not (V & good_r)]
            require(all(dim <= 3 for dim, _, _ in surv_spaces), f"dim-4 survived for {q} a1={a1}")

            # Check every surviving space and every linear character c: V^perp -> F_3!
            # Wait: a character on V^perp is determined by values on a basis of V^perp.
            # If ANY line L in V^perp has a direct-killing bra in other_q (with L-eig != c(L)),
            # or if (L, c(L)) == (q, a1) (shared weight-2 check with sigma_1), that (V, c) is eliminated.
            surviving_chars = []
            for dim, V, vperp_lines in surv_spaces:
                if dim == 3:
                    (L,) = vperp_lines
                    chars = [{L: c} for c in range(3)]
                else:
                    # dim 2: V^perp has 4 projective lines; pick first two as basis and derive all 4.
                    b0, b1 = vperp_lines[0], vperp_lines[1]
                    chars = []
                    for c0 in range(3):
                        for c1 in range(3):
                            mp = {}
                            for k0 in range(3):
                                for k1 in range(3):
                                    if k0 == 0 and k1 == 0:
                                        continue
                                    vec = add_q2(scale_q2(b0, k0), scale_q2(b1, k1))
                                    val = (k0 * c0 + k1 * c1) % 3
                                    cv = canon_q2(vec)
                                    # If vec == 2 * cv, then c(cv) = 2 * val mod 3.
                                    mp[cv] = val if vec == cv else (2 * val) % 3
                            chars.append(mp)
                for ch in chars:
                    if q in ch and ch[q] == a1:
                        continue  # forbidden shared weight-2 check with sigma_1
                    killed_direct = False
                    for L, c_val in ch.items():
                        # Check if a bright bra in other_q is an eigenstate of L with eig != c_val.
                        if any(other_q & eig_bright[L][cp] for cp in range(3) if cp != c_val):
                            killed_direct = True
                            break
                    if not killed_direct:
                        surviving_chars.append((dim, vperp_lines, ch))

            if a1 in (1, 2):
                require(len(surviving_chars) == 0,
                        f"unexpected surviving local slot for {q} a1={a1}: {surviving_chars}")
            else:
                # For a1 == 0: every surviving character must force the SAME single signed weight-2 slot (partner, 0)!
                require(len(surviving_chars) > 0, f"expected unique slot for {q} a1=0")
                for _, _, ch in surviving_chars:
                    require(partner in ch and ch[partner] == 0,
                            f"surviving char for {q} a1=0 lacks forced slot ({partner}, 0): {ch}")

    say("All 32 projective weight-2 Paulis x 3 phases x 81 coisotropic subspaces verified: "
        "0 slots for w, w^2; 1 forced weight-2 slot for +1 (eliminated for K >= 3).")


def check_controls() -> None:
    """Verify exact moment formulas on AME(4,3) (n=4, no wt-1/2) and |1> x AME(4,3) (n=5, one wt-1, no wt-2)."""
    s_unnorm = (ZERO, (1, 0), (-1, 0))
    # Build AME(4,3) unnormalized: sum_{a,b in F3} |a, b, a+b, a+2b> (norm^2 = 9).
    ame4 = [ZERO] * 81
    for a in range(3):
        for b in range(3):
            idx = a * 27 + b * 9 + ((a + b) % 3) * 3 + ((a + 2 * b) % 3)
            ame4[idx] = (1, 0)
    ame4_t = tuple(ame4)
    # Apply P_S = (1/2) |S_unnorm><S_unnorm| to site j of an n-qutrit vector.
    # For exact integer arithmetic, apply 2 * P_S = |S_unnorm><S_unnorm| (so 2 M has exact Z[w3] entries).

    def apply_2ps_site(vec: tuple[tuple[int, int], ...], n: int, site: int) -> tuple[tuple[int, int], ...]:
        stride = 3 ** (n - 1 - site)
        block = 3 * stride
        out = [ZERO] * len(vec)
        for base in range(0, len(vec), block):
            for off in range(stride):
                i0 = base + off
                i1 = i0 + stride
                i2 = i1 + stride
                # <S_unnorm | (v0, v1, v2)> = v1 - v2
                diff = zsub(vec[i1], vec[i2])
                out[i1] = diff
                out[i2] = zsub(ZERO, diff)
        return tuple(out)

    def moments(vec: tuple[tuple[int, int], ...], n: int) -> tuple[Fraction, Fraction]:
        norm2 = vdot(vec, vec)
        require(norm2[1] == 0 and norm2[0] > 0, "bad vector norm")
        m2_vec = [ZERO] * len(vec)
        for j in range(n):
            wj = apply_2ps_site(vec, n, j)
            for idx in range(len(vec)):
                m2_vec[idx] = zadd(m2_vec[idx], wj[idx])
        m2_t = tuple(m2_vec)
        e1 = vdot(vec, m2_t)
        e2 = vdot(m2_t, m2_t)
        require(e1[1] == 0 and e2[1] == 0, "non-real moment expectation")
        return Fraction(e1[0], 2 * norm2[0]), Fraction(e2[0], 4 * norm2[0])

    m1_4, m2_4 = moments(ame4_t, 4)
    require(m1_4 == Fraction(4, 3) and m2_4 == Fraction(8, 3),
            f"AME(4,3) control mismatch: {m1_4}, {m2_4}")

    e1 = (ZERO, (1, 0), ZERO)
    st5 = kron_vec(e1, ame4_t)
    m1_5, m2_5 = moments(st5, 5)
    require(m1_5 == Fraction(11, 6) and m2_5 == Fraction(9, 2),
            f"|1>xAME(4,3) control mismatch: {m1_5}, {m2_5}")
    say("Exact moment controls passed: AME(4,3) (<M>=4/3, <M^2>=8/3) and |1>xAME(4,3) (<M>=11/6, <M^2>=9/2).")


def column_upper_bound(n: int) -> tuple[Fraction, tuple[int, int]]:
    """Exact upper bound on |<S^n | sigma>|^2 for any stabilizer state with no weight-2 checks.

    No weight-2 checks implies at most one site has a weight-1 check (with single-site
    expectation p1 in {0, 1/3, 1/2}), all remaining n-1 sites have expectation 1/3, and
    all site pairs are uncorrelated. Since M = sum_j P_{S,j} has spectrum {0, 1, ..., n}
    with unique eigenspace M = n spanned by |S>^n, any consecutive integers 0 <= a <= b <= n-1
    with b - a <= 1 satisfy |S^n><S^n| <= (M - a)(M - b) / ((n - a)(n - b)).
    """
    best: Fraction | None = None
    best_ab = (0, 0)
    for a in range(n):
        for b in (a, a + 1):
            if b >= n:
                continue
            denom = (n - a) * (n - b)
            worst = Fraction(0, 1)
            for p1 in (Fraction(0, 1), Fraction(1, 3), Fraction(1, 2)):
                mu = p1 + Fraction(n - 1, 3)
                var = p1 * (1 - p1) + Fraction(2 * (n - 1), 9)
                val = (var + (mu - a) * (mu - b)) / denom
                if val > worst:
                    worst = val
            if best is None or worst < best:
                best = worst
                best_ab = (a, b)
    assert best is not None
    return best, best_ab


def certify_ladder() -> None:
    floors: dict[int, int] = {1: 2, 2: 2}
    for n in range(3, 11):
        r = floors[n - 2]
        k = r + 1
        require(k >= 3 and k < 3 ** n, "slot or padding requirement failed")
        col_ub, ab = column_upper_bound(n)
        tr_ub = k * col_ub
        mu2 = Fraction(1, 3 ** n)
        gap2 = (1 - tr_ub) ** 2 - (k - 1) ** 2 * mu2
        require(tr_ub < 1 and gap2 > 0, f"no trace contradiction at n={n}, K={k}")
        floors[n] = k + 1
        say(f"n={n:2d}, r(n-2)={r}, K={k:2d}: (a,b)={ab}, col<={col_ub}, Tr<={tr_ub}, "
            f"mu^2=1/{3**n}, squared gap={gap2}")
        print(f"CERTIFIED chi(S^{n}) >= {floors[n]}", flush=True)


def main() -> int:
    s_unnorm, _ = check_target_and_base()
    check_two_copy_obstructions(s_unnorm)
    check_controls()
    certify_ladder()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
