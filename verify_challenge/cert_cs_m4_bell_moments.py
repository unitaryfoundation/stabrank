"""Exact four-copy controlled-S lower bound chi(CS^4) >= 7 by one-copy Bell
peeling and filtered Gram diagonal dominance.

Replays the exact two-copy base chi(CS^2) >= 3 from cert_cs_m3_m4_exact.py,
proves chi(CS^3) >= 5 by one-copy peeling, local obstruction closure at K = 4,
and filtered Gram diagonal dominance, and then applies the same induction with
a pure pigeonhole obstruction at K = 6 to prove chi(CS^4) >= 7.

All arithmetic is exact (Python integers, Gaussian integers, Fractions, and
SymPy symbolic checks). No floating-point operations or stored search tables
are used anywhere. See research/cs_m4_bell/proof.md for the mathematical proof.

Printed claims:
    CERTIFIED chi(CS^3) >= 5
    CERTIFIED chi(CS^4) >= 7
"""

from __future__ import annotations

import itertools
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import sympy as sp

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from stabrank_verify import target_vector  # noqa: E402

# ------------------------------------------------- exact Gaussian arithmetic -

GI = tuple[int, int]  # (re, im) in Z[i]
I4: tuple[GI, ...] = ((1, 0), (0, 1), (-1, 0), (0, -1))


def gadd(a: GI, b: GI) -> GI:
    return (a[0] + b[0], a[1] + b[1])


def gmul(a: GI, b: GI) -> GI:
    return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])


def gconj(a: GI) -> GI:
    return (a[0], -a[1])


def gdot(u: tuple[GI, ...], v: tuple[GI, ...]) -> GI:
    """Hermitian inner product <u | v> = sum_x conj(u_x) * v_x."""
    re = im = 0
    for a, b in zip(u, v):
        re += a[0] * b[0] + a[1] * b[1]
        im += a[0] * b[1] - a[1] * b[0]
    return (re, im)


def matvec(M: tuple[tuple[GI, ...], ...], v: tuple[GI, ...]) -> tuple[GI, ...]:
    out = []
    for row in M:
        re = im = 0
        for a, b in zip(row, v):
            re += a[0] * b[0] - a[1] * b[1]
            im += a[0] * b[1] + a[1] * b[0]
        out.append((re, im))
    return tuple(out)


def matmul(A: tuple[tuple[GI, ...], ...], B: tuple[tuple[GI, ...], ...]) -> tuple[tuple[GI, ...], ...]:
    n = len(A)
    out = []
    for i in range(n):
        row = []
        for j in range(n):
            re = im = 0
            for k in range(n):
                a, b = A[i][k], B[k][j]
                re += a[0] * b[0] - a[1] * b[1]
                im += a[0] * b[1] + a[1] * b[0]
            row.append((re, im))
        out.append(tuple(row))
    return tuple(out)


def canonical_ray(v: tuple[GI, ...]) -> tuple[tuple[Fraction, Fraction], ...]:
    """Divide a nonzero Z[i] vector by its first nonzero entry over Q(i)."""
    for a, b in v:
        if a or b:
            d = a * a + b * b
            return tuple(
                (Fraction(x * a + y * b, d), Fraction(y * a - x * b, d))
                for x, y in v
            )
    raise ValueError("zero vector has no canonical ray")


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"verification failed: {msg}")


# -------------------------------------------- 2-qubit Pauli & symplectic ops -
# Labels u in 0..15 encode (x0, z0, x1, z1) as u = (x0<<3)|(z0<<2)|(x1<<1)|z1.

_SINGLE_PAULI: dict[int, tuple[tuple[GI, ...], ...]] = {
    0: (((1, 0), (0, 0)), ((0, 0), (1, 0))),    # I (00)
    1: (((1, 0), (0, 0)), ((0, 0), (-1, 0))),   # Z (01)
    2: (((0, 0), (1, 0)), ((1, 0), (0, 0))),    # X (10)
    3: (((0, 0), (0, -1)), ((0, 1), (0, 0))),   # Y (11)
}
_PNAME = {0: "I", 1: "Z", 2: "X", 3: "Y"}


def label_name(u: int) -> str:
    return _PNAME[(u >> 2) & 3] + _PNAME[u & 3]


def symp2(u: int, v: int) -> int:
    """Symplectic inner product on F_2^4 for labels (x0, z0, x1, z1)."""
    x0, z0, x1, z1 = (u >> 3) & 1, (u >> 2) & 1, (u >> 1) & 1, u & 1
    y0, w0, y1, w1 = (v >> 3) & 1, (v >> 2) & 1, (v >> 1) & 1, v & 1
    return (x0 & w0) ^ (z0 & y0) ^ (x1 & w1) ^ (z1 & y1)


def kron2(A: tuple[tuple[GI, ...], ...], B: tuple[tuple[GI, ...], ...]) -> tuple[tuple[GI, ...], ...]:
    out = []
    for rA in A:
        for rB in B:
            out.append(tuple(gmul(a, b) for a in rA for b in rB))
    return tuple(out)


def build_paulis():
    """All 16 Hermitian 2-qubit Pauli matrices and structure constants C[u][v]."""
    P = [kron2(_SINGLE_PAULI[(u >> 2) & 3], _SINGLE_PAULI[u & 3]) for u in range(16)]
    I4_mat = P[0]
    for u in range(16):
        # Verify Hermitian and involutory
        for i in range(4):
            for j in range(4):
                require(P[u][i][j] == gconj(P[u][j][i]), f"P[{u}] not Hermitian")
        require(matmul(P[u], P[u]) == I4_mat, f"P[{u}]^2 != I")

    C: list[list[GI]] = [[(0, 0)] * 16 for _ in range(16)]
    for u in range(16):
        for v in range(16):
            prod = matmul(P[u], P[v])
            target = P[u ^ v]
            found = None
            for phase in I4:
                if all(prod[i][j] == gmul(phase, target[i][j]) for i in range(4) for j in range(4)):
                    found = phase
                    break
            require(found is not None, f"Pauli product ({u},{v}) failed")
            C[u][v] = found
    for u in range(16):
        for v in range(16):
            sign = (-1, 0) if symp2(u, v) else (1, 0)
            require(C[u][v] == gmul(sign, C[v][u]), f"commutation sign mismatch ({u},{v})")
    return P, C


# ------------------------------------------- target & 2-qubit stabilizers ----

CS_UNNORM: tuple[GI, ...] = ((1, 0), (1, 0), (1, 0), (0, 1))  # 2 |CS>


def check_target_and_expansion(P):
    """Cross-check |CS> against stabrank_verify and verify 16|CS><CS| Pauli expansion."""
    tgt = target_vector("CS", 1)
    require(len(tgt) == 4, "CS target must have length 4")
    for idx, (re, im) in enumerate(CS_UNNORM):
        diff = sp.simplify(2 * tgt[idx] - (re + im * sp.I))
        require(diff == 0, f"CS target mismatch at index {idx}")
    require(gdot(CS_UNNORM, CS_UNNORM) == (4, 0), "wrong norm^2 of 2|CS>")

    pos_checks: list[tuple[int, int]] = []
    zero_labels: list[int] = []
    for u in range(1, 16):
        ev = gdot(CS_UNNORM, matvec(P[u], CS_UNNORM))
        require(ev[1] == 0, f"non-real Pauli expectation on {label_name(u)}")
        if ev[0] == 0:
            zero_labels.append(u)
        elif ev[0] in (2, -2):
            pos_checks.append((u, 1 if ev[0] > 0 else -1))
        else:
            require(False, f"unexpected Pauli expectation {ev} on {label_name(u)}")
    require(len(zero_labels) == 3 and len(pos_checks) == 12,
            f"expected 3 zero and 12 nonzero Paulis, got {len(zero_labels)}, {len(pos_checks)}")

    # Verify matrix identity: 16 |CS><CS| = 4 I + 2 sum_{(u, s)} s P(u)
    lhs = [[gmul((4, 0), gmul(CS_UNNORM[i], gconj(CS_UNNORM[j]))) for j in range(4)] for i in range(4)]
    rhs = [[(0, 0) for _ in range(4)] for _ in range(4)]
    for i in range(4):
        for j in range(4):
            acc = gmul((4, 0), P[0][i][j])
            for u, s in pos_checks:
                acc = gadd(acc, gmul((2 * s, 0), P[u][i][j]))
            rhs[i][j] = acc
    require(lhs == rhs, "exact Pauli expansion of |CS><CS| failed")
    return pos_checks


def enumerate_2qubit_stabs(P):
    """All 60 two-qubit stabilizer states in exact Z[i], with their signed groups."""
    states: list[tuple[GI, ...]] = []
    for k in range(3):
        for pivots in itertools.combinations(range(2), k):
            nonp = [c for c in range(2) if c not in pivots]
            free_pos = [(r, c) for r in range(k) for c in nonp if c > pivots[r]]
            for free in itertools.product((0, 1), repeat=len(free_pos)):
                W = [[0, 0] for _ in range(k)]
                for r in range(k):
                    W[r][pivots[r]] = 1
                for (r, c), val in zip(free_pos, free):
                    W[r][c] = val
                for x0f in itertools.product((0, 1), repeat=2 - k):
                    x0 = [0, 0]
                    for c, val in zip(nonp, x0f):
                        x0[c] = val
                    cross = [(i, j) for i in range(k) for j in range(i + 1, k)]
                    for qv in itertools.product((0, 1), repeat=len(cross)):
                        for lv in itertools.product(range(4), repeat=k):
                            vec = [(0, 0)] * 4
                            for y in itertools.product((0, 1), repeat=k):
                                x0_b = (x0[0] + sum(y[r] * W[r][0] for r in range(k))) & 1
                                x1_b = (x0[1] + sum(y[r] * W[r][1] for r in range(k))) & 1
                                q = sum(qv[t] * y[i] * y[j] for t, (i, j) in enumerate(cross))
                                lin = sum(lv[r] * y[r] for r in range(k))
                                vec[(x0_b << 1) | x1_b] = I4[(lin + 2 * q) % 4]
                            states.append(tuple(vec))
    require(len(states) == 60, f"expected 60 two-qubit stabilizer states, got {len(states)}")
    require(len({canonical_ray(s) for s in states}) == 60, "duplicate 2-qubit stabilizer states")

    groups: list[frozenset[tuple[int, int]]] = []
    for s in states:
        grp = []
        for u in range(1, 16):
            ps = matvec(P[u], s)
            if ps == s:
                grp.append((u, 1))
            elif ps == tuple((-a, -b) for a, b in s):
                grp.append((u, -1))
        require(len(grp) == 3, f"2-qubit stabilizer must have 3 nonidentity checks, got {len(grp)}")
        groups.append(frozenset(grp))
    require(len(set(groups)) == 60, "2-qubit stabilizer groups not distinct")

    dark_indices = [i for i, s in enumerate(states) if gdot(s, CS_UNNORM) == (0, 0)]
    require(len(dark_indices) == 6, f"expected 6 dark 2-qubit stabilizers on |CS>, got {len(dark_indices)}")
    return states, groups, dark_indices


# ----------------------------------------- shared checks & local obstructions -

def check_shared_checks(P, states, dark_indices):
    """Every nonidentity 2-qubit Pauli P(u) has a dark b0 with b=P(u)b0 bright."""
    for u in range(1, 16):
        found = False
        for idx in dark_indices:
            b0 = states[idx]
            b = matvec(P[u], b0)
            if gdot(b, CS_UNNORM) != (0, 0) and gdot(b, matvec(P[u], CS_UNNORM)) == (0, 0):
                found = True
                break
        require(found, f"no dark-to-bright 1-copy contraction for {label_name(u)}")
    print("Shared-check elimination: all 15/15 nonidentity 2-qubit Paulis have dark-to-bright contractions.")


def all_subspaces_f2_4() -> list[frozenset[int]]:
    """All 67 linear subspaces of F_2^4."""
    subs: set[frozenset[int]] = {frozenset([0])}
    for v in range(1, 16):
        subs.add(frozenset([0, v]))
    for a, b in itertools.combinations(range(1, 16), 2):
        subs.add(frozenset([0, a, b, a ^ b]))
    for a, b, c in itertools.combinations(range(1, 16), 3):
        span = {0, a, b, c, a ^ b, a ^ c, b ^ c, a ^ b ^ c}
        if len(span) == 8:
            subs.add(frozenset(span))
    subs.add(frozenset(range(16)))
    res = list(subs)
    require(len(res) == 67, f"expected 67 subspaces of F_2^4, got {len(res)}")
    return res


def check_local_obstructions(P, states, groups, dark_indices, pos_checks, subspaces):
    """Verify 1-copy local obstructions and the symplectic alternative on all 67 subspaces."""
    obstructed: dict[tuple[int, int], tuple[int, tuple[tuple[int, int], ...]]] = {}
    for u in range(1, 16):
        for sgn in (1, -1):
            for idx in dark_indices:
                b0 = states[idx]
                grp = groups[idx]
                if (u, -sgn) not in grp:
                    continue
                qp = next(v for v, _ in grp if v != u)
                require(symp2(u, qp) == 0, "group generators must commute")
                all_bright = True
                for r in range(16):
                    if symp2(r, u) == 0 and symp2(r, qp) == 1:
                        b1 = matvec(P[r], b0)
                        # Check b1 stays in (-sgn)-eigenspace of P(u), bright on CS, dark on P(r)CS
                        pb1 = matvec(P[u], b1)
                        want = b1 if (-sgn == 1) else tuple((-a, -b) for a, b in b1)
                        require(pb1 == want, "translate left opposite eigenspace")
                        require(gdot(b1, matvec(P[r], CS_UNNORM)) == (0, 0),
                                "translated target branch did not vanish")
                        if gdot(b1, CS_UNNORM) == (0, 0):
                            all_bright = False
                            break
                if all_bright:
                    u_qp = u ^ qp
                    slots = ((qp, 1), (qp, -1), (u_qp, 1), (u_qp, -1))
                    obstructed[(u, sgn)] = (qp, slots)
                    break

    require(len(obstructed) == 18, f"expected 18 obstructed 1-copy checks, got {len(obstructed)}")
    for chk in pos_checks:
        require(chk in obstructed, f"positive check {label_name(chk[0])}({chk[1]:+d}) not obstructed")

    # Verify symplectic alternative on every obstructed pair (u, qp) across all 67 local subspaces
    for (u, _), (qp, _) in obstructed.items():
        u_qp = u ^ qp
        for V in subspaces:
            has_elim = any(symp2(r, u) == 0 and symp2(r, qp) == 1 for r in V)
            in_qp = all(symp2(r, qp) == 0 for r in V)
            in_uqp = all(symp2(r, u_qp) == 0 for r in V)
            require(has_elim == (not in_qp and not in_uqp),
                    f"symplectic alternative failed for ({u}, {qp})")

    print("Local 1-copy obstructions: 18 signed checks (all 12 positive checks of |CS><CS|) "
          "verified over all 67 subspaces of F_2^4.")
    return obstructed


def check_k4_closure(C, groups, obstructed, pos_checks, subspaces):
    """Exhaustive local check-subgroup closure at K = 4 (with K = 3 positive control)."""
    # Verify independently that there are exactly 1 + 30 + 60 = 91 valid isotropic
    # signed check subgroups of the 2-qubit Hermitian Pauli group not containing -I.
    iso_dim2 = [V for V in subspaces if len(V) == 4 and all(symp2(a, b) == 0 for a in V for b in V)]
    require(len(iso_dim2) == 15, f"expected 15 isotropic 2D subspaces, got {len(iso_dim2)}")
    size3_from_iso: set[frozenset[tuple[int, int]]] = set()
    for V in iso_dim2:
        nz = sorted(v for v in V if v != 0)
        a, b, ab = nz[0], nz[1], nz[2]
        require(a ^ b == ab, "invalid 2D subspace")
        ph = C[a][b]
        require(ph in ((1, 0), (-1, 0)), "commuting Hermitian Paulis must have real product sign")
        prod_sgn = ph[0]
        for sa in (1, -1):
            for sb in (1, -1):
                sab = sa * sb * prod_sgn
                size3_from_iso.add(frozenset([(a, sa), (b, sb), (ab, sab)]))
    require(size3_from_iso == set(groups), "60 stabilizer groups do not match all 60 size-3 signed groups")

    local_groups: list[frozenset[tuple[int, int]]] = [frozenset()]
    for u in range(1, 16):
        local_groups.append(frozenset([(u, 1)]))
        local_groups.append(frozenset([(u, -1)]))
    local_groups.extend(sorted(size3_from_iso, key=lambda g: sorted(g)))
    require(len(local_groups) == 91, f"expected 91 local check subgroups, got {len(local_groups)}")

    obs_sets = {chk: frozenset(slots) for chk, (_, slots) in obstructed.items()}

    def find_valid_tuple(K: int, c0: tuple[int, int]):
        # Because c0 is obstructed, req0 is non-empty, so every g in cands is non-empty.
        # Pairwise disjointness (Lemma 1) therefore forces the K - 1 remaining columns to
        # choose strictly distinct elements of cands, making ordered indexing lossless.
        require(c0 in obs_sets, f"expected obstructed check in closure search, got {c0}")
        cand0 = [g for g in local_groups if c0 in g]
        for g0 in cand0:
            req0 = [obs_sets[c] for c in g0 if c in obs_sets]
            cands = [g for g in local_groups if not (g & g0) and all(g & req for req in req0)]

            def backtrack(chosen: list[frozenset[tuple[int, int]]], start: int):
                if len(chosen) == K:
                    return chosen
                for idx in range(start, len(cands)):
                    g = cands[idx]
                    if any(g & ch for ch in chosen):
                        continue
                    ok = True
                    for ch in chosen:
                        for c in ch:
                            if c in obs_sets and not (g & obs_sets[c]):
                                ok = False
                                break
                        if not ok:
                            break
                    if not ok:
                        continue
                    for c in g:
                        if c in obs_sets:
                            req = obs_sets[c]
                            if any(not (ch & req) for ch in chosen):
                                ok = False
                                break
                    if not ok:
                        continue
                    res = backtrack(chosen + [g], idx + 1)
                    if res is not None:
                        return res
                return None

            res = backtrack([g0], 0)
            if res is not None:
                return res
        return None

    # Positive control at K = 3: the local signature of the known rank-3 CS^2 witness must survive
    name_to_u = {label_name(u): u for u in range(1, 16)}
    cs2_sig = [
        frozenset([(name_to_u["IZ"], 1), (name_to_u["ZI"], 1), (name_to_u["ZZ"], 1)]),
        frozenset([(name_to_u["IY"], 1), (name_to_u["YI"], 1), (name_to_u["YY"], 1)]),
        frozenset([(name_to_u["ZY"], -1), (name_to_u["XX"], 1), (name_to_u["YZ"], -1)]),
    ]
    for i in range(3):
        require(cs2_sig[i] in size3_from_iso, "CS^2 witness subgroup invalid")
        for j in range(3):
            if i == j:
                continue
            require(not (cs2_sig[i] & cs2_sig[j]), "CS^2 witness shares a check")
            for c in cs2_sig[i]:
                if c in obs_sets:
                    require(bool(cs2_sig[j] & obs_sets[c]), "CS^2 witness failed obstruction")
    k3_survivors = sum(1 for c0 in pos_checks if find_valid_tuple(3, c0) is not None)
    require(k3_survivors > 0, "positive control failed: K=3 should admit positive checks")

    # Exclusion at K = 4: 0 of the 12 positive checks may survive
    k4_survivors = [c0 for c0 in pos_checks if find_valid_tuple(4, c0) is not None]
    require(not k4_survivors, f"K=4 closure failed: surviving positive checks {k4_survivors}")
    print(f"Local closure over all 91 check subgroups: K=3 positive control passed "
          f"({k3_survivors}/12 survive); K=4 leaves 0/12 positive checks.")


# ----------------------------------------------- off-diagonal Gram bounds ----

def check_off_diagonal_bounds(C, pos_checks):
    """Exact non-orthogonal and orthogonal per-copy bounds for I - P_CS."""
    # Non-orthogonal bound: enumerate all 1024 binary 4x4 matrices M with M + M^T = J (mod 2)
    # and all 16 basis phase choices w(e_a) in {+-1} (if M_aa=0) or {+-i} (if M_aa=1).
    # Represent M as 4 row bitmasks; basis e_0=8, e_1=4, e_2=2, e_3=1.
    basis = (8, 4, 2, 1)
    J = ((0, 1, 0, 0), (1, 0, 0, 0), (0, 0, 0, 1), (0, 0, 1, 0))
    upper_pos = [(i, j) for i in range(4) for j in range(i + 1, 4)]

    # Precompute conjugate structure constants conj(C[u][v]) as GI
    C_conj = [[gconj(C[u][v]) for v in range(16)] for u in range(16)]
    # Precompute bit splitting for each u in 1..15: (first_basis_bit, rest)
    split = [(0, 0)]
    for u in range(1, 16):
        e = next(b for b in basis if u & b)
        split.append((e, u ^ e))

    total_maps = 0
    cocycle_maps = 0
    max_num = 0  # numerator of |6 - sum s*w(u)|^2, divided by 64 gives |3/4 - (1/8) sum s*w(u)|^2

    for diag_bits in itertools.product((0, 1), repeat=4):
        for up_bits in itertools.product((0, 1), repeat=6):
            M = [[0] * 4 for _ in range(4)]
            for i in range(4):
                M[i][i] = diag_bits[i]
            for (i, j), val in zip(upper_pos, up_bits):
                M[i][j] = val
                M[j][i] = val ^ J[i][j]
            # Precompute Mv[v] = bitmask of M @ v (mod 2) for all v in 0..15
            # Row i of M has bitmask row_m[i]; u^T M v = parity(u & Mv[v])
            row_m = [
                (M[i][0] << 3) | (M[i][1] << 2) | (M[i][2] << 1) | M[i][3]
                for i in range(4)
            ]
            Mv = [0] * 16
            for v in range(16):
                res = 0
                for i in range(4):
                    if (row_m[i] & v).bit_count() & 1:
                        res |= 1 << (3 - i)
                Mv[v] = res
            # Verify u^T M v + v^T M u == symp2(u, v) for all basis pairs
            for a in range(4):
                for b in range(4):
                    lhs = (M[a][b] ^ M[b][a]) & 1
                    require(lhs == symp2(basis[a], basis[b]), "M + M^T != J")

            choices = [((1, 0), (-1, 0)) if diag_bits[i] == 0 else ((0, 1), (0, -1)) for i in range(4)]
            for wb in itertools.product(*choices):
                total_maps += 1
                w: list[GI] = [(0, 0)] * 16
                w[0] = (1, 0)
                w[8], w[4], w[2], w[1] = wb
                for u in range(1, 16):
                    if w[u] != (0, 0):
                        continue
                    e, rest = split[u]
                    bit = (e & Mv[rest]).bit_count() & 1
                    prod = gmul(C_conj[e][rest], gmul(w[e], w[rest]))
                    w[u] = (-prod[0], -prod[1]) if bit else prod

                # Verify full 256-pair multiplication law
                is_cocycle = True
                for u in range(16):
                    for v in range(16):
                        bit = (u & Mv[v]).bit_count() & 1
                        rhs = gmul(C_conj[u][v], gmul(w[u], w[v]))
                        if bit:
                            rhs = (-rhs[0], -rhs[1])
                        if w[u ^ v] != rhs:
                            is_cocycle = False
                            break
                    if not is_cocycle:
                        break
                if is_cocycle:
                    cocycle_maps += 1
                # Compute |6 - sum s*w(u)|^2 (checked over ALL 16384 maps, a superset of cocycles)
                sre = sim = 0
                for u, s in pos_checks:
                    sre += s * w[u][0]
                    sim += s * w[u][1]
                dre, dim = 6 - sre, -sim
                num = dre * dre + dim * dim
                if num > max_num:
                    max_num = num

    require(total_maps == 16384 and cocycle_maps == 16384,
            f"expected all 16384 algebraic maps to satisfy 256-pair cocycle law, got {cocycle_maps}/{total_maps}")
    non_orth_factor2 = Fraction(max_num, 64)
    require(non_orth_factor2 == Fraction(49, 16),
            f"expected exact non-orthogonal factor^2 = 49/16, got {non_orth_factor2}")

    # Orthogonal bound: max number of positive-weight probes anticommuting with h_j in F_2^4
    max_anti = max(sum(symp2(u, h) for u, _ in pos_checks) for h in range(16))
    require(max_anti == 8, f"expected max 8 anticommuting probes, got {max_anti}")
    orth_factor2 = 2 * Fraction(max_anti, 8) ** 2  # (max_anti / 8 * sqrt(2))^2 = 2
    require(orth_factor2 == Fraction(2, 1), f"unexpected orthogonal factor^2 = {orth_factor2}")

    print(f"Off-diagonal bounds: all {cocycle_maps} exact 2-qubit cocycles give "
          f"non-orthogonal factor^2 <= {non_orth_factor2} (7/4); "
          f"orthogonal probe count <= {max_anti}/12 gives factor^2 <= {orth_factor2}.")
    return non_orth_factor2, orth_factor2


# -------------------------------------------- induction & base replay --------

def replay_base() -> None:
    """Replay cert_cs_m3_m4_exact.py from scratch and require chi(CS^2) >= 3."""
    base_script = HERE / "cert_cs_m3_m4_exact.py"
    proc = subprocess.run([sys.executable, str(base_script)], capture_output=True, text=True, check=True)
    print(proc.stdout, end="")
    lines = [line.strip() for line in proc.stdout.splitlines()]
    require("CERTIFIED chi(CS^2) >= 3" in lines, "base certificate did not print CERTIFIED chi(CS^2) >= 3")


def certify_step(m: int, k: int, r: int, non_orth_factor2: Fraction, orth_factor2: Fraction,
                 via_closure: bool = False) -> int:
    """Exclude rank <= K at m copies of |CS> given chi(CS^(m-1)) >= r."""
    require(m >= 3 and 2 <= k <= (1 << (2 * m)), f"invalid parameters m={m}, K={k}")
    require(k - 2 < r, f"two-column elimination needs K - 2 < r, got K={k}, r={r}")
    if not via_closure:
        require(k - 1 > 4, f"pigeonhole needs K - 1 > 4, got K={k}")
    else:
        require(k == 4, "closure exclusion was verified for K = 4")

    diag2 = Fraction(9, 16)  # diagonal >= 3/4
    mu2 = Fraction(1, 4 ** m)
    off2 = max(non_orth_factor2, orth_factor2) * mu2
    row_sum2 = (k - 1) ** 2 * off2
    margin = diag2 - row_sum2
    require(margin > 0, f"no diagonal dominance at m={m}, K={k}: {diag2} vs {row_sum2}")

    how = "K=4 local closure" if via_closure else "pigeonhole (K-1 > 4)"
    print(f"CS m={m}, K={k}, r={r} ({how}): diag^2 >= {diag2}, "
          f"off-diag row sum^2 <= {row_sum2}, margin = {margin} > 0.")
    if m == 4 and k == 6:
        triv_row2 = (k - 1) ** 2 * Fraction(81, 16) * mu2
        require(diag2 - triv_row2 > 0, "trivial triangle-inequality check failed at m=4, K=6")
        print(f"  (trivial triangle-inequality bound 9/4 also suffices at m=4, K=6: "
              f"row sum^2 <= {triv_row2}, margin = {diag2 - triv_row2} > 0)")
    return k + 1


def main() -> int:
    replay_base()
    P, C = build_paulis()
    pos_checks = check_target_and_expansion(P)
    states, groups, dark_indices = enumerate_2qubit_stabs(P)
    check_shared_checks(P, states, dark_indices)
    subspaces = all_subspaces_f2_4()
    obstructed = check_local_obstructions(P, states, groups, dark_indices, pos_checks, subspaces)
    check_k4_closure(C, groups, obstructed, pos_checks, subspaces)
    non_orth_factor2, orth_factor2 = check_off_diagonal_bounds(C, pos_checks)

    r3 = certify_step(m=3, k=4, r=3, non_orth_factor2=non_orth_factor2,
                      orth_factor2=orth_factor2, via_closure=True)
    require(r3 == 5, "unexpected m=3 lower bound")
    print("CERTIFIED chi(CS^3) >= 5")

    r4 = certify_step(m=4, k=6, r=r3, non_orth_factor2=non_orth_factor2,
                      orth_factor2=orth_factor2, via_closure=False)
    require(r4 == 7, "unexpected m=4 lower bound")
    print("CERTIFIED chi(CS^4) >= 7")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
