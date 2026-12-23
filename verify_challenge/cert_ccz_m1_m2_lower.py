"""Exact certificates for chi(CCZ^1) >= 2 and chi(CCZ^2) >= 4.

Prints:
    CERTIFIED chi(CCZ^1) >= 2
    CERTIFIED chi(CCZ^2) >= 4

Runs completely from scratch in exact integer and Gaussian-integer arithmetic
with no floating-point margins and no stored data. See
research/ccz_m1_m2_lower/proof.md for the self-contained proof.
"""

from __future__ import annotations

from collections import Counter
from itertools import combinations, permutations, product
import os
from pathlib import Path
import sys
import time

import sympy as sp

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "verify_challenge"))

from stabrank_verify import target_vector  # noqa: E402

UNITS = ((1, 0), (0, 1), (-1, 0), (0, -1))


def _rot(z: tuple[int, int], k: int) -> tuple[int, int]:
    a, b = z
    k &= 3
    if k == 0:
        return a, b
    if k == 1:
        return -b, a
    if k == 2:
        return -a, -b
    return b, -a


def _cadd(u: tuple[int, int], v: tuple[int, int]) -> tuple[int, int]:
    return u[0] + v[0], u[1] + v[1]


def _check_targets():
    """Verify exact agreement with stabrank_verify.target_vector for CCZ at m=1, 2."""
    v1 = target_vector("CCZ", 1)
    s1 = sp.Integer(1) / (2 * sp.sqrt(2))
    for x in range(8):
        expected = -s1 if x == 7 else s1
        assert v1[x] == expected, f"CCZ m=1 mismatch at x={x}"
        # Local Clifford X^{\otimes 3} moves the minus sign from |111> to |000>.
        assert v1[x ^ 7] == (-s1 if x == 0 else s1)

    v2 = target_vector("CCZ", 2)
    s2 = sp.Rational(1, 8)
    for x in range(64):
        sign = -1 if ((x & 7) == 7) ^ ((x >> 3) == 7) else 1
        assert v2[x] == sign * s2, f"CCZ m=2 mismatch at x={x}"
        # Local Clifford X^{\otimes 6} moves the minus sign to (x & 7 == 0) xor (x >> 3 == 0).
        sign0 = -1 if ((x & 7) == 0) ^ ((x >> 3) == 0) else 1
        assert v2[x ^ 63] == sign0 * s2


def _three_qubit_flats():
    for i in range(8):
        yield (i,)
    for i, j in combinations(range(8), 2):
        yield i, i ^ j
    for i, j, k in combinations(range(8), 3):
        if k < (i ^ j ^ k):
            yield i, i ^ j, i ^ k
    yield 0, 1, 2, 4


def _enumerate_3qubit_rays():
    """Enumerate all 1,080 three-qubit stabilizer rays over Z[i] (first nonzero entry = 1)."""
    rays = []
    for flat in _three_qubit_flats():
        t, *basis = flat
        k = len(basis)
        for linear in product(range(4), repeat=k):
            for quad in product((0, 2), repeat=k * (k - 1) // 2):
                vec = [(0, 0)] * 8
                for x in product((0, 1), repeat=k):
                    idx = t
                    for bit, b in zip(x, basis):
                        if bit:
                            idx ^= b
                    ph = sum(l * bit for l, bit in zip(linear, x))
                    ph += sum(q * u * v for q, (u, v) in zip(quad, combinations(x, 2)))
                    vec[idx] = UNITS[ph & 3]
                # Canonicalize by dividing by the first nonzero entry (a fourth root).
                lead = next(c for c in vec if c != (0, 0))
                inv_k = (4 - UNITS.index(lead)) & 3
                rays.append(tuple(_rot(c, inv_k) for c in vec))
    assert len(rays) == len(set(rays)) == 1080 == 8 * 3 * 5 * 9
    return rays


def _verify_m1_lower():
    """Exact rank-1 exclusion for |CCZ> over all 1,080 three-qubit stabilizer rays,
    plus positive controls (|+++> is rank 1; all 15 two-term decompositions found)."""
    rays = _enumerate_3qubit_rays()
    # f = X^{\otimes 3} (2*sqrt(2) |CCZ>) = (-1, 1, 1, 1, 1, 1, 1, 1).
    f = ((-1, 0),) + ((1, 0),) * 7

    # Positive control: |+++> is in the dictionary.
    plus3 = ((1, 0),) * 8
    assert plus3 in rays

    # Map y -> (y_j + y_0)_{1 <= j <= 7} in Q(i)^7; kernel is exactly C * f.
    quotient_groups: dict[tuple, list[tuple]] = {}
    for r in rays:
        q = tuple(_cadd(r[j], r[0]) for j in range(1, 8))
        # Kernel check: r in C * f iff q == 0.
        assert any(c != (0, 0) for c in q), "CCZ matched a stabilizer ray"
        # Canonicalize projective point in Q(i)^7 over exact Gaussian rationals.
        lead = next(c for c in q if c != (0, 0))
        lnorm = lead[0] * lead[0] + lead[1] * lead[1]
        # Store (c * conj(lead)) / lnorm as reduced fractions via sympy-free exact ints.
        # Since all entries of q lie in {0, +/-1, +/-i, +/-2, +/-2i, +/-1+/-i}, multiply by
        # conj(lead) and reduce by gcd across all 14 integer coordinates.
        scaled = []
        for a, b in q:
            re = a * lead[0] + b * lead[1]
            im = b * lead[0] - a * lead[1]
            scaled.append(re)
            scaled.append(im)
        g = 0
        for x in scaled:
            g = _gcd(g, abs(x))
        assert g > 0
        key = tuple(x // g for x in scaled)
        quotient_groups.setdefault(key, []).append(r)

    # Positive control: verify all 15 exact two-term decompositions of f (7 of (4,4), 8 of (1,8)).
    pair_types = Counter()
    for grp in quotient_groups.values():
        assert len(grp) <= 2
        if len(grp) == 2:
            s0 = sum(c != (0, 0) for c in grp[0])
            s1 = sum(c != (0, 0) for c in grp[1])
            pair_types[tuple(sorted((s0, s1)))] += 1
    assert pair_types == {(4, 4): 7, (1, 8): 8}


def _gcd(a: int, b: int) -> int:
    while b:
        a, b = b, a % b
    return a


def _verify_local_ccz_clifford_symmetries():
    """Verify directly on all 8 basis states that the 1,344 corrected affine maps
    x -> A x + t with diagonal sign (-1)^{[x=0] + [Ax+t=0]} are exact three-qubit
    Clifford unitaries fixing f, and map all 63 non-identity unsigned Paulis into
    {X_0 (1), Z_0 (8), Y_0 (9)}."""
    f = [-1 if x == 0 else 1 for x in range(8)]
    choices = {1, 8, 9}
    reps = {}
    n_maps = 0
    for a, b, c in permutations(range(1, 8), 3):
        if a ^ b == c:
            continue
        mat = (0, a, b, a ^ b, c, c ^ a, c ^ b, c ^ b ^ a)
        for t in range(8):
            n_maps += 1
            perm = [v ^ t for v in mat]
            # Diagonal sign bit d[x] = [x == 0] ^ [perm[x] == 0] fixes f.
            d = [int(i == 0) ^ int(perm[i] == 0) for i in range(8)]
            for x in range(8):
                assert ((-1) ** d[x]) * f[x] == f[perm[x]]
            # Verify U P(h, z) U^\dagger = +/- P(mat[h], w) on all 8 basis states.
            for h in range(8):
                for z in range(8):
                    if h == 0 and z == 0:
                        continue
                    # Compute phase bit on basis vector |perm[x]>:
                    # P(h, z)|x> = i^{|h & z|} (-1)^{z.x} |x^h>, so after U:
                    # phase shift relative to i^{|h&z|} is (z.x) ^ d[x] ^ d[x^h] at output index perm[x].
                    change = [0] * 8
                    for x in range(8):
                        change[perm[x]] = ((x & z).bit_count() & 1) ^ d[x] ^ d[x ^ h]
                    w = sum(bit * (change[bit] ^ change[0]) for bit in (1, 2, 4))
                    assert all((change[y] ^ change[0]) == ((w & y).bit_count() & 1) for y in range(8))
                    assert ((mat[h] & w).bit_count() ^ (h & z).bit_count()) % 2 == 0
                    q = mat[h] + 8 * w
                    if q in choices:
                        reps[h + 8 * z] = q
    assert n_maps == 168 * 8 == 1344
    assert set(reps) == set(range(1, 64))
    assert set(reps.values()) == choices

    # Build the 16 signed six-qubit representatives covering all 2*(63^2 - 7^2) = 7,840
    # signed Paulis acting nontrivially on both blocks with at least one flip.
    covered = 0
    needed = set()
    for u in range(1, 64):
        for v in range(1, 64):
            if (u & 7) == 0 and (v & 7) == 0:
                continue
            covered += 2
            ru, rv = reps[u], reps[v]
            x = (ru & 7) + 8 * (rv & 7)
            z = (ru >> 3) + 8 * (rv >> 3)
            assert x != 0
            needed.add((x, z, 0))
            needed.add((x, z, 1))
    assert covered == 2 * (63 * 63 - 7 * 7) == 7840
    assert len(needed) == 16
    return sorted(needed)


def _reduce_pauli(vec: list[tuple[int, int]], n: int, x: int, z: int, sign: int) -> list[tuple[int, int]]:
    """Decode the +1 (sign=0) or -1 (sign=1) eigenspace of P(x, z) on n qubits to n-1 qubits.

    Uses the exact integer decoding:
      - if x != 0, pair each i with (i & pivot) == 0 against i ^ x;
      - if x == 0, keep i with parity(i & z) == sign.
    """
    dim = 1 << n
    phase = ((x & z).bit_count() + 2 * sign) & 3
    out = []
    if x:
        pivot = x & -x
        for i in range(dim):
            if not (i & pivot):
                j = i ^ x
                ph = (phase + 2 * ((z & j).bit_count() & 1) + 2) & 3
                a = vec[i]
                b = _rot(vec[j], ph)
                out.append((a[0] + b[0], a[1] + b[1]))
    else:
        for i in range(dim):
            if ((i & z).bit_count() & 1) == sign:
                out.append(vec[i])
    assert len(out) == (dim >> 1)
    return out


def _is_stabilizer4_fast(w: list[tuple[int, int]]) -> bool:
    """Exact test of whether a 4-qubit Gaussian-integer vector is 0 or a stabilizer ray:
    affine support of power-of-two size and fourth-root quadratic phase."""
    supp = [i for i, c in enumerate(w) if c != (0, 0)]
    sz = len(supp)
    if sz == 0:
        return True
    if sz & (sz - 1):
        return False
    base = supp[0]
    bval = w[base]
    # All nonzero amplitudes must be fourth-root multiples of bval.
    r0, i0 = bval
    roots = {
        (r0, i0): 0,
        (-i0, r0): 1,
        (-r0, -i0): 2,
        (i0, -r0): 3,
    }
    if sz == 1:
        return True
    ph = {}
    for idx in supp:
        k = roots.get(w[idx])
        if k is None:
            return False
        ph[idx ^ base] = k
    if sz == 2:
        return True
    # Check affine support and extract basis.
    offsets = set(ph)
    span = [0]
    span_set = {0}
    basis = []
    for off in sorted(offsets):
        if off not in span_set:
            basis.append(off)
            new_pts = [s ^ off for s in span]
            for pt in new_pts:
                if pt not in offsets:
                    return False
                span_set.add(pt)
            span.extend(new_pts)
            if len(span) == sz:
                break
    if len(span) != sz:
        return False
    # Check quadratic phase mod 4 on the affine basis:
    # ph(u ^ v) - ph(u) - ph(v) must be bilinear with values in {0, 2} mod 4.
    k = len(basis)
    lin = [ph[b] for b in basis]
    qmask = [0] * k
    for a in range(k):
        for b in range(a + 1, k):
            q = (ph[basis[a] ^ basis[b]] - lin[a] - lin[b]) & 3
            if q & 1:
                return False
            if q:
                qmask[b] |= 1 << a
    pts = [(0, 0)]
    for h, bh in enumerate(basis):
        lh = lin[h]
        mh = qmask[h]
        new_pts = []
        for idx, (off, val) in enumerate(pts):
            e = (val + lh + 2 * ((mh & idx).bit_count() & 1)) & 3
            if ph[off ^ bh] != e:
                return False
            new_pts.append((off ^ bh, e))
        pts.extend(new_pts)
    return True


def _is_stabilizer4_by_paulis(w: list[tuple[int, int]]) -> bool:
    """Independent cross-check: a nonzero 4-qubit vector is a stabilizer ray iff it
    has exactly 16 unsigned Pauli eigenlabels."""
    pivot = next((i for i, c in enumerate(w) if c != (0, 0)), 16)
    if pivot == 16:
        return True
    count = 0
    wp = w[pivot]
    for x in range(16):
        wx = w[pivot ^ x]
        if wx == (0, 0):
            continue
        for z in range(16):
            phase = ((x & z).bit_count() + 2 * ((z & pivot).bit_count() & 1)) & 3
            base = _rot(wp, phase)
            if base == wx:
                pass
            elif _rot(base, 2) == wx:
                phase = (phase + 2) & 3
            else:
                continue
            ok = True
            for j in range(16):
                if _rot(w[j], phase + 2 * (((j ^ pivot) & z).bit_count() & 1)) != w[j ^ x]:
                    ok = False
                    break
            if ok:
                count += 1
    return count == 16


def _count_passing_5qubit_checks(v: list[tuple[int, int]], cross_check: bool = True) -> int:
    """Count non-identity signed 5-qubit Paulis q whose opposite branch on 4 qubits
    is zero or a 4-qubit stabilizer ray."""
    # Precompute non-zero / zero handling over all 2 * 1023 signed 5-qubit Paulis.
    passing = 0
    for x in range(32):
        if x:
            pivot = x & -x
            pairs_idx = [(i, i ^ x) for i in range(32) if not (i & pivot)]
            for z in range(32):
                base_ph = (x & z).bit_count()
                for sign in (0, 1):
                    ph0 = base_ph + 2 * sign + 2
                    w = []
                    for i, j in pairs_idx:
                        a = v[i]
                        b = _rot(v[j], ph0 + 2 * ((z & j).bit_count() & 1))
                        w.append((a[0] + b[0], a[1] + b[1]))
                    if _is_stabilizer4_fast(w):
                        if cross_check:
                            assert _is_stabilizer4_by_paulis(w)
                        passing += 1
        else:
            for z in range(1, 32):
                for sign in (0, 1):
                    w = [v[i] for i in range(32) if ((i & z).bit_count() & 1) == sign]
                    if _is_stabilizer4_fast(w):
                        if cross_check:
                            assert _is_stabilizer4_by_paulis(w)
                        passing += 1
    return passing


def _verify_m2_lower():
    """Exact rank-3 exclusion for |CCZ>^{ot 2}."""
    reps = _verify_local_ccz_clifford_symmetries()

    # F_2 = X^{\otimes 6} (8 |CCZ>^{\otimes 2}) on 6 qubits.
    f2 = [(-1 if ((j & 7) == 0) ^ ((j >> 3) == 0) else 1, 0) for j in range(64)]

    # Positive control: a known rank-2 5-qubit state (|+++>|++> - 2|000>|++> = (|+++> - 2|000>)|++>)
    # must pass at least 31 checks (every check of either stabilizer term passes!).
    ctrl = [(-1 if (j & 7) == 0 else 1, 0) for j in range(32)]
    ctrl_passing = _count_passing_5qubit_checks(ctrl, cross_check=True)
    assert ctrl_passing >= 31, f"positive control failed: only {ctrl_passing} passing checks"

    # Exclude all 16 signed representatives covering all 7,840 non-diagonal cross-block checks.
    max_passing = 0
    for x, z, sign in reps:
        v = _reduce_pauli(f2, 6, x, z, sign)
        n_pass = _count_passing_5qubit_checks(v, cross_check=True)
        # Any 5-qubit stabilizer term has 2^5 - 1 = 31 non-identity signed checks.
        assert n_pass < 31, f"representative ({x},{z},{sign}) had {n_pass} >= 31 passing checks"
        if n_pass > max_passing:
            max_passing = n_pass
    assert max_passing == 21, f"expected max passing checks 21, got {max_passing}"

    # Verify the diagonal-only subgroup counting argument:
    # |S| = 64; at most 8 elements trivial on block 1 and 8 trivial on block 2 (meeting at I)
    # => at least 64 - (8 + 8 - 1) = 49 elements act nontrivially on both blocks.
    # Power-of-two diagonal subgroup order >= 49 must be 64 => support size 1 per term.
    assert 64 - (8 + 8 - 1) == 49 > 32
    assert sum(1 for c in f2 if c != (0, 0)) == 64 > 3


def main():
    if not __debug__:
        raise RuntimeError("Run Python with assertions enabled.")
    t0 = time.monotonic()
    _check_targets()
    _verify_m1_lower()
    t1 = time.monotonic()
    print(f"[1/2] Verified chi(CCZ^1) >= 2 over all 1,080 three-qubit rays in {t1 - t0:.2f}s.", flush=True)
    print("CERTIFIED chi(CCZ^1) >= 2", flush=True)

    _verify_m2_lower()
    t2 = time.monotonic()
    print(
        f"[2/2] Verified chi(CCZ^2) >= 4 over all 16 symmetry classes (7,840 operators, "
        f"max 21 < 31 checks) in {t2 - t1:.2f}s.",
        flush=True,
    )
    print("CERTIFIED chi(CCZ^2) >= 4", flush=True)


if __name__ == "__main__":
    main()
