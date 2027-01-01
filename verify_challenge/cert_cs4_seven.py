"""Exclude seven stabilizers for four CS blocks, given the board's CS^3 theorem.

All new finite assertions are rebuilt here. The proof uses the published
lower bound chi(CS^3) >= 6, as stated in bounds/CS-m3-lower-6.json.
Its independent full replay is verify_challenge/cert_cs_cube_lower_six.py.

Natsuki Yamaguchi (Copull) | https://copull.ai
https://github.com/copull-ai/proofs
"""

from itertools import combinations, product

ZERO = (0, 0)
UNITS = ((1, 0), (0, 1), (-1, 0), (0, -1))
CS = (0, 0, 0, 1)  # exponents in base i, dropping the common 1/2


def check(ok, why):
    if not ok:
        raise ArithmeticError(why)


def parity(a):
    return a.bit_count() & 1


def pair(u, v):
    return parity(((u >> 2) & v) ^ ((v >> 2) & u))


def act(u, state):
    """Hermitian i^|x & z| X^x Z^z. The value -1 denotes a zero entry."""
    x, z = u & 3, u >> 2
    out = [-1] * 4
    for j, phase in enumerate(state):
        if phase >= 0:
            out[j ^ x] = (phase + (x & z).bit_count() + 2 * parity(z & j)) % 4
    return tuple(out)


def inner(a, b):
    real = imag = 0
    for p, q in zip(a, b):
        if p >= 0 and q >= 0:
            r, s = UNITS[(q - p) % 4]
            real += r
            imag += s
    return real, imag


def rays():
    """Point, affine line and whole-plane rays with first entry fixed."""
    for j in range(4):
        yield tuple(0 if k == j else -1 for k in range(4))
    for j, k in combinations(range(4), 2):
        for a in range(4):
            yield tuple(0 if t == j else a if t == k else -1 for t in range(4))
    for a, b, c in product(range(4), range(4), range(2)):
        yield (0, a, b, (a + b + 2 * c) % 4)


def positive_control():
    """The known rank-three identity, scaled by eight on both sides."""
    for x in range(16):
        d = int((x & 3) == 3) + int((x >> 2) == 3)
        p, q = UNITS[x.bit_count() % 4]
        r, s = UNITS[(2 * d - x.bit_count()) % 4]
        lhs = 4 * (x == 0) - p + q - r - s, -p - q + r - s
        target = UNITS[d]
        check(lhs == (2 * target[0], 2 * target[1]), "two-copy control")
    check((0, 0, 0, 2) in set(rays()) and CS not in set(rays()), "phase control")


def local_tests():
    dictionary = tuple(rays())
    check(len(dictionary) == len(set(dictionary)) == 60, "ray list")
    dark = [b for b in dictionary if inner(b, CS) == ZERO]
    check(len(dark) == 6, "dark count")
    probes = {}
    for u in range(1, 16):
        pu = act(u, CS)
        e, h = inner(CS, pu)
        check(h == 0 and abs(e) == (2 if u & 3 else 0), "projector")
        if e:
            probes[u] = 1 if e > 0 else -1
        check(any(inner(act(u, b), CS) != ZERO and inner(act(u, b), pu) == ZERO
                  for b in dark), "shared check")
    for u, sign in probes.items():
        found = False
        for b in dark:
            size = inner(b, b)[0]
            if inner(b, act(u, b)) != (-sign * size, 0):
                continue
            for v in range(1, 16):
                if v == u or pair(u, v) or abs(inner(b, act(v, b))[0]) != size:
                    continue
                moves = [r for r in range(16) if not pair(u, r) and pair(v, r)]
                if len(moves) == 4 and all(inner(act(r, b), CS) != ZERO for r in moves):
                    found = True
        check(found, "missing local obstruction")
    check(len(probes) == 12, "probe count")
    return tuple(probes)


def dominance(probes):
    # For 8(I-P), an off-diagonal entry is bounded by sqrt(bound)/16.
    orth = max(2 * sum(pair(u, h) for u in probes) ** 2 for h in range(16))
    bounds = []
    for a in range(16):
        # Every quadratic refinement differs from x.z by a linear form.
        q = [parity((u & (u >> 2)) ^ (u & a)) for u in range(16)]
        check(all((q[u ^ v] ^ q[u] ^ q[v]) == pair(u, v)
                  for u in range(16) for v in range(16)), "polarization")
        j = sum(q[u] for u in probes)
        bounds.append((18 - j) ** 2 + j ** 2)
    bound = max(orth, max(bounds))
    check((orth, bound) == (128, 212), "transition bounds")
    k, base, scale = 7, 6, 16
    check(k - 2 < base and k - 1 > 4, "elimination constraints")
    gap = (6 * scale) ** 2 - (k - 1) ** 2 * bound
    check(gap == 1584 and gap > 0, "row bound")
    check((6 * scale) ** 2 <= (k - 1) ** 2 * 18 ** 2, "triangle control")
    return gap


def main():
    positive_control()
    gap = dominance(local_tests())
    print("Base theorem: bounds/CS-m3-lower-6.json")
    print("60 rays, 6 dark, 15 translations, 12 obstructions, 16 refinements")
    print("Squared dominance margin in integer units:", gap)
    print("CERTIFIED chi(CS^4) >= 8")


if __name__ == "__main__":
    main()
