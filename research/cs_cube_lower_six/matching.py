"""Weighted two-copy decompositions and the single-block matching test."""
from fractions import Fraction
from itertools import permutations, product
from math import lcm
import sympy as sp

def rotate(z, phase):
    """Multiply a Gaussian integer by a fourth root of unity."""
    x, y = z
    return ((x, y), (-y, x), (-x, -y), (y, -x))[phase % 4]


def weighted_columns(groups):
    target = tuple(rotate((2, 0), int(x // 4 == 3) + int(x % 4 == 3)) for x in range(16))
    columns = []
    for group in groups:
        triple = []
        for term in group["terms"]:
            a, b, d = term["coefficient_gaussian_rational"]
            assert d > 0 and (2 * a) % d == (2 * b) % d == 0
            coef = (2 * a // d, 2 * b // d)
            triple.append(tuple(rotate(coef, e) if e is not None else (0, 0)
                                for e in term["phase_exponents"]))
        assert len(triple) == 3 and all(len(v) == 16 for v in triple)
        assert tuple((sum(z[0] for z in row), sum(z[1] for z in row))
                     for row in zip(*triple)) == target
        columns.extend(triple)
    assert len(columns) == 48
    return columns, target


def pauli_orbit(v):
    """All X translations, Z signs and global phases, in the fixed coordinate order."""
    return frozenset(tuple(rotate(v[x ^ a], q + 2 * (x & z).bit_count()) for x in range(16))
                     for a, z, q in product(range(16), range(16), range(4)))


def pair_sums(first, second, sign):
    """(1 + sign*i)(u + v), keyed by the 32 integer coordinates."""
    def scale(v):
        return tuple(t for a, b in v for t in (a - sign*b, b + sign*a))

    left, right = [scale(v) for v in first], [scale(v) for v in second]
    return {tuple(x + y for x, y in zip(u, v)) for u in left for v in right}


def difference(u, v):
    return tuple(x - y for x, y in zip(u, v))


def match(groups):
    columns, target = weighted_columns(groups)
    orbits = [pauli_orbit(v) for v in columns]
    assert all(len(orbit) == 64 for orbit in orbits)
    # Inputs are doubled. The target of the four-column identity is 2T.
    goal = tuple(2 * t for z in target for t in z)
    records = []
    for i in range(3):
        left_orbits = [orbits[k] for k in range(3) if k != i]
        left = pair_sums(*left_orbits, -1)
        for j, orbit in enumerate(orbits):
            if orbits[i] != orbit:
                continue
            start = 3 * (j // 3)
            right_orbits = [orbits[k] for k in range(start, start + 3) if k != j]
            right = pair_sums(*right_orbits, +1)
            hits = sum(difference(goal, x) in right for x in left)
            records.append([i, j, len(left), len(right), hits])
    left = pair_sums(orbits[0], orbits[1], -1)
    right = pair_sums(orbits[0], orbits[1], +1)
    planted = tuple(2 * (x + y) for u, v in zip(*columns[:2]) for x, y in zip(u, v))
    assert any(difference(planted, x) in right for x in left)
    return dict(compatible_shared_choices=len(records), hits=sum(row[-1] for row in records),
                records=records, positive_control=True)


def anchor_count(position, anchor):
    return int(position // 4 == anchor // 4) + int(position % 4 == anchor % 4)


def check_full_terms(data):
    target = data["target_phase_exponents"]
    pauli_checks = full_rays = 0
    for triple in data["decompositions"]:
        point, = [t for t in triple["terms"] if t["support_size"] == 1]
        index, = [j for j, e in enumerate(point["phase_exponents"]) if e is not None]
        anchor = [anchor_count(x, index) for x in range(16)]
        signs = []
        for term in (t for t in triple["terms"] if t["support_size"] == 16):
            ray = term["phase_exponents"]
            real, imag, denom = term["coefficient_gaussian_rational"]
            assert denom == 2 and abs(real) == abs(imag) == 1
            matches = []
            for sign in (1, -1):
                residuals = {(r - t - sign*d) % 4 for r, t, d in zip(ray, target, anchor)}
                if len(residuals) == 1:
                    matches.append(sign)
            selected, = matches
            signs.append(selected)
            for translation, z in product(range(16), repeat=2):
                diff = []
                for x in range(16):
                    y = x ^ translation
                    diff.append((ray[y] - ray[x] + 2*(y & z).bit_count()) % 4)
                character = sum(1 << j for j in range(4) if (diff[1 << j] - diff[0]) % 4 == 2)
                predicted = [(diff[0] + 2*(x & character).bit_count()) % 4 for x in range(16)]
                assert diff == predicted
                pauli_checks += 1
            full_rays += 1
        assert sorted(signs) == [-1, 1]
    return full_rays, pauli_checks


def check_fourth_root_obstruction():
    # As a parity obstruction, four fourth roots can sum to 2 only with
    # zero or two pure imaginary summands. Apply it to all ordered anchors.
    surviving = excluded = 0
    for a, b in product(range(16), repeat=2):
        for types in product((0, 1), repeat=4):
            imaginary = []
            for x in range(16):
                ka = anchor_count(x, a) % 2
                kb = anchor_count(x, b) % 2
                imaginary.append(sum(p ^ h for p, h in zip(types, (ka, ka, kb, kb))))
            if any(n not in (0, 2) for n in imaginary):
                excluded += 1
            else:
                assert set(imaginary) == {2} and 0 in types
                surviving += 1
    # In a surviving case a real-epsilon term would have to equal +1 on
    # every one of its ten real positions. Try each sign and each character.
    maximum = 0
    for a, char, sigma, eps in product(range(16), range(16), (-1, 1), (0, 2)):
        angles = [(eps + 2*(x & char).bit_count() + sigma*anchor_count(x, a)) % 4
                  for x in range(16)]
        assert sum(e % 2 == 0 for e in angles) == 10
        maximum = max(maximum, angles.count(0))
    assert maximum < 10
    return excluded, surviving, maximum


def local_xi_orbit():
    # Compute the oriented orbit of XI under eq. (7), retaining the sign.
    v = (0, 0, 0, 1)
    orbit = set()
    for pi in permutations(range(4)):
        inverse = {out: j for j, out in enumerate(pi)}
        images = []
        for x in range(4):
            flipped = pi[x] ^ 2
            y = inverse[flipped]
            images.append((y, (v[pi[x]] - v[x] + v[y] - v[flipped]) % 4))
        matches = []
        for a, z, sign in product(range(4), range(4), (0, 2)):
            phase = (a & z).bit_count() + sign
            pauli = [(x ^ a, (phase + 2*(x & z).bit_count()) % 4) for x in range(4)]
            if images == pauli:
                matches.append((a, z, sign))
        match, = matches
        orbit.add(match)
    return orbit


def require(ok, explanation):
    if not ok:
        raise ValueError(explanation)


def check_table_transport(groups):
    local = (1, 1, 1, 1j)
    t = [a*b for a in local for b in local]
    rays, weighted = set(), set()
    roots = (1, 1j, -1, -1j)
    def key(line):
        return tuple((int(v.real), int(v.imag)) for v in line)
    for entry in groups:
        terms = []
        for term in entry["terms"]:
            a, b, d = term["coefficient_gaussian_rational"]
            vec = [0 if e is None else roots[e] for e in term["phase_exponents"]]
            n = sum(bool(x) for x in vec)
            require(n in (1,16), "Unexpected two-copy support")
            sq = Fraction(a*a+b*b,d*d)
            require(sq == (4 if n==1 else Fraction(1,2)), "Incorrect coefficient norm")
            require(d in (1,2), "Expected integral coordinates after scaling by two")
            if n == 16:
                rays.add(tuple(vec))
            terms.append(key([v*(a+1j*b)*(2//d) for v in vec]))
        weighted.add(tuple(sorted(terms)))
    require(len(rays)==32 and len(weighted)==16, "Two-copy optimal rays")
    for v in rays:
        for x,z in product(range(16),repeat=2):
            shifted = [v[i^x]*(-1)**((i&z).bit_count()) for i in range(16)]
            normal = tuple(h*shifted[0].conjugate() for h in shifted)
            require(normal==v or normal not in rays, "A Pauli identifies distinct optimal full rays")
    source = next(iter(weighted))
    transported = set()
    for p,q in product(permutations(range(4)),repeat=2):
        perm = [4*p[j//4]+q[j%4] for j in range(16)]
        triple = []
        for line in source:
            image = [0]*16
            for j,dest in enumerate(perm):
                image[dest] = complex(*line[j])*t[dest]*t[j].conjugate()
            triple.append(key(image))
        transported.add(tuple(sorted(triple)))
    require(transported==weighted, "The weighted local target symmetries fail to cover the deck")
    print("Two-copy optimal triples: all 16 weighted transports and 32 full-ray Pauli orbits checked.",flush=True)


def recover_deck(listing):
    """Solve each of the 16 independently enumerated triples over Q(i)."""
    phases = [int(x // 4 == 3) + int(x % 4 == 3) for x in range(16)]
    target = sp.Matrix([sp.I**q for q in phases])
    groups = []
    for row in listing.read_text().splitlines():
        if not row.startswith("triple "):
            continue
        codes = list(map(int, row.split()[1:]))
        exponents = [[(code >> (3*j)) & 7 for j in reversed(range(16))] for code in codes]
        matrix = sp.Matrix([[0 if exp[j] == 4 else sp.I**exp[j] for exp in exponents] for j in range(16)])
        solution, free = matrix.gauss_jordan_solve(target)
        assert not free.rows and (matrix*solution - target).applyfunc(sp.expand) == sp.zeros(16, 1)
        terms = []
        for code, exp, coefficient in zip(codes, exponents, solution):
            assert all(x <= 4 for x in exp)
            r, i = sp.expand(coefficient).as_real_imag()
            d = lcm(int(r.q), int(i.q))
            terms.append(dict(ray_code_base8_integer=code, support_size=sum(x != 4 for x in exp),
                              phase_exponents=[None if x == 4 else x for x in exp],
                              coefficient_gaussian_rational=[int(d*r), int(d*i), d]))
        groups.append({"terms":terms})
    assert len(groups) == 16
    check_table_transport(groups)
    assert check_full_terms({"target_phase_exponents":phases, "decompositions":groups}) == (32, 8192)
    assert check_fourth_root_obstruction() == (3040, 1056, 9)
    orbit = local_xi_orbit()
    assert len(orbit) == len({(x, z) for x, z, sign in orbit}) == 12
    return groups
