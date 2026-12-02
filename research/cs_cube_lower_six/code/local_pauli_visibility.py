"""Exact weighted matching for the single-copy X outcome (proof note, equation 1)."""
from itertools import product
import json
from pathlib import Path


def rotate(z, phase):
    """Multiply a Gaussian integer by a fourth root of unity."""
    x, y = z
    return ((x, y), (-y, x), (-x, -y), (y, -x))[phase % 4]


def weighted_columns():
    path = Path(__file__).resolve().parents[1] / "out" / "double_triples_full.json"
    groups = json.loads(path.read_text())["decompositions"]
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


def main():
    columns, target = weighted_columns()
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
    print(json.dumps(dict(compatible_shared_choices=len(records), hits=sum(row[-1] for row in records),
                          records=records, positive_control=True), indent=2))


if __name__ == "__main__":
    main()
