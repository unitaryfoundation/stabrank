"""Exact lift when two of five terms meet all four outcomes of a copy."""
from functools import lru_cache
from itertools import combinations, permutations, product
import json
from tight_fibres import input_rays, is_stabilizer, rotate

# Balanced base 64 stores 32 small signed Gaussian coordinates without carries.
POWERS = tuple(64**i for i in range(32))
RAYS = input_rays()
ZERO = (0, 0)


def pack(v):
    return sum(a * POWERS[2*x] + b * POWERS[2*x+1] for x, (a, b) in enumerate(v))


def unpack(v):
    digits = []
    for _ in POWERS:
        d = (v + 32) % 64 - 32
        digits.append(d)
        v = (v-d) // 64
    assert v == 0
    return tuple(zip(digits[::2], digits[1::2]))


def paulis(v):
    for a, b in product(range(16), repeat=2):
        im = tuple(rotate(v[x ^ a], 2*((x ^ a) & b).bit_count()) for x in range(16))
        for h in range(4):
            yield pack(tuple(rotate(z, h) for z in im))


def weighted_ray(entry):
    common, phases = entry
    return tuple(rotate(common, p) if p >= 0 else ZERO for p in phases)


RAW = tuple(weighted_ray(r) for r in RAYS)
ORBITS = tuple(frozenset(paulis(v)) for v in RAW)
assert all(len(o) == 64 for o in ORBITS)
TARGET = sum(map(pack, RAW[:3]))
TARGET_I = pack(tuple(rotate(z, 1) for z in unpack(TARGET)))
hidden_classes = {}


@lru_cache(maxsize=400000)
def stabilizer_class(code):
    if not code:
        return None
    if code in hidden_classes:
        return hidden_classes[code]
    v = unpack(code)
    lead = next(z for z in v if z != ZERO)
    units = {rotate(lead, h): h for h in range(4)}
    units[ZERO] = -1
    if any(z not in units for z in v) or not is_stabilizer(tuple(units[z] for z in v)):
        return None
    orbit = set(paulis(v))
    assert len(orbit) == 64
    label = min(orbit)
    hidden_classes.update((other, label) for other in orbit)
    return label


@lru_cache(maxsize=None)
def possible_hidden(residual, endpoint):
    labels = {stabilizer_class(residual-x) for x in ORBITS[endpoint]}
    labels.discard(None)
    return labels


def pairings():
    # Set the tight fibres to 0,1 and transport the first optimal triple to 0.
    for g in range(16):
        row = range(3*g, 3*g+3)
        for a, b in combinations(range(3), 2):
            for j, k in permutations(row, 2):
                if ORBITS[a] == ORBITS[j] and ORBITS[b] == ORBITS[k]:
                    yield a, b, j, k


def search(last_target):
    hits = trials = paired_trials = 0
    for a, b, j, k in pairings():
        # Verified for the full input list. The two common terms have identical
        # weighted slices at 0 and 1, so at 3 each is ± its slice at 2.
        assert (a, b) == (j, k)
        left = next(iter(set(range(3)) - {a, b}))
        right = left
        for p, q in product(ORBITS[a], ORBITS[b]):
            first = possible_hidden(TARGET-p-q, left)
            for sp, sq in product((-1, 1), repeat=2):
                trials += 1
                if first:
                    second = possible_hidden(last_target-sp*p-sq*q, right)
                    paired_trials += bool(second)
                    hits += bool(first & second)
    return dict(placements=trials, individual_fibres_both_pass=paired_trials,
                compatible_placements=hits)


if __name__ == "__main__":
    # Check the transitive gauge on weighted triples by all 16 translations.
    def transport(v, mask):
        weight = lambda x: int(x % 4 == 3) + int(x // 4 == 3)
        return pack(tuple(rotate(v[x ^ mask], weight(x)-weight(x ^ mask)) for x in range(16)))
    triples = {frozenset(map(pack, RAW[j:j+3])) for j in range(0,48,3)}
    assert {frozenset(transport(v, m) for v in RAW[:3]) for m in range(16)} == triples
    control = search(TARGET)
    result = search(TARGET_I)
    assert control['compatible_placements'] > 0
    print(json.dumps(dict(pairings=list(pairings()), stabilizer_factor_control=control,
                          controlled_S_factor=result), indent=2))
