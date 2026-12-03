"""Exact two-qubit tables used in the local Clifford symmetry obstruction."""
from collections import Counter
from itertools import permutations
import json
from pathlib import Path

from product_lines import rays

ROOTS = (1, 1j, -1, -1j)
TARGET = (1, 1, 1, 1j)


def same_ray(u, v):
    a = next((i for i, z in enumerate(u) if z), None)
    return a is not None and bool(v[a]) and all(u[i]*v[a] == v[i]*u[a] for i in range(4))


def pauli(v, x, z, sign):
    c = sign*ROOTS[(x & z).bit_count()]
    return tuple(c*(-1)**((z & (i ^ x)).bit_count())*v[i ^ x] for i in range(4))


def symmetry(v, pi):
    result = [0]*4
    for i, j in enumerate(pi):
        result[j] = TARGET[j]*TARGET[i].conjugate()*v[i]
    return tuple(result)


def cycle_type(pi):
    seen, sizes = set(), []
    for i in range(4):
        if i not in seen:
            j, n = i, 0
            while j not in seen:
                seen.add(j)
                n += 1
                j = pi[j]
            sizes.append(n)
    return tuple(sorted(sizes))


if __name__ == "__main__":
    local = rays()
    forbidden = set()
    labels = [(x, z, s) for x in range(4) for z in range(4) if x or z for s in (1, -1)]
    for x, z, s in labels:
        rotated = pauli(TARGET, x, z, s)
        branch = tuple(v-u for v, u in zip(TARGET, rotated))
        if any(same_ray(branch, a) for a in local):
            forbidden.add((x, z, s))
    incidence = Counter(sum(pauli(a, *h) == a for h in forbidden) for a in local)
    if len(forbidden) != 18 or not min(incidence):
        raise ValueError("shared pure local factor control")
    records = Counter()
    for pi in permutations(range(4)):
        kind = cycle_type(pi)
        fixed = [a for a in local if symmetry(a, pi) == a]
        moved = sum(not same_ray(a, symmetry(a, pi)) for a in local)
        if kind == (2, 2):
            if len(fixed) != 2 or any(sum(bool(z) for z in a) != 2 for a in fixed):
                raise ValueError("local translation eigenrays")
            if any(a*b for a, b in zip(*fixed)):
                raise ValueError("local eigenray cosets intersect")
        if kind == (1, 3) and len(fixed) > 3:
            raise ValueError("three-cycle eigenray count")
        records[str((kind, len(fixed), moved))] += 1
    out = {"arithmetic": "Gaussian integer entries of modulus at most 2; exact products and sums",
           "local_signed_labels": len(labels), "forbidden_as_shared_in_eight": sorted(forbidden),
           "local_rays_by_number_of_forbidden_stabilizers": dict(sorted(incidence.items())),
           "permutations_by_cycle_type_fixed_positive_rays_projectively_moved_rays": dict(records)}
    path = Path(__file__).resolve().parents[1]/"out/local-symmetry.json"
    path.write_text(json.dumps(out, indent=2)+"\n")
    print(incidence, records)
