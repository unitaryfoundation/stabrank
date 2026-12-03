"""Independent exact checks of recovery of CS^3 after Pauli postselection.

Two-qubit Paulis P(x,z) = i^(x dot z) X^x Z^z (the dot is an integer here).
A nonzero entry of a ray is an exponent modulo four. -1 is a zero entry.
All inner-product and group calculations use integers. Run from any directory.
"""

from collections import Counter
from itertools import combinations, product
import json
from pathlib import Path


CS = (0, 0, 0, 1)


def phase_action(pauli, ray):
    shift, sign = divmod(pauli, 4)
    y_phase = (shift & sign).bit_count()
    result = []
    for destination in range(4):
        source = destination ^ shift
        if ray[source] < 0:
            result.append(-1)
        else:
            result.append((ray[source] + y_phase + 2 * (source & sign).bit_count()) % 4)
    return tuple(result)


def canonical(ray):
    first = next((e for e in ray if e >= 0), None)
    if first is None:
        return None
    return tuple((e - first) % 4 if e >= 0 else -1 for e in ray)


def overlap(bra, ket):
    counts = [0] * 4
    for a, b in zip(bra, ket):
        if a >= 0 and b >= 0:
            counts[(b - a) % 4] += 1
    return counts[0] - counts[2], counts[1] - counts[3]


def stabilizer_rays():
    # Every two-qubit stabilizer ray has affine support and fourth-root
    # relative phases. Superset enumeration plus the full Pauli eigen-test
    # checks candidates without reusing an upstream dictionary.
    rays = []
    for v in product(range(-1, 4), repeat=4):
        if canonical(v) == v and sum(canonical(phase_action(p, v)) == v for p in range(16)) == 4:
            rays.append(v)
    assert len(rays) == 60
    return rays


def add_generator(space, generator):
    return space | {u ^ generator for u in space}


def subspaces(n, vectors, commuting=None):
    spaces = {frozenset([0])}
    for dimension in range(n):
        spaces = {
            frozenset(add_generator(space, v))
            for space in spaces for v in vectors if v not in space
            and (commuting is None or all(commuting(u, v) for u in space))
        }
    return sorted(spaces, key=lambda s: tuple(sorted(s)))


def symplectic(u, v):
    return (((u >> 2) & (v & 3)).bit_count() + ((v >> 2) & (u & 3)).bit_count()) % 2


def multiplication_phase(u, v):
    ux, uz = divmod(u, 4)
    vx, vz = divmod(v, 4)
    return ((ux & uz).bit_count() + (vx & vz).bit_count() +
            2 * (uz & vx).bit_count() - ((ux ^ vx) & (uz ^ vz)).bit_count()) % 4


def analyser(target, rays):
    witnesses = {p: [] for p in range(16)}
    zero_sets = []
    for bra in rays:
        if overlap(bra, target) == (0, 0):
            continue
        zero = frozenset(p for p in range(1, 16) if overlap(bra, phase_action(p, target)) == (0, 0))
        zero_sets.append(zero)
        for p in zero:
            witnesses[p].append(bra)
    return witnesses, zero_sets


def readout_flags(rays):
    # If A=a x R and B=b x R commute and both selected signs must kill
    # summands, AB is local. For fixed local signed h and remaining test a,
    # a flag here suffices: a single stabilizer postselection returns CS^3.
    flags = {}
    for h in range(1, 16):
        for sign in (1, -1):
            for a in range(1, 16):
                if a == h or symplectic(a, h):
                    continue
                for v in rays:
                    if phase_action(h, v) != tuple((e + (sign < 0) * 2) % 4 if e >= 0 else -1 for e in v):
                        continue
                    if overlap(v, CS) != (0, 0) and overlap(v, phase_action(a, CS)) == (0, 0):
                        flags[h, sign, a] = v
                        break
    return flags


def classify_relations(flags):
    # A pair of 8-qubit stabilizer Lagrangians induces a 4-dimensional
    # Lagrangian relation M={(a,b): (a,r) in S, (b,r) in T for some r}.
    # The superoperator on a local matrix C is C -> P_a C P_b. The second
    # factor multiplies in reverse order. Enumerate every compatible set of
    # signs, even if a particular relation cannot occur in the target problem.
    def commutes(x, y):
        a, b = divmod(x, 16)
        c, d = divmod(y, 16)
        return symplectic(a, c) == symplectic(b, d)

    lagrangians = subspaces(4, range(1, 256), commutes)
    assert len(lagrangians) == 2295
    histogram = Counter()
    bad_examples = {}
    for space in lagrangians:
        basis = []
        span = {0}
        for x in sorted(space):
            if x not in span:
                basis.append(x)
                span = add_generator(span, x)
        cases = []
        for signs in product((1, -1), repeat=4):
            table = {0: 1}
            for generator, signed in zip(basis, signs):
                c, d = divmod(generator, 16)
                for x, eigen in list(table.items()):
                    a, b = divmod(x, 16)
                    phase = (multiplication_phase(a, c) + multiplication_phase(d, b)) % 4
                    assert phase in (0, 2)
                    table[x ^ generator] = (1 - phase) * signed * eigen
            hits = 0
            trace_possible = True
            for x, eigen in table.items():
                a, b = divmod(x, 16)
                if a == b and eigen < 0:
                    trace_possible = False
                if a and b and a != b and not symplectic(a, b):
                    sign_h = eigen * (1 - multiplication_phase(a, b))
                    hits += (a ^ b, sign_h, a) in flags
            ea = sum(1 for x in space if (x & 15) == 0).bit_length() - 1
            key = f"local_kernel={ea},trace_possible={trace_possible}"
            histogram[key, hits] += 1
            if hits == 0 and key not in bad_examples:
                bad_examples[key] = {"basis": basis, "signs": signs}
            cases.append(hits)
    return {
        "relations": len(lagrangians),
        "signed_cases": sum(histogram.values()),
        "counts_by_qualification": {
            key: dict(sorted((hits, n) for (label, hits), n in histogram.items() if label == key))
            for key in sorted({label for label, _ in histogram})
        },
        "zero_examples": bad_examples,
    }


def main():
    rays = stabilizer_rays()
    witnesses, zeros = analyser(CS, rays)
    assert not witnesses[0] and all(witnesses[p] for p in range(1, 16))
    assert [p for p in range(16) if canonical(phase_action(p, CS)) == CS] == [0]
    # A stabilizer input cannot be distinguished from its signed stabilizers.
    plane = (0, -1, -1, -1)
    opposite, _ = analyser(plane, rays)
    assert [p for p in range(16) if not opposite[p]] == [0, 1, 2, 3]
    flags = readout_flags(rays)
    good = {}
    for d in (1, 2, 3, 4):
        spaces = subspaces(d, range(1, 16))
        good[d] = sum(any(space - {0} <= z for z in zeros) for space in spaces)
    assert good == {1: 15, 2: 0, 3: 0, 4: 0}
    result = {
        "scope": "internal Codex independent finite checks; the input chi(CS^3)>=6 is external to this script",
        "arithmetic": "integer phase exponents and Gaussian inner products",
        "two_qubit_stabilizer_rays": len(rays),
        "nonorthogonal_stabilizer_bras": len(zeros),
        "single_witness_counts": {p: len(w) for p, w in witnesses.items()},
        "single_witnesses": {p: {"bra_ket": w[0], "kept_overlap": overlap(w[0], CS),
                                  "killed_overlap": overlap(w[0], phase_action(p, CS))}
                             for p, w in witnesses.items() if w},
        "identity_control": not witnesses[0],
        "basis_state_indistinguishable": [p for p in range(16) if not opposite[p]],
        "termwise_local_separation_spaces": good,
        "two_kill_flags": len(flags),
        "two_kill_induced_signed_relations": classify_relations(flags),
    }
    output = Path(__file__).resolve().parents[1] / "out" / "review-projection.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("single_witnesses",)}, indent=2))


if __name__ == "__main__":
    main()
