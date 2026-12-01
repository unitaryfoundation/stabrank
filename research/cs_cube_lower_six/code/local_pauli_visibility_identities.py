"""Finite checks of the identities used in the analytic XI visibility proof."""

import json
from itertools import permutations, product
from pathlib import Path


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


def main():
    deck = Path(__file__).resolve().parents[1] / "out" / "double_triples_full.json"
    data = json.loads(deck.read_text())
    full_rays, pauli_checks = check_full_terms(data)
    excluded, surviving, maximum = check_fourth_root_obstruction()
    orbit = local_xi_orbit()
    result = {
        "two_copy_triples": len(data["decompositions"]),
        "full_rays_with_verified_anchor_formula": full_rays,
        "four_qubit_Pauli_ray_quotients_checked": pauli_checks,
        "anchor_phase_parities_excluded_by_imaginary_count": excluded,
        "anchor_phase_parities_requiring_the_ten_plus_ones": surviving,
        "maximum_plus_ones_on_those_ten_cells": maximum,
        "signed_local_XI_orbit_size": len(orbit),
        "distinct_unsigned_axes_in_orbit": len({(a, z) for a, z, _ in orbit}),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
