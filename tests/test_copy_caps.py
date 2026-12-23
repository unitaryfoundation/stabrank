"""The largest number of copies the board accepts, orbit by orbit."""
import json
import os
import sys

import pytest

jsonschema = pytest.importorskip("jsonschema")
pytest.importorskip("sympy")
pytest.importorskip("latex2mathml")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "verify_challenge"))
sys.path.insert(0, os.path.join(ROOT, "site_challenge"))

import build as site  # noqa: E402
from stabrank_verify import ORBIT_P  # noqa: E402
from validate_bounds import SCHEMA, tier_requirements  # noqa: E402

CAPS = {
    "qubit_H": 12, "qubit_T": 12, "qubit_sqrtT": 12, "cat": 12,
    "S": 10, "N": 10, "H3": 10, "T3": 10,
    "T5": 5, "CS": 4, "CCZ": 3,
}


def _errors(orbit, m):
    sub = {"schema_version": "0.1", "orbit": orbit, "m": m, "direction": "upper",
           "rank": 100, "provenance": {"author": "test", "date": "2026-12-23"}}
    with open(SCHEMA, encoding="utf-8") as f:
        schema = json.load(f)
    found = [e.message for e in jsonschema.Draft202012Validator(schema).iter_errors(sub)]
    return found + tier_requirements(sub)[0]


def test_every_orbit_has_a_cap():
    assert set(CAPS) == set(ORBIT_P)


@pytest.mark.parametrize("orbit", CAPS)
def test_the_cap_is_the_last_cell_accepted(orbit):
    assert _errors(orbit, CAPS[orbit]) == []
    assert _errors(orbit, CAPS[orbit] + 1)
    assert site.copy_cap(orbit) == CAPS[orbit]


def test_the_site_names_no_target_past_the_cap():
    # CCZ stops at m = 3, where the best rank below 2^3 is already excluded,
    # and rank 15 at m = 4 is a cell the validator refuses.
    low = {("CCZ", m, "lower"): {"sub": {"rank": 2 ** m}} for m in (2, 3)}
    assert site.next_target("CCZ", site.BASELINE["CCZ"][0], low) == site.NO_TARGET
