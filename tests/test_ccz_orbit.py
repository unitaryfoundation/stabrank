"""Tests for the three-qubit CCZ magic-state orbit."""

from __future__ import annotations

import json
import os
import sys

import pytest

jsonschema = pytest.importorskip("jsonschema")
pytest.importorskip("latex2mathml")
sp = pytest.importorskip("sympy")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "verify_challenge"))
sys.path.insert(0, os.path.join(ROOT, "site_challenge"))

import build as site  # noqa: E402
from stabrank_verify import (  # noqa: E402
    ORBIT_LABEL,
    ORBIT_P,
    ORBIT_WIDTH,
    orbit_qudits,
    orbit_state,
    target_vector,
    verify,
)
from validate_bounds import SCHEMA, tier_requirements  # noqa: E402


def test_ccz_state_and_width():
    v = orbit_state("CCZ")
    assert v.shape == (8, 1)
    assert ORBIT_P["CCZ"] == 2
    assert ORBIT_WIDTH["CCZ"] == 3
    assert ORBIT_LABEL["CCZ"] == "CCZ"
    assert orbit_qudits("CCZ", 1) == 3
    assert orbit_qudits("CCZ", 2) == 6
    assert orbit_qudits("CCZ", 3) == 9
    assert target_vector("CCZ", 2).shape == (64, 1)
    assert sp.simplify((v.H * v)[0] - 1) == 0
    assert all(v[i] == 1 / (2 * sp.sqrt(2)) for i in range(7))
    assert v[7] == -1 / (2 * sp.sqrt(2))


def test_ccz_single_copy_witness_verifies_symbolically():
    # |CCZ> = |+++> - 2^(-1/2) |111>
    sub = {
        "schema_version": "0.1",
        "orbit": "CCZ",
        "m": 1,
        "direction": "upper",
        "rank": 2,
        "witness": {
            "terms": [
                {
                    "k": 3,
                    "x0": [0, 0, 0],
                    "W": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                    "Q": [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
                    "l": [0, 0, 0],
                },
                {"k": 0, "x0": [1, 1, 1], "W": [], "Q": [], "l": []},
            ],
            "coeffs": ["1", "-1/sqrt(2)"],
        },
        "provenance": {"author": "test", "date": "2026-12-17"},
    }
    schema = json.load(open(SCHEMA))
    assert "CCZ" in schema["properties"]["orbit"]["enum"]
    assert not list(jsonschema.Draft202012Validator(schema).iter_errors(sub))
    assert tier_requirements(sub)[0] == []
    r = verify(sub)
    assert r.ok and r.tier == "verified" and "symbolically" in r.detail


def test_ccz_m_cap():
    sub = {
        "schema_version": "0.1",
        "orbit": "CCZ",
        "m": 3,
        "direction": "upper",
        "rank": 8,
        "provenance": {"author": "test", "date": "2026-12-17"},
    }
    assert tier_requirements(sub)[0] == []
    sub["m"] = 4
    errors, _ = tier_requirements(sub)
    assert any("m <= 3" in e for e in errors)


def test_ccz_site_constants():
    assert "CCZ" in site.ORBIT_ORDER
    assert "CCZ" in site.UNPUBLISHED
    assert site.SYSTEM["CCZ"] == "three-qubit"
    assert site.BASELINE["CCZ"][0] == 1.0
    for table in (
        site.BASELINE,
        site.SYSTEM,
        site.ORBIT_TEX,
        site.BASE_TEX,
        site.ORBIT_DEF,
        site.COLOR,
        site.ORB_TEX_NAME,
    ):
        assert "CCZ" in table


def test_serial_join():
    assert site._serial_join([]) == ""
    assert site._serial_join(["T₅"]) == "T₅"
    assert site._serial_join(["CS", "T₅"]) == "CS and T₅"
    assert site._serial_join(["CS", "CCZ", "T₅"]) == "CS, CCZ, and T₅"
    unpub = [site.ORBIT_LABEL[ob] for ob in site.ORBIT_ORDER if ob in site.UNPUBLISHED]
    assert ", and " in site._serial_join(unpub)


def test_ccz_local_clifford_group_raises():
    import rank_exclusion

    with pytest.raises(ValueError, match="three-qubit Clifford group"):
        rank_exclusion.local_clifford_group("CCZ")
