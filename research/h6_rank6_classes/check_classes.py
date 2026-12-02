"""Two rank-6 decompositions of |H>^6 that no listed symmetry maps to each other.

Run from the repository root:

    uv run --extra challenge python research/h6_rank6_classes/check_classes.py

What it does, in order, every step exact:

1. Runs the board's own `verify_upper` on the file beside this script, so the six
   terms are stabilizer states and their sum is |H>^6 on the nose.
2. Builds a group G of symmetries of the ray of |H>^6, of order 6! * 2^6 * 2 = 92160:
   the permutations of the six copies, a Hadamard on any subset of copies, and complex
   conjugation. It checks that the Hadamard is the only non-identity single-qubit
   Clifford (mod phase) fixing the ray of |H>, and that every generator fixes the
   ray of the target.
3. Tries every element of G on the six terms of the board witness
   `bounds/qubit_H-m6-upper-6.json` and asks whether the image is the term set of
   the file here, as a set of rays. None is. A decomposition into six linearly
   independent terms is fixed by its set of rays, so the two decompositions are
   inequivalent under G.
4. Controls: the board witness pushed through a pseudo-random element of G is found
   equivalent to itself (the search can say yes), and the same witness with one term
   replaced is found inequivalent.

G is not claimed to be the whole stabilizer of |H>^6 in the six-qubit Clifford group;
entangling Cliffords that fix the target are not searched.

Arithmetic: a term is held as an integer vector with entries in {0, 1, i, -1, -i} times
a common scale. The unnormalised Hadamard [[1, 1], [1, -1]] keeps the entries Gaussian
integers of size at most 2^6 in each part, which complex128 holds exactly; every entry
is checked to be an integer after each step. A ray is compared through its support and
the phases of its entries relative to the first nonzero one.
"""
import itertools
import json
import os
import sys

import numpy as np
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "verify_challenge"))
import stabrank_verify as sv  # noqa: E402

M = 6
DIM = 2 ** M
HAD = np.array([[1, 1], [1, -1]], dtype=np.complex128)
CLAIM = ("qubit_H m=6: two rank-6 decompositions inequivalent under copy permutations, "
         "local Hadamards and conjugation (group order 92160)")


def term_vectors(path):
    sub = json.load(open(path))
    out = []
    for t in sub["witness"]["terms"]:
        v = sv.stabilizer_vector(t, 2, M) * sp.sqrt(2 ** int(t["k"]))
        a = np.array([complex(sp.re(x), sp.im(x)) for x in v], dtype=np.complex128)
        assert set(a.tolist()) <= {0, 1, -1, 1j, -1j}
        out.append(a)
    return sub, np.array(out)


def hadamard(vecs, subset):
    """Unnormalised Hadamard on the copies in `subset` (bit c set = copy c)."""
    t = vecs.reshape((-1,) + (2,) * M)
    for c in range(M):
        if subset >> c & 1:
            t = np.moveaxis(np.tensordot(t, HAD, axes=([c + 1], [1])), -1, c + 1)
    t = t.reshape(-1, DIM)
    assert np.array_equal(t, np.round(t))
    return t


def canon(rows):
    """One bytes key per row, equal exactly when two rows are the same ray."""
    nz = rows != 0
    first = nz.argmax(axis=1)
    lead = rows[np.arange(len(rows)), first]
    rel = rows * np.conj(lead)[:, None] / (np.abs(lead) ** 2)[:, None]
    rel = np.round(rel)
    assert np.all(np.isin(rel, [0, 1, -1, 1j, -1j])), "not a stabilizer ray"
    code = (rel.real.astype(np.int8) + 3 * rel.imag.astype(np.int8))
    return [r.tobytes() for r in code]


def index_perms():
    """For each permutation of the copies, the permutation of basis indices."""
    idx = np.arange(DIM).reshape((2,) * M)
    return [np.transpose(idx, p).reshape(-1) for p in itertools.permutations(range(M))]


PERMS = index_perms()


def images(vecs, subset, conj):
    v = np.conj(vecs) if conj else vecs
    return hadamard(v, subset)


def find_equivalence(a, b):
    """The first element of G taking the ray set of `a` to that of `b`, or None."""
    want = set(canon(b))
    assert len(want) == len(b)
    tried = 0
    for conj in (0, 1):
        for subset in range(2 ** M):
            img = images(a, subset, conj)
            # screen on the first term over all 720 permutations at once
            keys0 = canon(np.array([img[0][p] for p in PERMS]))
            for pi, k0 in enumerate(keys0):
                tried += 1
                if k0 not in want:
                    continue
                if set(canon(img[:, PERMS[pi]])) == want:
                    return (conj, subset, pi), tried
    return None, tried


def single_qubit_stabiliser():
    """Single-qubit Cliffords mod phase that fix the ray of |H>."""
    s = np.array([[1, 0], [0, 1j]])
    h = HAD / np.sqrt(2)
    group, frontier = [np.eye(2, dtype=complex)], [np.eye(2, dtype=complex)]

    def key(u):
        i = np.flatnonzero(np.abs(u.reshape(-1)) > 1e-9)[0]
        return tuple(np.round(u.reshape(-1) / (u.reshape(-1)[i] / abs(u.reshape(-1)[i])), 6))

    seen = {key(group[0])}
    while frontier:
        nxt = []
        for u in frontier:
            for g in (h, s):
                w = g @ u
                if key(w) not in seen:
                    seen.add(key(w))
                    group.append(w)
                    nxt.append(w)
        frontier = nxt
    assert len(group) == 24
    hv = np.array([np.cos(np.pi / 8), np.sin(np.pi / 8)])
    fix = [u for u in group if abs(abs(np.vdot(hv, u @ hv)) - 1) < 1e-12]
    return len(fix), sum(1 for u in fix if abs(abs(np.trace(u @ h.conj().T)) - 2) < 1e-9)


def main():
    ours_path = os.path.join(HERE, "qubit_H-m6-rank6-vsplit.json")
    board_path = os.path.join(ROOT, "bounds", "qubit_H-m6-upper-6.json")

    sub, ours = term_vectors(ours_path)
    res = sv.verify_upper(sub)
    print("verify_upper on", os.path.basename(ours_path), "->", res)
    assert res.ok and res.tier == "verified"
    _, board = term_vectors(board_path)

    n_fix, n_had = single_qubit_stabiliser()
    print(f"single-qubit Cliffords mod phase fixing the ray of |H>: {n_fix} (identity and Hadamard)")
    assert n_fix == 2 and n_had == 1

    tgt = np.array([float(sp.N(x, 30)) for x in sv.target_vector("qubit_H", M)])
    tt = tgt.reshape((2,) * M)
    for c in range(M):
        w = np.moveaxis(np.tensordot(tt, HAD / np.sqrt(2), axes=([c], [1])), -1, c)
        assert np.allclose(w, tt, atol=1e-12)
    for p in PERMS:
        assert np.allclose(tgt[p], tgt, atol=1e-12)
    assert np.allclose(np.conj(tgt), tgt)
    print("every generator fixes |H>^6; group order", 720 * 64 * 2)

    for name, v in (("board", board), ("here", ours)):
        assert np.linalg.matrix_rank(v) == 6, name
    print("both term sets are linearly independent (rank 6)")

    # control 1: the search says yes on an image of the board witness
    rng = np.random.default_rng(20261202)
    conj, subset, pi = int(rng.integers(2)), int(rng.integers(64)), int(rng.integers(720))
    moved = images(board, subset, conj)[:, PERMS[pi]][rng.permutation(6)]
    g, _ = find_equivalence(board, moved)
    print("control, board witness against its own image under a random element:",
          "EQUIVALENT" if g else "NOT FOUND")
    assert g is not None

    # control 2: one term replaced by a different stabilizer state
    broken = board.copy()
    broken[0] = ours[0] if canon(ours[:1])[0] not in set(canon(board)) else ours[1]
    g, _ = find_equivalence(board, broken)
    print("control, board witness against itself with one term replaced:",
          "EQUIVALENT" if g else "not equivalent")
    assert g is None

    g, tried = find_equivalence(board, ours)
    print(f"board witness against the file here: {tried} elements tried,",
          "EQUIVALENT via " + str(g) if g else "none maps one term set to the other")
    assert tried == 92160 and g is None
    print(CLAIM)


if __name__ == "__main__":
    main()
