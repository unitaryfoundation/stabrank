"""Witness checks (classes 5, 28) and symmetry orbit reduction (classes 1, 6, 20)."""
from __future__ import annotations

from fractions import Fraction
from functools import cache
from pathlib import Path

from ccz_classes import dot, image, imgs, sym_rows


def _solve_exact(cols, target):
    m = len(cols)
    rows = [list(map(Fraction, row)) for row in zip(*cols, target)]
    for j in range(m):
        k = next((k for k in range(j, len(rows)) if rows[k][j]), None)
        if k is None:
            return None
        rows[j], rows[k] = rows[k], rows[j]
        rows[j] = [v / rows[j][j] for v in rows[j]]
        for k, r in enumerate(rows):
            if k != j and r[j]:
                rows[k] = [x - r[j] * y for x, y in zip(r, rows[j])]
    if any(r[-1] for r in rows[m:]):
        return None
    return [r[-1] for r in rows[:m]]


def f_cube(x: int) -> int:
    return (-1) ** sum(((x >> i) & 7) == 0 for i in (0, 3, 6))


def _pauli_act(x: int, z: int, s: int):
    assert not (x & z).bit_count() % 2
    return lambda w: [(-1) ** (s + (i & z).bit_count()) * w[i ^ x] for i in range(len(w))]


def projected_target(u: int, v: int, s: int, t: int):
    z = [f_cube(i) for i in range(512)]

    def step(a, r):
        return [x - y for x, y in zip(a, r(a))]

    return step(step(z, _pauli_act(73, u, s)), _pauli_act(146, v, t))[::4]


def frommask(u: int, v: int):
    return projected_target(u & 511, v & 511, u >> 9, v >> 9)


def read_span_rays(path: Path):
    return [
        [{".": 0, "+": 1, "-": -1}[e] for e in ln.split()[-1]]
        for ln in path.read_text().splitlines()
        if ln.startswith("index ")
    ]


def check_real_ray(x):
    pts = [i for i, z in enumerate(x) if z]
    assert pts
    mag = abs(x[pts[0]])
    assert all(abs(x[i]) == mag for i in pts)
    t = pts[0]
    vals = [t]
    for i in pts:
        if i not in vals:
            vals = vals + [z ^ t ^ i for z in vals]
    assert sorted(vals) == pts
    bits = [int(x[i] < 0) for i in vals]
    for j in range(len(pts).bit_length() - 1):
        for k in range(len(bits)):
            if (k >> j) & 1:
                bits[k] ^= bits[k ^ (1 << j)]
    assert all(i.bit_count() <= 2 or not z for i, z in enumerate(bits))


def prepare_class28_input(all28_path: Path, test28_path: Path):
    """Verify class 28 unique 5-column span and write test28.in."""
    a = read_span_rays(all28_path)
    assert len(a) == 5
    t = projected_target(200, 194, 0, 0)
    for r in a:
        check_real_ray(r)
    c = _solve_exact(a, t)
    assert c == [-1, -1, -1, -1, -8]
    assert all(sum(c[j] * a[j][k] for j in range(5)) == t[k] for k in range(128))
    with test28_path.open("w") as out:
        for r in reversed(a[:4]):
            assert all(r)
            print(*[-v for v in r], file=out)
        for i, j in ((0, 1), (1, 0), (1, 1), (0, 0)):
            print(*projected_target(200, 194, i, j), file=out)


def prepare_class5_input(all5_path: Path, test5_path: Path):
    """Verify class 5 unique 5-column span and write test5.in."""
    a = read_span_rays(all5_path)
    assert len(a) == 5
    assert _solve_exact(a, projected_target(0, 72, 0, 1)) == [-2, -2, -1, -1, -8]
    for x in a:
        check_real_ray(x)
    assert [sum(z != 0 for z in x) for x in a] == [32, 32, 128, 128, 1]

    def translates(x):
        seen = set()
        for h in range(128):
            v = [x[j ^ h] for j in range(128)]
            support = tuple(i for i, t in enumerate(v) if t)
            if support in seen:
                continue
            seen.add(support)
            variants = sorted(
                {
                    tuple(y * (-1) ** ((i & z).bit_count() + s) for i, y in enumerate(v))
                    for z in range(128)
                    for s in range(2)
                }
            )
            assert len(variants) == 2 * len(support)
            yield variants

    with test5_path.open("w") as out:
        for x in a[:4]:
            for sub in translates(x):
                for r in sub:
                    print(*r, file=out)
        for i, j in ((0, 0), (1, 1), (1, 0), (0, 1)):
            print(*projected_target(0, 72, i, j), file=out)


# --- Symmetry orbit reduction (from orbits.py) ---
@cache
def _img_lookup():
    return {tuple(image(g, r) for r in range(64)): g for g in imgs()}


def _reconstruct_idx(y, w: int, u: int, v: int) -> int:
    coeff = 1
    for x, z in ((73, u), (146, v)):
        if w & x & 3:
            w ^= x
            coeff *= (-1) ** (1 + (z >> 9) + dot(w, z))
    assert not (w & 3)
    return coeff * y[w >> 2]


@cache
def target_action(u: int, v: int):
    table = []
    target = frommask(u, v)
    lu = _img_lookup()
    for h, ops in sym_rows(u, v):
        pi = [lu[x[2]] for x in ops]
        inv = [[g.index(i) for i in range(8)] for g in pi]
        values = []
        for i in range(128):
            out = i << 2
            j = sum(inv[k][(out >> (3 * k)) & 7] << (3 * h[k]) for k in range(3))
            l = _reconstruct_idx(range(1, 129), j, u, v) * f_cube(j) * f_cube(out)
            values.append((abs(l) - 1, 1 if l > 0 else -1))
        assert sorted(t for t, _ in values) == list(range(128))
        assert [target[j] * z for j, z in values] == target
        table.append(tuple(values))
    return tuple(table)


def parse_frame_line(line: str):
    vals = line.split()[2:]
    assert len(vals) == 10
    return tuple(
        sorted(
            tuple((1 if a == "+" else -1 if a == "-" else 0) * int(c) for a in r)
            for c, r in zip(vals[::2], vals[1::2])
        )
    )


def render_frame(terms) -> str:
    out = []
    for a in terms:
        c = next(x for x in a if x)
        out.extend([str(c), "".join("." if not v else "+" if v == c else "-" for v in a)])
    return " ".join(out)


def reduce_orbits(classes, cid: int, lifts_path: Path, orbits_path: Path):
    """Verify all 5-term lifts in class cid and reduce them to canonical orbit representatives."""
    _, u, v, _ = classes[cid]
    target = frommask(u, v)
    raw = [
        parse_frame_line(ln)
        for ln in lifts_path.read_text().splitlines()
        if ln.startswith("solution ")
    ]
    seen = set()
    names = []
    act = target_action(u, v)
    for frame in raw:
        for x in frame:
            check_real_ray(x)
        assert [sum(x) for x in zip(*frame)] == target
        if frame in seen:
            continue
        orbit = {tuple(sorted(tuple(a[j] * s for j, s in g) for a in frame)) for g in act}
        assert frame in orbit and not (seen & orbit)
        seen |= orbit
        names.append(f"orbit {len(names)} {render_frame(frame)}")
    orbits_path.write_text("".join(ln + "\n" for ln in names))
    return len(raw), len(seen), len(names)
