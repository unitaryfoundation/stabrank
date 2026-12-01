"""Enumerate every stabilizer ray in a given Q(i) subspace by pivot amplitudes."""
from collections import Counter
from itertools import combinations, product
from math import lcm
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time

import numpy as np
import sympy as sp

OUTPUT_DIR = Path(__file__).resolve().parents[2] / 'out'
UPSTREAM_WITNESS = Path("external/stabrank-f705ca4/bounds/CS-m3-upper-6.json")
WITNESS = OUTPUT_DIR / "prefix-replay-upper-six.json"
if not WITNESS.is_file():
    WITNESS = next((p / UPSTREAM_WITNESS for p in Path(__file__).resolve().parents
                    if (p / UPSTREAM_WITNESS).is_file()), WITNESS)
PH = (1, 1j, -1, -1j)
DIGITS = (0, 1, 1j, -1, -1j)


def from_term(term):
    n = len(term["x0"])
    k = term["k"]
    result = np.zeros(2**n, dtype=np.complex128)
    def integer(bits):
        return sum(int(b) << (n-1-j) for j,b in enumerate(bits))
    shift = integer(term["x0"])
    rows = [integer(row) for row in term["W"]]
    for bits in product(range(2), repeat=k):
        x = shift
        for b, row in zip(bits, rows):
            if b:
                x ^= row
        phase = sum(b*l for b,l in zip(bits,term["l"]))
        phase += 2*sum(bits[s]*bits[t]*term["Q"][s][t]
                       for s in range(k) for t in range(s,k))
        result[x] = PH[phase % 4]
    return result


def canon(vec):
    unit = vec[np.flatnonzero(vec)[0]].conjugate()
    return tuple(complex(a*unit) for a in vec)


def as_term(vec):
    """Invert the affine-support, quadratic-phase parametrization, up to a scalar."""
    index = list(np.flatnonzero(vec))
    if not index:
        return None
    n = (len(vec)-1).bit_length()
    zero = int(index[0])
    domain = {int(i)^zero for i in index}
    span = [0]
    span_set = {0}
    basis = []
    for x in sorted(domain):
        if x in span_set:
            continue
        ext = [x ^ y for y in span]
        if any(y not in domain for y in ext):
            return None
        span.extend(ext)
        span_set.update(ext)
        basis.append(x)
    assert span_set == domain
    normalize = vec[zero].conjugate()
    def angle(x):
        return PH.index(normalize * vec[x ^ zero])
    k = len(basis)
    lin = [angle(t) for t in basis]
    quad = [[0]*k for _ in basis]
    for s,t in combinations(range(k),2):
        delta = (angle(basis[s]^basis[t])-lin[s]-lin[t]) % 4
        if delta % 2:
            return None
        quad[s][t] = delta//2
    def bits(x):
        return [int(x >> j) & 1 for j in reversed(range(n))]
    term = {"k":k, "x0":bits(zero), "W":[bits(t) for t in basis], "Q":quad, "l":lin}
    if np.array_equal(from_term(term),normalize*vec):
        return term
    return None


def sympy_int(a):
    return sp.Integer(int(a.real)) + sp.I*int(a.imag)


def exact_matrix(a):
    return sp.Matrix([[sympy_int(z) for z in row] for row in a])


def subspace_stabilizers(columns):
    sym = exact_matrix(columns)
    _, basis_cols = sym.rref()
    sym = sym[:,basis_cols]
    _, piv = sym.T.rref()
    r = len(piv)
    interpolation = sym * sym[list(piv),:].inv()
    den = lcm(*(int(sp.denom(z)) for v in interpolation for z in v.as_real_imag()))
    def numerator(unit):
        return np.array([[int((v*den).as_real_imag()[unit]) for v in interpolation.row(i)]
                         for i in range(interpolation.rows)],dtype=np.int64)
    pr,pi = numerator(0),numerator(1)
    # For 6 pivots and the chosen certificate, all operations are tiny integers.
    assert (4 * max(np.abs(pr).max(), np.abs(pi).max()) * r) < 2**60
    counts = Counter()
    stabilizers = {}
    for j in range(r):
        for tail in product(DIGITS, repeat=r-j-1):
            vals = np.asarray((0,)*j+(1,)+tail)
            vr,vi = vals.real.astype(np.int64),vals.imag.astype(np.int64)
            xr,xi = pr @ vr-pi @ vi,pr @ vi+pi @ vr
            counts["pivot_rays"] += 1
            if np.any(((xr != 0) & (np.abs(xr) != den)) |
                      ((xi != 0) & (np.abs(xi) != den)) | ((xr != 0) & (xi != 0))):
                continue
            counts["phase_or_zero"] += 1
            x = (xr//den)+1j*(xi//den)
            term = as_term(x)
            if term is not None:
                stabilizers[canon(x)] = term
    counts["stabilizers"] = len(stabilizers)
    return r, [int(i) for i in piv], counts, stabilizers


def target(n):
    return np.array([PH[sum((x>>(2*j))&3 == 3 for j in range(n)) % 4]
                     for x in range(4**n)])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json",action="store_true")
    args = parser.parse_args()
    begin = time.monotonic()
    w = json.loads(WITNESS.read_text())["witness"]
    cols = np.array([from_term(t) for t in w["terms"]]).T
    # Calibrate affine and phase checks, including cubic-phase rejection.
    assert all(as_term(cols[:,j]) is not None for j in range(6))
    ccphase = np.ones(8,dtype=complex); ccphase[-1] = -1
    assert as_term(ccphase) is None
    assert as_term(np.array([1,1,1j,1],dtype=complex)) is None
    assert subspace_stabilizers(np.eye(4,dtype=complex))[2]["stabilizers"] == 60
    r, piv, counts, rays = subspace_stabilizers(cols)
    known_cols = {canon(cols[:,j]) for j in range(6)}
    products = Counter()
    for key in rays:
        m = np.asarray(key).reshape(16,4)
        products[exact_matrix(m).rank()] += 1
    out = {"source_sha256":hashlib.sha256(WITNESS.read_bytes()).hexdigest(),
           "rank":r,"independent_rows":piv,"counts":dict(counts),
           "schmidt_ranks_4_plus_2":dict(sorted(products.items())),
           "original_rays_recovered":sum(key in rays for key in known_cols),
           "rays":[term for term in rays.values()],"seconds":round(time.monotonic()-begin,3)}
    if args.json:
        (OUTPUT_DIR/"span_rays.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps({k:v for k,v in out.items() if k!="rays"},sort_keys=True))


if __name__ == "__main__":
    main()
