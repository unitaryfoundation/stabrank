"""Reconstruct the last 48 projected cells and check disjoint inconsistent row sets."""

from argparse import ArgumentParser
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import json

import numpy as np


P = 524309
I = 76250
COORD = np.arange(128)
PAR = np.array([i.bit_count() % 2 for i in range(128)])
TARGET = np.array([pow(I, 2*int((i&7)==7) + int((i&24)==24) + int((i&96)==96), P) for i in range(128)])


@lru_cache(maxsize=8192)
def project(generators):
    """Build a normalized ray with seven successive unnormalized Pauli projectors."""
    flips, factors = [], []
    for label in generators:
        x, z, sign = (label >> 7) & 127, label & 127, label >> 14
        flips.append(COORD ^ x)
        factors.append((1j**((x&z).bit_count()%4)) * (1 - 2*(PAR[COORD&z]^sign)))
    for seed in range(128):
        v = np.zeros(128, dtype=complex)
        v[seed] = 1
        for dst, factor in zip(flips, factors):
            v[dst] += factor * v
            if not np.any(v): break
        else:
            nz = np.flatnonzero(v)
            if len(nz):
                v = v * v[nz[0]].conjugate() / abs(v[nz[0]])**2
                assert np.all(np.isin(v, [0, 1, 1j, -1, -1j]))
                return (v.real.astype(np.int64) + I*v.imag.astype(np.int64)) % P
    raise ValueError('empty purported stabilizer ray')


def contradiction(matrix, target, allowed):
    """Return a dependent row whose right-hand side disagrees with the earlier pivots."""
    pivots = {}
    for index in allowed:
        row = [int(v) for v in matrix[index]] + [int(target[index])]
        for j in range(len(row)-1):
            if not row[j]: continue
            if j not in pivots:
                inv = pow(row[j], -1, P)
                pivots[j] = (index, [v*inv % P for v in row])
                break
            reference = pivots[j][1]
            coeff = row[j]
            row = [(a-coeff*b) % P for a, b in zip(row, reference)]
        else:
            if row[-1]:
                return [idx for idx, _ in pivots.values()] + [index]
    return None


def independent_rank(a):
    # Column-oriented rank, independently validating every short inconsistent subsystem.
    m = np.array(a, dtype=np.int64, copy=True) % P
    rank = 0
    for j in range(m.shape[1]):
        indices = np.flatnonzero(m[rank:,j])
        if not len(indices): continue
        pivot = rank + int(indices[0])
        m[[rank,pivot]] = m[[pivot,rank]]
        v = m[rank]*pow(int(m[rank,j]),-1,P) % P
        m[rank+1:] = (m[rank+1:] - m[rank+1:,j,None]*v) % P
        rank += 1
    return rank


def witnesses(matrix, target):
    batches = []
    eligible = np.ones(128, dtype=bool)
    for _ in range(3):
        subset = contradiction(matrix, target, np.flatnonzero(eligible))
        if subset is None: break
        assert max(subset)<128 and len(subset)==len(set(subset))<=matrix.shape[1]+1
        aug = np.column_stack((matrix[subset], target[subset]))
        assert independent_rank(aug) > independent_rank(matrix[subset])
        batches.append(list(map(int, subset)))
        eligible[subset] = False
    return batches


def controls():
    assert (I*I+1) % P == 0 and all(P%q for q in range(2,int(P**0.5)+1))
    x = np.column_stack([1-2*PAR[COORD&v] for v in (0,1,2,4)])
    clean = x @ np.array([2,3,5,7]) % P
    counts = []
    for n in (0,1,2,3):
        y = clean.copy()
        y[[35,74,113][:n]] += 1
        count = len(witnesses(x,y))
        assert count==n
        counts.append(count)
    return counts


def main():
    arg = ArgumentParser(description=__doc__)
    arg.add_argument('inputs', type=Path)
    arg.add_argument('--out', required=True, type=Path)
    arg.add_argument('--witnesses', required=True, type=Path)
    opts=arg.parse_args()
    comparison=controls()
    rows=[]
    summary=[]
    for input_file in sorted(opts.inputs.glob('anchor-*.npz')):
        data=np.load(input_file)
        gs=data['generators']
        adj=data['graph']
        count=len(gs)-3
        if count:
            n=len(gs)
            edges=np.unpackbits(adj.view(np.uint8),axis=1,bitorder='little')[:,:n]
            assert np.array_equal(edges,edges.T) and not np.any(edges.diagonal())
            assert np.all(edges[:3,3:]) and not np.any(edges[3:,3:])
            assert np.array_equal(edges[:3,:3],1-np.eye(3,dtype=np.uint8))
            fixed=[project(tuple(map(int,g))) for g in gs[:3]]
            for k,g in enumerate(gs[3:]):
                matrix=np.stack(fixed+[project(tuple(map(int,g)))],axis=1)
                batches=witnesses(matrix,TARGET)
                assert len(batches)==3, (input_file,k,batches)
                rec=np.full((3,5),255,dtype=np.uint8)
                for j,b in enumerate(batches):rec[j,:len(b)]=b
                rows.append(rec)
        else:
            assert adj.size==0
        summary.append({'cell':input_file.stem,'fourth_candidates':count})
    assert len(summary)==48 and len(rows)==4302
    np.savez_compressed(opts.witnesses,disjoint_row_indices=np.stack(rows))
    result={'cells':summary,'quads_checked':len(rows),'residual_pair_edges':0,'required_disjoint_conflicts_per_quad':3,
            'all_certified_disjoint_conflicts':3*len(rows),'validation':'rank(augmented)>rank(coefficients) for each stored short row subsystem',
            'field_prime':P,'image_of_i':I,'calibration_distinct_corrupted_rows':comparison,
            'row_indices_padding':255,'pure_independent_four_column_determinant_norm_bound':4**4,
            'witness_file':opts.witnesses.name,'witness_sha256':sha256(opts.witnesses.read_bytes()).hexdigest(),
            'generator_input_sha256':{f.name:sha256(f.read_bytes()).hexdigest() for f in sorted(opts.inputs.glob('anchor-*.npz'))}}
    opts.out.write_text(json.dumps(result,indent=2)+'\n')
    print(len(summary),len(rows),3*len(rows))


if __name__=='__main__':
    main()
