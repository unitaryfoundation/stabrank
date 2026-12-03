"""Exact low-dimensional recovery seeds for a measured two-control branch."""

import argparse
from collections import Counter
from fractions import Fraction
from itertools import combinations, permutations
from pathlib import Path
import hashlib
import json

import numpy as np
import sympy as sp

from shared_diagonal_lifts import q2_pairs, vector
from two_copy_cut import INV, MOD, UNITS, rank_mod, stabilizers
from two_cut_modular import equal_runs, normalize


def finite_triples(rows, target):
    """All independent three-ray spans through target, after ruling out two."""
    red = (rows-rows[:, 0, None]*(target*INV[target[0]] % MOD)) % MOD
    reduced = normalize(red, INV, MOD)
    assert np.all(np.any(reduced, axis=1))
    assert len(np.unique(reduced, axis=0)) == len(reduced)
    triples = set()
    width = 4*rows.shape[1]
    for a, anchor in enumerate(red):
        j = np.flatnonzero(anchor)[0]
        q = (red-red[:, j, None]*(anchor*INV[anchor[j]] % MOD)) % MOD
        norm = normalize(q, INV, MOD).astype(np.uint32)
        keys = norm.view(np.dtype((np.void, width))).ravel()
        for group in equal_runs(keys):
            for b, c in combinations(group, 2):
                b,c = sorted((b,c))
                if a < b and rank_mod(rows[[a,b,c]]) == 3:
                    triples.add((a,b,c))
    return sorted(triples)


def verified_triples():
    phases = stabilizers(3)
    rows = UNITS[phases]
    cs = np.array([1,1,1,256])
    theta = np.array([2,257])
    triples = finite_triples(rows, np.kron(theta,cs) % MOD)
    target = sp.kronecker_product(sp.Matrix([2,1+sp.I]), sp.Matrix([1,1,1,sp.I]))
    result = []
    for ids in triples:
        cols = sp.Matrix.hstack(*(vector(phases[j]) for j in ids))
        _, selection = cols.T.rref()
        coeff = (cols[list(selection), :].inv()*target[list(selection), :]).applyfunc(sp.expand)
        assert (cols*coeff-target).applyfunc(sp.expand) == sp.zeros(8,1)
        assert all(c != 0 for c in coeff)
        schmidt = [rank_mod(rows[j].reshape(2,4)) for j in ids]
        assert schmidt == [1,1,1]
        result.append({'stabilizer_ids':ids, 'coefficients':[str(v) for v in coeff],
                       'Schmidt_ranks_across_theta_vs_CS':schmidt})
    assert len(result) == 12
    return result


def symp(n,p,q):
    d = (1 << n)-1
    return (((p >> n) & (q & d)) ^ ((q >> n) & (p & d))).bit_count() % 2


def action(n, p, state):
    dim = 1 << n
    x,z = divmod(p,dim)
    phase = (1j)**((x&z).bit_count())
    return np.array([phase*(-1)**((j&z).bit_count())*state[j] for j in range(dim)])[np.arange(dim)^x]


def single_copy_outcomes():
    vec = np.array([1,1,1,1j])
    counts = Counter()
    data = []
    for p in range(1,16):
        commuting = [q for q in range(1,16) if q != p and symp(2,p,q) == 0]
        a,b = next((a,b) for a,b in combinations(commuting,2) if symp(2,a,b))
        for sign in (1,-1):
            branch = vec+sign*action(2,p,vec)
            norm = int(np.vdot(branch,branch).real)
            coords = []
            for q in (a,b,a^b):
                exp = np.vdot(branch,action(2,q,branch))
                assert exp.imag == 0 and exp.real == int(exp.real)
                coords.append(Fraction(abs(int(exp.real)),norm))
            signature = tuple(sorted(coords))
            assert signature in ((0,0,1),(Fraction(1,3),Fraction(2,3),Fraction(2,3)))
            kind = 'stabilizer' if signature[2] == 1 else 'theta'
            counts[kind] += 1
            data.append({'unsigned_x_times_4_plus_z':p,'measurement_sign':sign,
                         'logical_Bloch_absolute_sorted':[str(c) for c in signature],
                         'class':kind})
    return dict(counts),data


def recovery_paulis():
    # Y_i and all its Y_i Z_j versions. The latter follow by the exact
    # CCZ symmetry X_k CZ_{ij}. These nine vectors span F_2^6.
    probes = []
    for i in range(3):
        y = (1 << i) | (1 << (3+i))
        probes.append(y)
        probes.extend(y ^ (1 << j) for j in range(3) if j != i)
    span = {0}
    for p in probes:
        span |= {v^p for v in span}
    assert len(span) == 64
    vec = np.array([1]*7+[-1])
    for i in range(3):
        low = [j for j in range(8) if j & (1 << i) == 0]
        for s in (1,-1):
            projected = vec[low] - 1j*s*vec[np.array(low)^(1 << i)]
            assert np.all(projected[:3] == projected[0])
            assert projected[3] == 1j*s*projected[0]
    return probes


def gamma_product_test():
    rays = UNITS[stabilizers(2)]
    gamma = np.array([1,1,1,0])
    cs = np.array([1,1,1,256])
    target = np.kron(gamma,cs) % MOD
    def local_lines(v):
        residual = (rays-rays[:,0,None]*v) % MOD
        assert np.all(np.any(residual,axis=1))
        norm = normalize(residual,INV,MOD).astype(np.uint32)
        keys = norm.view(np.dtype((np.void,16))).ravel()
        groups = [sorted(g) for g in equal_runs(keys) if len(g)>=3]
        assert all(len(g) == 3 for g in groups)
        return groups
    left,right = local_lines(gamma),local_lines(cs)
    ranks = Counter()
    for a in left:
        for triple in right:
            for b in permutations(triple):
                cols = [np.kron(rays[i],rays[j]) % MOD for i,j in zip(a,b)]
                assert rank_mod(cols) == 3
                ranks[rank_mod([*cols,target])] += 1
    assert len(left) == 1 and len(right) == 4 and ranks == {4:24}
    return {'gamma_three_point_lines':left,'CS_three_point_lines':right,
            'augmented_ranks_of_all_product_matchings':dict(ranks)}


def allowed_three_qubit_codes(pairs):
    phases = stabilizers(3)
    cc = np.array([1]*7+[-1])
    allowed = set()
    for p in range(1,64):
        x,z = divmod(p,8)
        val = int(np.vdot(cc,action(3,p,cc)).real)
        if not x:
            allowed.update([p,p+64])
        elif val:
            allowed.add(p+(64 if val < 0 else 0))
    signed_pure,good = [],{}
    for i,r in enumerate(np.array([1,1j,-1,-1j,0])[phases]):
        norm = np.vdot(r,r).real
        labels = set()
        for p in range(1,64):
            v = np.vdot(r,action(3,p,r)).real
            if abs(v) == norm:
                labels.add(p+(64 if v<0 else 0))
        assert len(labels) == 7
        signed_pure.append(labels)
        if labels <= allowed:
            good[i] = labels
    assert set(good) == {i for pair in pairs for i in pair}
    ranks = [{frozenset([p]) for p in allowed},set(),{frozenset(c) for c in good.values()}]
    for labels in signed_pure:
        lookup = {p%64:p for p in labels}
        for a,b in combinations(labels,2):
            plane = frozenset((a,b,lookup[(a^b)%64]))
            if plane <= allowed:
                ranks[1].add(plane)
    hist = [Counter(sum(c <= k for k in good.values()) for c in spaces) for spaces in ranks]
    assert hist == [{5:42},{1:42,2:84},{1:30}]
    return {'signed_encoding':'(negative<<6)|(x<<3)|z','allowed_signed_nonidentity':sorted(allowed),
            'allowed_pure_ray_ids':sorted(good),'allowed_local_code_sizes_by_group_dimension':
            [len(v) for v in ranks],'number_of_containing_allowed_pure_states':list(map(dict,hist))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True,type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    upstream = root.parent/'cs3-five'/'acceptance'/'reports'/'double_classes.json'
    old = json.loads(upstream.read_text())
    assert old['two_copy_three_term_decompositions'] == 16
    assert old['participating_rays'] == old['participating_product_rays'] == 48
    counts, projected = single_copy_outcomes()
    assert counts == {'theta':12,'stabilizer':18}
    pairs,buckets = q2_pairs(stabilizers(3),np.array([0]*7+[2]))
    assert buckets == {1:1050,2:15}
    output = {
        'conventions':{'CS':[1,1,1,'i'],'theta':[2,'1+i'],
                       'Gaussian_reduction':{'prime':MOD,'i':256},
                       'four_by_four_mixed_minor_squared_modulus_bound':1024},
        'CS_tensor_theta_minimum_three_supports':verified_triples(),
        'CCZ_rank_two_pairs':pairs,'CCZ_quotient_lines_by_size':dict(buckets),
        'CCZ_recovery_probes_x_times_8_plus_z':recovery_paulis(),
        'single_CS_projected_state_counts':counts,'single_CS_outcomes':projected,
        'gamma_tensor_CS_test_when_product':gamma_product_test(),
        'permitted_CCZ_local_marginal_stabilizer_groups':allowed_three_qubit_codes(pairs),
        'source_sha256':{Path(__file__).name:hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                         upstream.name:hashlib.sha256(upstream.read_bytes()).hexdigest()},
    }
    args.out.write_text(json.dumps(output,indent=2)+'\n')
    print(len(output['CS_tensor_theta_minimum_three_supports']),counts)


if __name__ == '__main__':
    main()
