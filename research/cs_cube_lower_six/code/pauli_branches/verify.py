"""Reproduce the four-versus-three threshold for every single-Pauli branch of three CS copies."""
import argparse
from collections import Counter
from itertools import combinations, permutations, product
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import tempfile

import numpy as np
import sympy as sp

ROOTS = np.array([1, 1j, -1, -1j, 0], dtype=complex)
T = np.array([1, 1, 1, 1j], dtype=complex)
H = np.array([1, 1, 1, -1], dtype=complex)
REP = {"I": (0, 0), "X": (2, 0), "Z": (0, 2)}


def gaussian_list(v):
    return [[int(z.real), int(z.imag)] for z in np.asarray(v).ravel()]


def exact_matrix(a):
    return sp.Matrix([[int(z.real)+sp.I*int(z.imag) for z in row] for row in a])


def pauli_matrix(x, z):
    mat = np.zeros((4, 4), dtype=complex)
    for k in range(4):
        phase = ((x & z).bit_count() + 2*(k & z).bit_count()) % 4
        mat[k ^ x, k] = ROOTS[phase]
    return mat


def local_symmetry():
    paulis = {a: pauli_matrix(*a) for a in product(range(4), repeat=2)}
    lookup = {tuple((s * m).flat): (*p, s) for p, m in paulis.items() for s in (+1, -1)}
    gates = []
    routes = {}
    orbit = {k: set() for k in REP}
    for pi in permutations(range(4)):
        u = np.zeros((4, 4), dtype=complex)
        exps = []
        for j, k in enumerate(pi):
            phase = T[k] * T[j].conj()
            u[k, j] = phase
            exps.append(int(np.flatnonzero(ROOTS == phase)[0]))
        assert np.array_equal(u @ T, T) and np.array_equal(u.conj().T @ u, np.eye(4))
        images = {p: lookup[tuple((u @ m @ u.conj().T).flat)] for p, m in paulis.items()}
        for typ, rep in REP.items():
            x, z, sign = images[rep]
            orbit[typ].add((x, z, sign))
            routes.setdefault((x, z), (typ, sign, len(gates)))
        gates.append({"permutation": pi, "phase_exponents_on_input_columns": exps,
                      "signed_images_in_x_then_z_order": list(images.values())})
    assert [len(orbit[k]) for k in REP] == [1, 12, 6]
    assert [len({v[:2] for v in orbit[k]}) for k in REP] == [1, 12, 3]
    assert len(routes) == 16
    for p, (typ, sign, idx) in routes.items():
        assert gates[idx]["signed_images_in_x_then_z_order"][4*REP[typ][0]+REP[typ][1]] == (*p, sign)
    return paulis, gates, routes


def local_stabilizers():
    rays = []
    for i in range(4):
        s = np.zeros(4, dtype=complex)
        s[i] = 1
        rays.append(s)
    for a,b in combinations(range(4), 2):
        for z in ROOTS[:4]:
            s = np.zeros(4, dtype=complex)
            s[a],s[b] = 1,z
            rays.append(s)
    for a,b,c in product(range(4), range(4), range(2)):
        rays.append(np.array([1, ROOTS[b], ROOTS[a], ROOTS[(a+b+2*c)%4]], dtype=complex))
    assert len(set(tuple(x) for x in rays)) == 60
    return np.array(rays)


def rank_four_control(rays):
    # The exact Gaussian cofactor rows span the annihilators of the independent triples.
    triples = rays[np.array(list(combinations(range(60), 3)))]
    def det3(v):
        return (v[:,0,0]*(v[:,1,1]*v[:,2,2]-v[:,1,2]*v[:,2,1])
                -v[:,0,1]*(v[:,1,0]*v[:,2,2]-v[:,1,2]*v[:,2,0])
                +v[:,0,2]*(v[:,1,0]*v[:,2,1]-v[:,1,1]*v[:,2,0]))
    cof = np.column_stack([(-1)**j * det3(triples[:, :, [k for k in range(4) if k != j]])
                           for j in range(4)])
    cof = cof[np.any(cof != 0, axis=1)]
    test = np.array([8+1j, -8-2j, -4-6j, -2-8j], dtype=complex)
    assert len(cof) == 33300 and np.all(cof @ test != 0)
    return np.kron([1,0,0,0],test), {"total_triples":34220, "independent":len(cof),
                                       "spanning_test_vector":0,"two_qubit_control": gaussian_list(test)}


def fit_result(stdout, rhs):
    lines = stdout.splitlines()
    verdict = lines[0]
    if verdict == "rank >=4":
        assert "all_pairs 674160840" in lines and "actual_triples 0" in lines
        return verdict, []
    assert verdict in ("rank 1","rank 2","rank 3")
    codes = list(map(int, lines[1].split()[1:]))
    vectors = [[(c >> (3*j)) & 7 for j in reversed(range(16))] for c in codes]
    mat = exact_matrix(np.array([ROOTS[v] for v in vectors]).T)
    target = exact_matrix(rhs.reshape(-1, 1))
    coeff = mat.gauss_jordan_solve(target)[0].applyfunc(sp.expand)
    assert (mat*coeff-target).applyfunc(sp.expand) == sp.zeros(16,1)
    return verdict, [{"phases_with_4_for_zero": v, "coefficient": str(c)} for v,c in zip(vectors,coeff)]


def exact_test(exe, work, label, target):
    inp = work/(label+".txt")
    inp.write_text("".join(f"{a} {b}\n" for a,b in gaussian_list(target)))
    proc = subprocess.run([str(exe), str(inp)], check=True, capture_output=True, text=True)
    verdict, witness = fit_result(proc.stdout, target)
    print(label, verdict, flush=True)
    return {"label":label, "amplitudes":gaussian_list(target), "verdict":verdict,
            "complete_stdout":proc.stdout, "complete_stderr":proc.stderr, "witness":witness}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--checker",required=True,type=Path)
    ap.add_argument("--output",required=True,type=Path)
    args=ap.parse_args()
    exe=args.checker.resolve()
    paulis,gates,routes=local_symmetry()
    q={k:paulis[v] for k,v in REP.items()}
    local=local_stabilizers()
    assert any(np.array_equal(H,s) for s in local)
    t2=np.kron(T,T)
    inputs=Path(__file__).resolve().parent
    result={"python":platform.python_version(),"numpy":np.__version__,"sympy":sp.__version__,
            "platform":platform.platform(),"seed_for_finite_projection":79241,
            "checker_source_sha256":hashlib.sha256((inputs/"find_three.cpp").read_bytes()).hexdigest(),
            "driver_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "physical_qubit_order":"Three adjacent two-qubit blocks, most significant bit first.",
            "raw_inputs":"Four-qubit amplitudes and local states use [real,imag] Gaussian integers. No normalization. A Pauli is i^popcount(x&z) X^x Z^z.",
            "clifford_encoding":"For each local gate U|j>=i^phase[j]|permutation[j]>. Its 16 signed images [x2,z2,s] are ordered by input 4*x+z and mean U P(x,z) U^dagger = s P(x2,z2).",
            "local_gates":gates, "local_routes":[[x,z,typ,sign,idx] for (x,z),(typ,sign,idx) in sorted(routes.items())],
            "calibrations":[],"multicopy_targets":[]}
    with tempfile.TemporaryDirectory() as workname:
        work=Path(workname)
        pos=exact_test(exe,work,"known_double_CS_rank_three",t2)
        assert pos["verdict"]=="rank 3"
        result["calibrations"].append(pos)
        vec,control=rank_four_control(local)
        neg=exact_test(exe,work,"embedded_two_qubit_rank_four",vec)
        assert neg["verdict"]=="rank >=4"
        neg["independent_exact_two_qubit_check"]=control
        result["calibrations"].append(neg)
        for label in ("XI","ZI","XX","XZ","ZZ"):
            c,d=label
            tprime=np.kron(q[c]@T,q[d]@T)
            for sg in (+1,-1):
                w=(3-1j)*t2+sg*(1+1j)*tprime
                for first in ("X","Z"):
                    unprojected=np.kron(T,t2)
                    other=np.kron(q[first]@T,tprime)
                    target=(unprojected+sg*other).reshape(4,16)
                    assert np.array_equal(H.conj() @ target,w)
                name=label+("_plus" if sg==1 else "_minus")
                rec=exact_test(exe,work,name,w)
                assert rec["verdict"]=="rank >=4"
                rec["remaining_copy_types"]=[c,d]
                rec["representative_branch_sign"]=sg
                result["multicopy_targets"].append(rec)
        # For the positive X branch in just one copy, factor the repeated row of its matrix.
        v=T+q["X"]@T
        magic=np.array([2,1+1j],dtype=complex)
        assert np.array_equal(v,np.kron([1,1],magic))
        data=np.kron(q["X"]@T,q["X"]@T)
        injected=magic[0]*t2+magic[1]*data
        record=exact_test(exe,work,"single_X_plus_controlled_XX",injected)
        assert record["verdict"]=="rank >=4"
        result["single_copy_rank_four_test"]=record
    small={}
    for typ,sg in (("X",-1),("Z",1),("Z",-1)):
        v=T+sg*(q[typ]@T)
        first=v[np.flatnonzero(v)[0]]
        ray=v/first
        assert any(np.array_equal(ray,s) for s in local)
        small[typ+("_plus" if sg==1 else "_minus")]={"local_vector":gaussian_list(v),
                            "normalized_first_nonzero_ray":gaussian_list(ray)}
    result["single_copy_exact_three_local_rays"]=small
    buckets=Counter()
    target_usage=Counter()
    for blocks in product(paulis,repeat=3):
        maps=[routes[b] for b in blocks]
        types=[m[0] for m in maps]
        nactive=sum(t!="I" for t in types)
        if nactive==0:
            continue
        kind="".join(sorted(t for t in types if t!="I"))
        extra_sign=int(np.prod([m[1] for m in maps]))
        for raw_sign in (+1,-1):
            sg=raw_sign*extra_sign
            if nactive>=2:
                rest=types.copy()
                rest.pop(next(j for j,b in enumerate(rest) if b!="I"))
                rest.sort(key=lambda x:{"X":0,"Z":1,"I":2}[x])
                tag="".join(rest)+("_plus" if sg==1 else "_minus")
                target_usage[tag]+=1
                classification="at_least_four"
            else:
                classification="at_least_four" if kind=="X" and sg==1 else "exactly_three"
            buckets[(kind,classification)]+=1
    assert set(target_usage)=={r["label"] for r in result["multicopy_targets"]}
    assert sum(target_usage.values())==8100
    assert sum(z for (t,r),z in buckets.items() if r=="at_least_four")==8136
    assert sum(z for (t,r),z in buckets.items() if r=="exactly_three")==54
    result["multicopy_contraction_bra"]=gaussian_list(H)
    result["physical_multicopy_branches_by_test"]=dict(sorted(target_usage.items()))
    result["signed_branches_by_local_class_and_threshold"]=[{"class":k,"verdict":r,"count":v}
                     for (k,r),v in sorted(buckets.items())]
    result["summary"]={"nonidentity_signed_branches":8190, "multicopy_at_least_four":8100,
                       "single_copy_at_least_four":36,"single_copy_exactly_three":54,
                       "all_at_least_four":8136}
    args.output.write_text(json.dumps(result,indent=2)+"\n")
    print(result["summary"])


if __name__=="__main__":
    main()
