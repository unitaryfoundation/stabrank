"""Run direct and symmetry-weighted censuses, calibrate, write the complete compressed list."""
import argparse
from collections import Counter
from fractions import Fraction
import hashlib
from itertools import combinations, product
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import zipfile

import numpy as np
import sympy as sp

from supports import CODE, support_input
sys.path.insert(0,str(CODE/'copy_product'))
from double_classes import PHASE_VALUES, stabilizers
from span_fusion import WITNESS, exact_matrix, from_term, target


def digest(data):
    return hashlib.sha256(data).hexdigest()


def census(executable, records, m, orbit, work, save_list):
    stem=f"m{m}_{'orbits' if orbit else 'direct'}"
    path=work/(stem+".input")
    with path.open("w") as f:
        meta=support_input(m,orbit,f)
    args=[str(executable),str(path)]+([str(save_list)] if save_list else [])
    out=subprocess.run(args,check=True,capture_output=True,text=True).stdout
    counts={}
    settings={}
    for row in out.splitlines():
        key,*args=row.split()
        if key=="bin":
            k,f,n=map(int,args)
            counts[(k,f)]=n
        else:
            settings[key]=float(args[0]) if key=="seconds" else int(args[0])
    assert sum(counts.values())==settings["all"]
    settings["support_representatives"]=len(meta)
    settings["complete_stdout"]=out
    records[stem]=settings
    return counts,meta


def dense(m):
    rays=stabilizers(2*m)
    re=np.array([1,0,-1,0,0],dtype=np.int64)[rays]
    im=np.array([0,1,0,-1,0],dtype=np.int64)[rays]
    tt=target(m)
    tr,ti=tt.real.astype(np.int64),tt.imag.astype(np.int64)
    r=re@tr+im@ti
    i=re@ti-im@tr
    sizes=np.sum(rays!=4,axis=1)
    d=4**m
    numer=(r*r+i*i)*(d//sizes)
    combos=Counter((int(n).bit_length()-1,int(u)) for n,u in zip(sizes,numer))
    return combos,rays[numer==max(numer)]


def summary(tab,m):
    denom=16**m
    all_f=Counter()
    by_k={}
    passing=0
    for (k,f),n in sorted(tab.items()):
        all_f[f]+=n
        rec=by_k.setdefault(str(k),{"all":0,"passing":0,"histogram":{}})
        rec["all"]+=n
        rec["histogram"][str(f)]=n
        if 10*f>=denom:
            passing+=n
            rec["passing"]+=n
    hi=max(all_f)
    return {"denominator":denom,"ray_count":sum(all_f.values()),"at_least_one_tenth":passing,
            "maximum":str(Fraction(hi,denom)),"number_at_maximum":all_f[hi],
            "histogram_with_common_denominator":dict(sorted(all_f.items())),"by_support_dimension":by_k}


def identify(vec,meta_by_mask):
    support=[int(x) for x in np.flatnonzero(vec)]
    sid,a,basis=meta_by_mask[sum(1<<x for x in support)]
    x=[a]
    for b in basis:
        x.extend([z^b for z in x])
    v=vec[x]*vec[a].conjugate()
    exps=[next(e for e,h in enumerate((1,1j,-1,-1j)) if h==z) for z in v]
    k=len(basis)
    l=sum((exps[1<<j]%2)<<j for j in range(k))
    coeff=[exps[1<<j]//2 for j in range(k)]
    for j,h in combinations(range(k),2):
        gap=(exps[(1<<j)|(1<<h)]-exps[1<<j]-exps[1<<h])%4
        assert gap%2==0
        coeff.append(gap//2)
    q=sum(v<<j for j,v in enumerate(coeff))
    mono=[1<<i for i in range(k)]+[(1<<i)|(1<<j) for i,j in combinations(range(k),2)]
    for y,e in enumerate(exps):
        assert ((l&y).bit_count()+2*sum(b for b,c in zip(coeff,mono) if c&y==c))%4==e
    return sid,l,q


def source_witness(meta_by_mask):
    w=json.loads(WITNESS.read_text())["witness"]
    cols=[from_term(t) for t in w["terms"]]
    tgt=target(3)
    check=sp.zeros(64,1)
    out=[]
    for j,(v,t,c) in enumerate(zip(cols,w["terms"],w["coeffs"])):
        mask_size=int(np.count_nonzero(v))
        amp=v.conj()@tgt
        value=Fraction(int(amp.real)**2+int(amp.imag)**2,64*mask_size)
        rayid=identify(v,meta_by_mask)
        out.append({"official_one_based_index":j+1,"integer_overlap":[int(amp.real),int(amp.imag)],
                    "support_size":mask_size,"fidelity":str(value),"list_identifier":list(rayid),
                    "at_least_one_tenth":value>=Fraction(1,10)})
        check+=sp.sympify(c)*exact_matrix(v.reshape(-1,1))/sp.sqrt(2**t['k'])
    assert (check-exact_matrix(tgt.reshape(-1,1))/8).applyfunc(sp.expand)==sp.zeros(64,1)
    return out


def inverse_gray(q):
    q^=q>>1
    q^=q>>2
    q^=q>>4
    q^=q>>8
    return q^(q>>16)


def zip_entry(z,name,contents):
    info=zipfile.ZipInfo(name,(1980,1,1,0,0,0))
    info.compress_type=zipfile.ZIP_DEFLATED
    info.external_attr=0o644<<16
    z.writestr(info,contents,compresslevel=9)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--checker",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--archive",type=Path,required=True)
    args=ap.parse_args()
    exe=args.checker.resolve()
    runs={}
    results={}
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp)
        path=work/"anchors.tsv"
        for m in (2,3):
            tab, meta=census(exe,runs,m,False,work,path if m==3 else None)
            other, _=census(exe,runs,m,True,work,None)
            assert tab==other
            if m==2:
                dense_control,_=dense(2)
                assert tab==dense_control
            results[str(m)]=summary(tab,m)
        assert results["3"]["ray_count"]==315057600
        assert results["2"]["ray_count"]==36720
        meta_map={mask:(j,a,b) for j,(mask,a,b,_) in enumerate(meta)}
        official=source_witness(meta_map)
        probes={tuple(r["list_identifier"]):False for r in official}
        small,maxima=dense(1)
        singles=summary(small,1)
        assert len(maxima)==8 and singles["maximum"]=="5/8"
        max_expected=set()
        for a,b,c in product(PHASE_VALUES[maxima],repeat=3):
            max_expected.add(identify(np.kron(a,np.kron(b,c)),meta_map))
        top=set()
        denominator=results["3"]["denominator"]
        max_numer=max(results["3"]["histogram_with_common_denominator"])
        by_bin=Counter()
        used_supports=set()
        prev=(-1,-1,-1)
        with path.open() as f:
            assert f.readline().strip()=="support_id\tlinear_parity\tquadratic_mask\tfidelity_numerator"
            for line in f:
                sid,l,q,v=map(int,line.split())
                k=len(meta[sid][2])
                order=(sid,l,inverse_gray(q))
                assert order>prev and 0<=l<2**k and 0<=q<2**(k*(k+1)//2)
                assert 10*v>=denominator
                prev=order
                by_bin[k,v]+=1
                ray=(sid,l,q)
                if ray in probes:
                    probes[ray]=True
                if v==max_numer:
                    top.add(ray)
                used_supports.add(sid)
        assert dict(by_bin)=={p:c for p,c in tab.items() if 10*p[1]>=denominator}
        assert top==max_expected and len(top)==512
        assert all(probes[tuple(r["list_identifier"])]==r["at_least_one_tenth"] for r in official)
        support_lines=["support_id\torigin\tbasis_in_coordinate_order\n"]
        for sid in sorted(used_supports):
            _,a,bs,_=meta[sid]
            support_lines.append(f"{sid}\t{a}\t{','.join(map(str,bs))}\n")
        desc="""All 418472 projective qubit stabilizer rays of fidelity >= 1/10 with three CS copies.
anchors.tsv is a tab-separated table, with exact fidelity fidelity_numerator/4096.
supports.tsv supplies the affine origin a and independent XOR directions b_j for every used support.
Map coordinate mask y in [0,2^k) to physical x = a XOR all b_j for set bit j in y.
The qubit pair (x0,x1) is most significant, with x=32*x0+16*x1+8*x2+4*x3+2*x4+x5.
The amplitude at that x is i^popcount(linear_parity & y) * (-1)^q(y) / sqrt(2^k).
All other amplitudes vanish. Consecutive bits of quadratic_mask select y_0,...,y_(k-1),
then y_i*y_j in lexicographic order 0<=i<j<k, and q(y) is their sum mod 2.
All rays have phase one at the origin. No local change of basis is needed for these tables.
"""
        payload=path.read_bytes()
        with zipfile.ZipFile(args.archive,"w") as archive:
            zip_entry(archive,"README.txt",desc.encode())
            zip_entry(archive,"supports.tsv","".join(support_lines).encode())
            zip_entry(archive,"anchors.tsv",payload)
        with zipfile.ZipFile(args.archive) as archive:
            assert archive.testzip() is None and archive.read("anchors.tsv")==payload
        data={"python":platform.python_version(),"numpy":np.__version__,"sympy":sp.__version__,
              "census_source_sha256":digest((Path(__file__).parent/"census.cpp").read_bytes()),
              "witness_sha256":digest(WITNESS.read_bytes()),"runs":runs,"results":results,
              "double_dense_independent_calibration":"all 36720 affine-phase states from copy_product/double_classes.py; all per-support-dimension bins equal",
              "one_copy_dense_result":singles,
              "single_copy_maximizers_phase_exponents_4_for_zero":maxima.tolist(),
              "maximum_three_copy_rays_equal_all_triple_products_of_one_copy_maximizers":True,
              "official_witness_direct_overlaps":official,"archive_sha256":digest(args.archive.read_bytes()),
              "listing_uncompressed_bytes":len(payload),"listing_uncompressed_sha256":digest(payload),
              "listed_distinct_supports":len(used_supports)}
        args.output.write_text(json.dumps(data,indent=2)+"\n")
        print("three copies:",results["3"]["at_least_one_tenth"],"of",results["3"]["ray_count"],
              "maximum",results["3"]["maximum"],"attained by",len(top),"rays")
        print("two copies:",results["2"]["at_least_one_tenth"],"of",results["2"]["ray_count"])
        print("archive bytes",args.archive.stat().st_size,"sha256",data["archive_sha256"])


if __name__=='__main__':
    main()
