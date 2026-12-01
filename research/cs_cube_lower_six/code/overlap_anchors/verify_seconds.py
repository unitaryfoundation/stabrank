"""Reproduce all second-anchor counts and verify two complete output streams by dense contractions."""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import platform
import subprocess
import tempfile
import time

import numpy as np

from supports import support_input


def sha(b):return hashlib.sha256(b).hexdigest()


def rows(text):
    return [{k:int(v) for k,v in r.items()} for r in csv.DictReader(io.StringIO(text),delimiter="\t")]


def dense_masks(vals):
    masks=np.asarray(vals,dtype=np.uint64)
    bits=np.arange(64,dtype=np.uint64)[None,:]
    support=(masks[:,0,None]>>bits)&1
    lo=(masks[:,1,None]>>bits)&1
    hi=(masks[:,2,None]>>bits)&1
    phase=(lo+2*hi).astype(np.intp)
    real=np.array([1,0,-1,0],dtype=np.int64)[phase]*support.astype(np.int64)
    imag=np.array([0,1,0,-1],dtype=np.int64)[phase]*support.astype(np.int64)
    return real,imag


def roundtrip(sid,l,q,metadata):
    _,a,bs,_=metadata[sid]
    k=len(bs)
    pts=[a]
    for b in bs:pts += [x^b for x in pts]
    mons=[1<<i for i in range(k)]+[(1<<i)|(1<<j) for i in range(k) for j in range(i+1,k)]
    sm=lo=hi=0
    for y,x in enumerate(pts):
        e=((l&y).bit_count()+2*sum((q>>i)&1 for i,t in enumerate(mons) if t&y==t))%4
        sm|=1<<x
        if e&1:lo|=1<<x
        if e&2:hi|=1<<x
    return sm,lo,hi


def dense_stream(exe,inp,orbit_file,rep,full_data,metadata):
    first=full_data[rep]
    fm=tuple(int(first[k],16) for k in ("support_hex","low_phase_hex","high_phase_hex"))
    fr,fi=dense_masks([fm]);fr,fi=fr[0],fi[0]
    ns=int(fr@fr+fi@fi)
    t=[sum(((x>>(2*j))&3)==3 for j in range(3))%4 for x in range(64)]
    tr=np.array([1,0,-1,0],dtype=np.int64)[t]
    ti=np.array([0,1,0,-1],dtype=np.int64)[t]
    sr,si=int(fr@tr+fi@ti),int(fr@ti-fi@tr)
    # This computes the projected 64-vector first, independently of the C++ scalar formula.
    re=ns*tr-(sr*fr-si*fi)
    im=ns*ti-(sr*fi+si*fr)
    def verify_batch(records):
        br,bi=dense_masks([x[0] for x in records])
        nb=np.sum(br*br+bi*bi,axis=1)
        g_real,g_imag=br@fr+bi@fi,br@fi-bi@fr
        residual_real,residual_imag=br@re+bi@im,br@im-bi@re
        yreal,yimag=br@tr+bi@ti,br@ti-bi@tr
        score=np.array([x[1] for x in records],dtype=np.int64)
        category=np.array([x[2]=="unbiased" for x in records])
        assert np.all(64*(yreal*yreal+yimag*yimag)==nb*score)
        assert np.all(score<=int(first["fidelity_over_4096"])) and np.all(score>=287)
        g2=g_real*g_real+g_imag*g_imag
        assert np.all(np.where(category,64*g2==nb*ns,g2==0))
        assert np.all(64*(residual_real*residual_real+residual_imag*residual_imag)>=9*nb*ns*(64*ns-sr*sr-si*si))
    counts=Counter(); seen=set(); batch=[]; checks=0; filehash=hashlib.sha256()
    cmd=[str(exe),str(inp),str(orbit_file),"--list",str(rep)]
    with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True) as proc:
        header=proc.stdout.readline();filehash.update(header.encode())
        for ordinal,line in enumerate(proc.stdout):
            filehash.update(line.encode())
            a,x,sid,l,q,y,kind,s,low,high=line.rstrip().split("\t")
            assert int(a)==rep and int(x)==int(first["fidelity_over_4096"])
            key=int(sid),int(l),int(q)
            assert key not in seen
            seen.add(key)
            masks=int(s,16),int(low,16),int(high,16)
            if ordinal%127==0:
                assert masks==roundtrip(*key,metadata)
                checks+=1
            batch.append((masks,int(y),kind))
            counts[(kind,10*int(y)<4096)]+=1
            if len(batch)==512:
                verify_batch(batch); batch=[]
        if batch:verify_batch(batch)
        msg=proc.stderr.read()
        assert proc.wait()==0
    return {"orbit":rep,"stream_rows":len(seen),"stream_sha256":filehash.hexdigest(),
            "all_rows_certified_by_dense_64_component_residual":True,"parameter_mask_samples":checks,
            "old_orthogonal":counts["orthogonal",False],"old_unbiased":counts["unbiased",False],
            "below_one_tenth_orthogonal":counts["orthogonal",True],"below_one_tenth_unbiased":counts["unbiased",True],
            "stderr":msg}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--checker",required=True,type=Path)
    ap.add_argument("--orbits",required=True,type=Path)
    ap.add_argument("--old-counts",required=True,type=Path)
    ap.add_argument("--counts-output",required=True,type=Path)
    ap.add_argument("--audit-output",required=True,type=Path)
    args=ap.parse_args()
    start=time.monotonic()
    exe=args.checker.resolve()
    orbit_file=args.orbits.resolve()
    with orbit_file.open() as f:
        full={int(r["id"]):r for r in csv.DictReader(f,delimiter="\t")}
    old={r["first_orbit"]:r for r in rows(args.old_counts.read_text())}
    with tempfile.TemporaryDirectory() as tmp:
        inp=Path(tmp)/"supports.txt"
        with inp.open("w") as fd:metadata=support_input(3,False,fd)
        call=subprocess.run([str(exe),str(inp),str(orbit_file),"--counts"],capture_output=True,text=True,check=True)
        data=rows(call.stdout)
        assert len(data)==32 and sum(r["orbit_size"] for r in data)==201896
        assert {r["first_orbit"] for r in data}=={k for k,v in full.items() if int(v["fidelity_over_4096"])>424}
        for r in data:
            o=old[r["first_orbit"]]
            assert r["old_orthogonal"]==o["orthogonal_survivors"] and r["old_unbiased"]==o["unbiased_survivors"]
            assert r["below_one_tenth_orthogonal"]==0
        streams=[dense_stream(exe,inp,orbit_file,k,full,metadata) for k in (27,42)]
        for v in streams:
            row=next(r for r in data if r["first_orbit"]==v["orbit"])
            assert row["all_second_candidates"]==v["stream_rows"]
            for key in ("old_orthogonal","old_unbiased","below_one_tenth_orthogonal","below_one_tenth_unbiased"):
                assert v[key]==row[key]
        args.counts_output.write_text(call.stdout)
    sum_cols=("old_orthogonal","old_unbiased","below_one_tenth_orthogonal","below_one_tenth_unbiased",
              "all_orthogonal","all_unbiased","below_one_tenth","all_second_candidates")
    audit={"complete_pool_numerator_condition":"4096*fidelity >= 287; lowest realized numerator 288",
           "source_cpp_sha256":sha(Path(__file__).with_name("complete_seconds.cpp").read_bytes()),
           "input_orbits_sha256":sha(orbit_file.read_bytes()),"old_counts_sha256":sha(args.old_counts.read_bytes()),
           "table_sha256":sha(args.counts_output.read_bytes()),
           "first_count":len(data),"old_bin_match_of_both_types_in_all_32_rows":True,
           "sum_over_representatives":{k:sum(r[k] for r in data) for k in sum_cols},
           "sum_over_all_physical_firsts":{k:sum(r["orbit_size"]*r[k] for r in data) for k in sum_cols},
           "complete_counts_stderr":call.stderr,"independent_stream_checks":streams,
           "python":platform.python_version(),"numpy":np.__version__,"seconds":round(time.monotonic()-start,3)}
    args.audit_output.write_text(json.dumps(audit,indent=2)+"\n")
    print("complete representative-pair count",audit["sum_over_representatives"]["all_second_candidates"])
    print("of which below one tenth",audit["sum_over_representatives"]["below_one_tenth"])
    print("two full stream checks",[(s["orbit"],s["stream_rows"]) for s in streams])


if __name__=="__main__":
    main()
