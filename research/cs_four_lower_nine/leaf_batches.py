"""Partition and regenerate offline four-qubit rank-five source records."""
from argparse import ArgumentParser
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import resource
import sys
import tempfile
import time
import numpy as np

HERE=Path(__file__).resolve().parent
SIZE=512


def records(root):
    out=root/"out";summary=json.loads((out/"review-projection-sector-ledgers.json").read_text())
    ret=[]
    for row in summary["full_stage_counts"]:
        stage=row["stage"];n=row["positive_seeds"]
        for first in range(0,n,SIZE):
            ret.append((stage,first,min(first+SIZE,n)))
    return ret


@lru_cache(maxsize=18)
def frozen(out,stage):
    tag=stage.split("-cascade-")[0];r=json.loads((out/(stage+".json")).read_text())
    ids=np.loadtxt(out/r["four_ids"],dtype=int,ndmin=1)
    if len(ids)!=len(set(ids)):raise ValueError("repeated leaf")
    with np.load(out/(tag+"-four-targets.npz"),allow_pickle=False) as a:
        return ids,a["orbits"],a["real"],a["imag"]


@lru_cache(maxsize=15)
def positively_proved(out,tag):
    good=set()
    for suffix in ("-four-span.jsonl","-four-through-three.jsonl"):
        f=out/(tag+suffix)
        if f.exists():
            for line in f.read_bytes().splitlines():
                rec=json.loads(line)
                proven=rec["witness"].get("rank_at_least_five") or (rec["admissible"]==0 and rec["witness"].get("empty"))
                if rec["lower_five"] and proven:good.add(rec["id"])
    return good


def payload(out,stage,first,last,producer):
    tag=stage.split("-cascade-")[0];ids,orbits,real,imag=frozen(out,stage)
    sel=ids[first:last]
    if len(sel)!=last-first:raise ValueError("incomplete stage")
    if producer and not set(map(int,sel))<=positively_proved(out,tag):raise ValueError("numerical leaf without exact source proof")
    raw=np.column_stack([sel,orbits[sel,:2],real[sel],imag[sel]]).astype("<i4").tobytes()
    data=dict(stage=stage,first=first,end_exclusive=last,rank_at_least_five=last-first,
              seed_ids_and_target_amplitudes_sha256=sha256(raw).hexdigest())
    return (json.dumps(data,separators=(",",":"))+"\n").encode()


def check(root,indices,stored,results=None):
    root=root.resolve();sector=root/"release_candidate/sectors"
    sys.path.insert(0,str(sector));import four_base_replay as replay
    with tempfile.TemporaryDirectory(prefix="four-leaf-batches-") as d:
        tmp=Path(d);out=root/"out";code=root/"code"
        for parent,name,exe in ((out,"review-projection-rref-list.cpp","rref-list"),(out,"review-projection-five-spans-alt.cpp","five-spans-alt"),
                    (code,"four_fast.cpp","two"),(code,"four_through_three.cpp","conditional")):
            replay.compile_one(parent,name,tmp/exe)
        table=records(root);answers=[]
        with np.load(sector/"four_tables.npz",allow_pickle=False) as db:
            (tmp/"two.bin").write_bytes(db["two"].tobytes());(tmp/"three.bin").write_bytes(db["conditional"].tobytes())
            for i in indices:
                stage,lo,hi=table[i];f=stored/f"four-{i:03d}.json"
                marked=results/f.name if results else None
                if marked and marked.exists():
                    raise ValueError(f"receipt exists for batch {i}; choose an empty destination or disjoint fresh IDs")
                start=time.monotonic();before=resource.getrusage(resource.RUSAGE_CHILDREN);cpu=time.process_time()
                got=replay.run(tmp,out,stage,lo,hi,db)
                if got["verified"]!=hi-lo:raise ValueError("four-qubit leaf remained open")
                raw=payload(out,stage,lo,hi,False)
                if f.read_bytes()!=raw:raise ValueError("four-leaf batch disagrees")
                after=resource.getrusage(resource.RUSAGE_CHILDREN)
                cost=time.process_time()-cpu+(after.ru_utime-before.ru_utime)+(after.ru_stime-before.ru_stime)
                row=dict(id=i,verified=hi-lo,output_sha256=sha256(raw).hexdigest(),cpu_seconds=round(cost,3),
                         wall_seconds=round(time.monotonic()-start,3));answers.append(row)
                if marked:
                    with tempfile.NamedTemporaryFile(mode="w",dir=results,delete=False) as tmp_receipt:
                        tmp_receipt.write(json.dumps(row)+"\n")
                    Path(tmp_receipt.name).replace(marked)
                print("four",i,stage,lo,hi,row["cpu_seconds"],flush=True)
        return answers


if __name__=="__main__":
    p=ArgumentParser();p.add_argument("--root",type=Path,required=True);p.add_argument("--stored",type=Path,required=True)
    p.add_argument("--make",action="store_true");p.add_argument("--shard",nargs=2,type=int,default=[0,1])
    p.add_argument("--ids",nargs="+",type=int);p.add_argument("--receipts",type=Path);a=p.parse_args()
    table=records(a.root);a.stored.mkdir(parents=True,exist_ok=True)
    if a.make:
        for i,(stage,first,last) in enumerate(table):
            target=a.stored/f"four-{i:03d}.json";raw=payload(a.root/"out",stage,first,last,True)
            if target.exists() and raw!=target.read_bytes():raise ValueError("original four-leaf record changed")
            target.write_bytes(raw)
        print(len(table),"four-qubit batches")
    else:
        if a.receipts:a.receipts.mkdir(parents=True,exist_ok=True)
        chosen=a.ids if a.ids is not None else range(a.shard[0],len(table),a.shard[1])
        check(a.root,chosen,a.stored,a.receipts)
