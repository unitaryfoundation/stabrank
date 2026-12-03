"""Portable finite certificate for the unrestricted complex stabilizer rank of four controlled-S states."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import random
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from zipfile import ZipFile
import numpy as np

HERE=Path(__file__).resolve().parent
SEED=20261202
CASES={"d3t0s0":(321,293752),"d4t0s0":(2741,30224584)}


def load_json(f):
    return json.loads(f.read_text())


def require(test,msg):
    if not test:raise ValueError(msg)


def unpack(folder):
    index=load_json(HERE/"assets/sources-r2.json")
    for a in index["archives"]:
        source=HERE/"assets"/a["name"]
        require(sha256(source.read_bytes()).hexdigest()==a["sha256"],source)
        expected={row["path"]:row for row in index["files"] if row["archive"]==a["name"]}
        with ZipFile(source) as z:
            require(set(z.namelist())==set(expected) and len(z.namelist())==len(expected),"archive member coverage")
            for name,row in expected.items():
                dest=(folder/name).resolve()
                require(dest.is_relative_to(folder),"unsafe archive member")
                raw=z.read(name);require(len(raw)==row["bytes"] and sha256(raw).hexdigest()==row["sha256"],name)
                dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(raw)
    return folder/"research/problems/cs4-eight"


def command(args,log=None):
    start=time.monotonic();out=subprocess.run(list(map(str,args)),check=False,capture_output=True,text=True)
    if out.returncode:
        sys.stderr.write(out.stdout[-1800:]+out.stderr[-2400:]);raise RuntimeError(f"failed with status {out.returncode}: {args}")
    if log is not None:log.write_text(out.stdout+out.stderr)
    print("checked",Path(str(args[1] if args[0]==sys.executable else args[0])).name,
          f"{time.monotonic()-start:.2f}s",flush=True)
    return out.stdout


def check_upper():
    # Four times the unnormalised target is an integer sum of nine products.
    r=(1,1j,-1,-1j);s=(1+1j,1-1j,-4)
    def cols(a):
        v=(a&3)==3;w=(a>>2)==3
        return (1,(-1)**(v+w),int(v and w))
    for x in range(256):
        a,b=cols(x&15),cols(x>>4)
        value=sum(s[i]*s[j]*a[i]*b[j] for i in range(3) for j in range(3))
        require(value==4*r[((x&(x>>1))&85).bit_count()%4],"nine-term coordinate")
    return 256


def check_partition():
    by_case={}
    for case,(n,mass) in CASES.items():
        paths=sorted((HERE/"diagonal/batches").glob(f"{case}-*.json"));require(len(paths)==(n+63)//64,"batch count")
        records=[]
        for i,f in enumerate(paths):
            require(f.name==f"{case}-{i:02d}.json","missing or repeated batch id")
            rows=load_json(f);require([r[0] for r in rows]==list(range(64*i,min(n,64*(i+1)))),"batch geometry")
            records+=rows
        require(len(records)==n and sum(r[1] for r in records)==mass,"orbit mass")
        require(all(len(r)==6 and r[1]>0 and r[2] in (1,2,4,8,16,32,64,128)
                    and ((r[2]<32 and r[4]==-1) or (r[2]>=32 and 0<=r[4]<=2048))
                    and len(r[5])==64 for r in records),"inconsistent terminal status")
        by_case[case]=paths
    return by_case


def check_manifests(topic):
    import leaf_batches
    stored=HERE/"diagonal/batches"
    geometries=leaf_batches.records(topic)
    require(len(geometries)==224 and sum(b-a for _,a,b in geometries)==111353,"four-qubit partition")
    for i,(stage,a,b) in enumerate(geometries):
        raw=leaf_batches.payload(topic/"out",stage,a,b,False)
        require(raw==(stored/f"four-{i:03d}.json").read_bytes(),"incorrect leaf amplitudes or batch indices")
    names={p.name:p for p in stored.glob("*.json")}
    manifest=load_json(HERE/"batches.json")["batches"]
    require(len(manifest)==len(names)==273 and len({r["id"] for r in manifest})==273,"complete platform partition")
    for entry in manifest:
        name=entry["id"]+".json";p=names[name]
        require(entry["output"]=="research/cs_four_lower_nine/diagonal/batches/"+name,"batch path")
        require(sha256(p.read_bytes()).hexdigest()==entry["sha256"],"modified archive batch "+name)
        doc=load_json(p)
        params=({k:doc[k] for k in ("stage","first","end_exclusive")} if isinstance(doc,dict) else
                dict(sector=name.split("-")[0],first=doc[0][0],end_exclusive=doc[-1][0]+1))
        require(entry["params"]==params,"incorrect physical parameters for "+name)
    summary=load_json(topic/"out/diagonal-three-four-final.json")
    allowed={"native support below 128/6","outside full modular span","all clique spans excluded"}
    for case,paths in check_partition().items():
        part=summary[case];raw=(topic/"out"/part["terminal_file"]).read_bytes()
        require(sha256(raw).hexdigest()==part["terminal_sha256"],"original per-anchor census")
        origins=[json.loads(line) for line in raw.splitlines()]
        compare=[[r[k] for k in ("id","orbit_size","native_support","score","candidates")] for r in origins]
        require(compare==[r[:5] for path in paths for r in load_json(path)],"offline and original ray lists differ")
        counts=Counter(r["disposition"] for r in origins)
        require(set(counts)<=allowed and counts==part["terminal_histogram"],"undecided or viable six-column support")
    return geometries


def rank_six_inputs(topic,full):
    out=topic/"out";code=topic/"code"
    from anchor_census import generated
    from diagonal_five_replay import TRIPLES
    from seven_sector_classes import fast_keys
    from six_upper_screen import projected_slice,ROOTS
    phys=load_json(out/"physical-two-code-census.json")["orbits"]
    bases=np.asarray([r["generators"] for r in phys]);keys=fast_keys(*bases.T);mapping={int(k):i for i,k in enumerate(keys)}
    independently_numbered=load_json(out/"review-projection-two-check-orbit-certificates.json")["physical_orbits"]
    ordered=sorted(independently_numbered,key=lambda r:r["id"])
    require([r["id"] for r in ordered]==list(range(1189)) and
            np.array_equal(keys,fast_keys(*np.array([r["physical_signed_checks"] for r in ordered]).T)),
            "physical class numbering between independent implementations")
    target=ROOTS[[((j&(j>>1))&85).bit_count()%4 for j in range(256)]]
    covered=set()
    for k,basis in enumerate(TRIPLES):
        if full:command([sys.executable,code/"diagonal_five_replay.py",k])
        rec=load_json(out/f"diagonal-five-direct-{k}-c60.json")
        require(rec["rank_at_least_six"] and tuple(rec["physical_signed_three"])==basis,"five-qubit premise")
        v=projected_slice(target,8,basis)
        require(rec["physical_affine_target"]==[[int(z.real),int(z.imag)] for z in v],"wrong physical five-qubit target")
        g=generated(8,basis)[1:];pairs=np.array([(a,b) for j,a in enumerate(g) for b in g[j+1:]])
        covered.update(mapping[int(x)] for x in fast_keys(*pairs.T))
    for case in CASES:
        f=next(x for x in out.glob(f"seven-real-{case}-*.json") if load_json(x).get("admissible_rays")==CASES[case][1])
        require(set(load_json(f)["classes"])<=covered,"rank-six sources fail to cover single bans")
    return sorted(covered)


def build_small(topic,work):
    code=topic/"code";out=topic/"out"
    for src,dest,inc in ((code/"four_fast.cpp",work/"four_fast",[]),(code/"four_sparse_oracle.cpp",work/"four_sparse_oracle",[]),
            (code/"logical_dictionary.cpp",work/"logical_dictionary_score",[]),(code/"five_small.cpp",work/"five_small",[]),
            (out/"review-projection-four-spans.cpp",work.parent/"cs4-review-four-spans",[]),
            (out/"review-projection-five-all-pairs.cpp",work.parent/"cs4-review-five-all-pairs",["-I",code])):
        command(["c++","-std=c++17","-O3",*inc,src,"-o",dest])
    chart=topic/"release_candidate/sectors/four_tables.npz"
    with np.load(chart,allow_pickle=False) as a:
        (work/"four-fast-tables.bin").write_bytes(a["two"].tobytes())
        (work/"three-conditional-tables.bin").write_bytes(a["conditional"].tobytes())
        phase=a["phase"];require(phase.shape==(36720,16),"four-qubit phase dictionary")
        group=np.frombuffer(a["two"].tobytes()[-36720*30:],dtype="<u2").reshape(36720,15)
        np.savez_compressed(work/"small-four-physical-dictionary.npz",phase=phase,group=group)


def no_share_and_transverse(topic,work):
    out=topic/"out";code=topic/"code";py=sys.executable
    command([py,out/"review-projection-no-share-audit.py"])
    r=load_json(out/"review-projection-no-share-audit.json")
    require(r["upper"]==36704 and r["lower"]==36864 and len(r["nonpositive"])==4,"no shared Pauli bound")
    command([py,code/"local_symmetry.py"])
    command(["c++","-O3","-std=c++17",code/"logical_dictionary.cpp","-o",work/"logical-local"])
    mask=out/"shared-logical-local2-d0t1s1.bin";zero=work/"local-zero.bin";zero.write_bytes(bytes(65536))
    candidates=set()
    for k in range(8):
        dest=work/f"local-chart-{k}.jsonl"
        census=command([work/"logical-local","7",k,mask,dest,"0","-1",zero,"0"])
        rows=[json.loads(l) for l in dest.read_bytes().splitlines()]
        require([r["unit"] for r in rows]==list(range(int(census.split()[3]))),"missing local support chart")
        for r in rows:
            require(r["hits"]==len(r["high"]),"unlisted eligible vertex")
            candidates.update(tuple(x[1:]) for x in r["high"])
    with np.load(out/"logical-pool-d0t1s1-68f4337db20817f2-cut160.npz",allow_pickle=False) as f:
        require(len(candidates)==6336 and candidates==set(map(tuple,f["generators"])),"local vertex dictionary")
    command(["c++","-O3","-std=c++17",out/"review-projection-local-x-graph.cpp","-o",work.parent/"cs4-review-local-x-seven-graph"])
    command([py,out/"review-projection-local-x-graph.py"])
    local=load_json(out/"review-projection-local-x-seven-graph.json")
    require(local["vertices"]==6336 and local["triangles"]==0,"local shared triple")
    command(["c++","-O3","-std=c++17",out/"review-projection-seven-schmidt.cpp","-o",work.parent/"cs4-review-seven-schmidt"])
    command([py,out/"review-projection-transverse-final.py","--cores-only"])
    command([py,out/"review-projection-transverse-final.py"])
    command([py,out/"review-projection-transverse-product.py"])
    command([py,code/"pure_z_shared_cover.py"])
    r=load_json(out/"pure-z-shared-cover.json")
    require(r["excluded_shared"]==130584 and r["remaining_signed_by_copy_weight"]=={"2":108,"3":216,"4":162},"pure-Z coverage")


def diagonal(topic,work,mode):
    from diagonal_portable import batch,compile_all,cover,prepare
    expected=check_partition();code=topic/"code";py=sys.executable
    compile_all();build_small(topic,work)
    parents=rank_six_inputs(topic,True)
    sampled=[];rng=random.Random(SEED)
    direct={}
    for case,files in expected.items():
        output=work/"fresh-direct"
        command([py,code/"diagonal_leaf_replay.py",case,"--output",output])
        rec=load_json(output/case/"receipt.json")
        direct[case]=rec
        reference={"d3t0s0":(1651,1572,79,"681a7b61a8251cfa85d35fadc17bb5c175a1b3e82f02d0287f1ccf6afda1ea2a"),
                   "d4t0s0":(1264,1190,74,"4cb149dd20d4c9c936fe96125842f40efb66850acf3a32857242d6e2de34386e")}[case]
        require((rec["fresh"],rec["finish_four_calls"],rec["empty_dictionary"],rec["result_sha256"])==reference
                and rec["expected"]==rec["fresh"] and rec["case"]==case
                and all(rec[k]==0 for k in ("resumed","open","duplicate","missing")),"fresh direct coverage")
        fold,gc,rec=prepare(case,output/case/"certified-groups.npz")
        cover(case,fold,rec)
        chosen=range(len(files)) if mode in ("diagonal","full") else sorted(rng.sample(range(len(files)),2))
        for i in chosen:
            lo=64*i;hi=min(lo+64,CASES[case][0])
            got=batch(case,lo,hi,fold,gc);require(got==files[i].read_bytes(),f"batch replay {case}/{i}")
            sampled.append([case,i,sha256(got).hexdigest()])
    return dict(verified_rank_six_parent_classes=parents,recomputed_diagonal_batches=sampled,fresh_direct=direct)


def main(folder,mode,leaf_jobs=1):
    import leaf_batches
    root=folder.resolve();topic=unpack(root);code=topic/"code";py=sys.executable
    work=root/"scratch/cs4-calibration";work.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(code));print("seed:",SEED,flush=True)
    result=dict(mode=mode,upper_coordinates=check_upper(),seed=SEED)
    if mode=="extract":
        print("proof and complete local references:",topic/"out/exact-nine-proof.md",flush=True)
        return result
    if mode=="independent":
        command([py,code/"anchor_sector_replay.py","--work",root/"independent"])
        result["independent_terminal"]=load_json(root/"independent/result.json")
        return result
    if mode=="components":
        no_share_and_transverse(topic,work)
        return result
    check_manifests(topic)
    if mode=="diagonal":
        result.update(diagonal(topic,work,mode))
        return result
    with ThreadPoolExecutor(max_workers=4) as extra:
        prec=HERE/"prerequisite/verify_challenge/cert_cs_four_lower_eight.py"
        lower=extra.submit(command,[py,prec],root/"lower-eight.log")
        dd=extra.submit(command,[py,HERE/"dd/verify.py","--mode","full","--work",root/"dd"],root/"dd.log")
        sector=extra.submit(command,[py,topic/"release_candidate/sectors/verify_sectors.py","--root",topic,
                "--full-children","--four-sample","2","--output",root/"physical-sectors.json"])
        pure_diagonal=extra.submit(diagonal,topic,work,mode)
        proof_root=topic/"release_candidate"
        transferred=extra.submit(command,[py,HERE/"sector_sources.py","--root",topic,"--output",root/"extra-source-ranks.json"])
        local_inputs=extra.submit(command,[py,proof_root/"local/verify_local.py","--root",topic,
                                          "--jobs","4","--output",root/"local-sources.json"])
        with ZipFile(proof_root/"two-check/inputs.zip") as z:
            for name in ("review-projection-two-check-orbit-certificates.json","review-projection-physical-rank-at-most-four.npz"):
                require(z.read(name)==(topic/"out"/name).read_bytes(),"different physical classification in two components")
        command([py,proof_root/"two-check/verify_two.py","--mode","full","--output",root/"two-checks.json"])
        command([py,proof_root/"transverse/verify_sources.py","--root",topic,
                 "--check-tables","--jobs","2","--output",root/"transverse-sources.json"])
        sector.result();transferred.result();local_inputs.result()
        result["physical_sectors"]=load_json(root/"physical-sectors.json")["registered_files"]
        result["transverse_source_classes"]=len(load_json(root/"transverse-sources.json")["six"])
        result["extra_six_qubit_classes"]=sorted(map(int,load_json(root/"extra-source-ranks.json")["extra_six_qubit_sources"]))
        # Registered source checkers finish before working copies of these reports are regenerated.
        no_share_and_transverse(topic,work)
        attached=proof_root/"dd";attached.mkdir(exist_ok=True)
        shutil.copyfile(HERE/"dd/inputs.zip",attached/"inputs.zip")
        command([py,code/"anchor_global_interfaces.py"])
        exact=load_json(topic/"out/anchor-global-interfaces.json")
        require(exact["exact_dd_terminal"]["disjoint_inconsistent_systems"]==12906,"Gaussian-rational terminal")
        command([py,topic/"out/review-projection-sector-ledgers.py"])
        check_manifests(topic)
        result.update(pure_diagonal.result())
        chosen=range(224) if mode=="full" else sorted(random.Random(SEED+1).sample(range(224),2))
        if mode=="full" and leaf_jobs>1:
            # Each worker uses its own binaries and empty temporary directory. IDs are disjoint.
            receipts=root/"full-four-batches"
            receipts.mkdir()
            with ThreadPoolExecutor(max_workers=leaf_jobs) as workers:
                jobs=[workers.submit(command,[py,HERE/"leaf_batches.py","--root",topic,"--stored",HERE/"diagonal/batches",
                      "--shard",j,leaf_jobs,"--receipts",receipts],root/f"four-shard-{j}.log") for j in range(leaf_jobs)]
                for job in jobs:job.result()
            rows=[load_json(receipts/f"four-{i:03d}.json") for i in chosen]
            require(len(list(receipts.glob("*.json")))==224 and all(
                r["id"]==i and r["output_sha256"]==sha256((HERE/f"diagonal/batches/four-{i:03d}.json").read_bytes()).hexdigest()
                and r["verified"]==load_json(HERE/f"diagonal/batches/four-{i:03d}.json")["rank_at_least_five"]
                for i,r in zip(chosen,rows)),"fresh four-qubit shard coverage")
            result["recomputed_four_qubit_batches"]=rows
        else:
            result["recomputed_four_qubit_batches"]=leaf_batches.check(topic,chosen,HERE/"diagonal/batches")
        result["four_qubit_workers"]=leaf_jobs if mode=="full" else 1
        require("CERTIFIED chi(CS^4) >= 8" in lower.result().splitlines(),"lower-eight prerequisite")
        dd.result()
    return result


if __name__=="__main__":
    if sys.flags.optimize:sys.exit("Assertions must be enabled.")
    ap=ArgumentParser();ap.add_argument("--mode",choices=("attested","diagonal","full","components","independent","extract"),default="attested")
    ap.add_argument("--work",type=Path);ap.add_argument("--receipt",type=Path)
    ap.add_argument("--leaf-jobs",type=int,default=1,help="full mode only: disjoint fresh four-qubit shards")
    opt=ap.parse_args()
    if not 1<=opt.leaf_jobs<=224 or (opt.mode!="full" and opt.leaf_jobs!=1):
        ap.error("--leaf-jobs must be 1..224, and values above one require --mode full")
    start=time.monotonic()
    if opt.mode=="extract" and not opt.work:ap.error("use --work with an empty destination for extraction")
    if opt.work:
        opt.work.mkdir(parents=True,exist_ok=True);require(not any(opt.work.iterdir()),"use a fresh empty work directory")
        result=main(opt.work,opt.mode,opt.leaf_jobs)
    else:
        with tempfile.TemporaryDirectory(prefix="cs-four-nine-") as d:result=main(Path(d),opt.mode,opt.leaf_jobs)
    r=resource.getrusage(resource.RUSAGE_SELF);c=resource.getrusage(resource.RUSAGE_CHILDREN)
    result.update(wall_seconds=round(time.monotonic()-start,3),cpu_seconds=round(r.ru_utime+r.ru_stime+c.ru_utime+c.ru_stime,3))
    if opt.receipt:opt.receipt.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,separators=(",",":")))
    if opt.mode in ("attested","full"):print("CERTIFIED chi(CS^4) >= 9")
