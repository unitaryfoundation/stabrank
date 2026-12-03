"""Assemble the actual six-qubit witnesses for the negative XX sector and exhaust its seven-qubit rays."""
from hashlib import sha256
import json
import numpy as np
from reduce_transverse_frontier import Sieve
from shared_six_census import CASES, OUT, known, physical_ids
from two_check_incidence import classify


REQUIRED=(43,133,139,208,211,361,384,394,767,820,842,848,914,926,930,941,950,958,963,978)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def run():
    absent=set(REQUIRED)-known()
    if absent:raise ValueError(f"unproved required orbits {sorted(absent)}")
    origin={i:[] for i in REQUIRED};canonical=physical_ids()
    for r in json.loads((OUT/"two-check-direct-incidence.json").read_text()):
        i=canonical[classify(*r["signed_measured_generators"])[0]]
        if i in origin:origin[i].append(dict(direct_five_qubit_descendants=r))
    for case in CASES:
        name=f"shared-{case}-physical-code-ids.npz"
        with np.load(OUT/name,allow_pickle=False) as a:
            for i in REQUIRED:
                matches=np.flatnonzero((a["id"]==i)&(a["status"]==6))
                if len(matches):
                    j=matches[0]
                    origin[i].append(dict(six_or_higher_recovery=[int(a["measured"]),int(a["q"][j])],
                                          logical_incidence=name))
    for i in REQUIRED:
        quick=OUT/f"quick-six-o{i}-proof.json";paired=OUT/f"review-projection-six-pair-o{i}-audit.json"
        if quick.exists() and json.loads(quick.read_text())["rank_at_least_six"]:
            record=json.loads(quick.read_text())
            files=[quick,OUT/f"quick-six-o{i}-bans.bin",*(OUT/f"quick-six-o{i}-batch-{s}-{n}-{c}.npz" for s,n,c in record["batches"])]
            if "sparse_span_evidence" in record:files.append(OUT/record["sparse_span_evidence"])
            origin[i].append(dict(direct_dictionary={p.name:digest(p) for p in files}))
        if paired.exists():
            prefix=f"review-projection-six-pair-o{i}"
            files=[OUT/f"{prefix}{end}" for end in (".json","-audit.json","-witness.tsv","-initial-bans.bin")]
            pair=json.loads(files[0].read_text())
            for s,n,c in pair["source_single_ban_batches"]:files.append(OUT/f"quick-six-o{i}-batch-{s}-{n}-{c}.npz")
            origin[i].append(dict(pair_dictionary={p.name:digest(p) for p in files}))
        if not origin[i]:raise ValueError(f"rank certificate has no bound source for class {i}")
    sieve=Sieve()
    select=np.isin(sieve.classes,REQUIRED)
    counts={i:int(np.sum(sieve.classes==i)) for i in REQUIRED}
    if sum(counts.values())!=int(select.sum()):raise ValueError("incomplete label selection")
    result=sieve.single(REQUIRED)
    if result!={"product_only":True,"complete_product_ray_count":31152}:raise ValueError(result)
    data=dict(physical_signed_measurement=66816,logical_core_bits=[0,1,2],
              signed_seven_measurements=32766,logical_dictionary=81284860800,
              forbidden_signed_labels=int(select.sum()),class_multiplicities=counts,
              six_qubit_rank_sources=origin,complete_result=result,
              exact_product_six_supports=256,liftable_product_supports=0,
              inputs={p.name:digest(p) for p in (OUT/"shared-transverse-native-single-labels.npz",
                  OUT/"shared-transverse-product.json",OUT/"review-projection-transverse-product.json",
                  OUT/"two-check-direct-incidence.json",OUT/"review-projection-classified-physical.json")})
    (OUT/"shared-transverse-certified.json").write_text(json.dumps(data,indent=2)+"\n")
    print("measured -XX",int(select.sum()),"forbidden labels",result,flush=True)


if __name__=="__main__":run()
