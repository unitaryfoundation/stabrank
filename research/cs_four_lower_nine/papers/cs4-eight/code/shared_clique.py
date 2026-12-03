"""Unrestricted pair graph on the complete 6,336-ray conditional dictionary."""
from itertools import combinations
import json
import numpy as np
from shared_local_anchor import OUT, expand, logical_maps, pair_measurements


def labels_as_bitsets(groups):
    incidence=[0]*32768
    for j,row in enumerate(groups):
        one=1<<j
        for q in row: incidence[int(q)] |= one
    return incidence


def max_cliques(graph,depth_bound=6):
    counts=[0]*(depth_bound+1)
    examples=[]
    def visit(live,prefix):
        counts[len(prefix)]+=1
        if len(prefix)==depth_bound:
            if len(examples)<3:examples.append(prefix)
            return
        while live:
            bit=live & -live
            j=bit.bit_length()-1;live^=bit
            visit(live & graph[j],prefix+[j])
    visit((1<<len(graph))-1,[])
    return counts,examples


if __name__=="__main__":
    pool=OUT/"logical-pool-d0t1s1-68f4337db20817f2-cut160.npz"
    with np.load(pool,allow_pickle=False) as a:gens=a["generators"]
    counted=[]
    for k in range(8):
        per_k=[json.loads(l) for l in (OUT/f"{pool.stem}-k{k}.jsonl").read_text().splitlines()]
        candidates=sum(v["hits"] for v in per_k)
        if candidates!=sum(len(v["high"]) for v in per_k):raise ValueError("a low-score ray was omitted")
        counted.append(candidates)
    if len(gens)!=6336 or sum(counted)!=len(gens):raise ValueError("wrong conditional dictionary")
    groups=expand(gens)
    convert,_=logical_maps()
    codes=pair_measurements(convert)
    incidence=labels_as_bitsets(groups)
    forbidden=incidence.copy()
    for a,b,c in codes.tolist():
        conflict=incidence[a] | incidence[b] | incidence[c]
        forbidden[a]|=conflict;forbidden[b]|=conflict;forbidden[c]|=conflict
    mask=(1<<len(gens))-1
    adjacency=[]
    for j,g in enumerate(groups):
        rejected=0
        for p in g:rejected|=forbidden[int(p)]
        if not (rejected>>j)&1:raise ValueError("self incompatibility")
        adjacency.append(mask^rejected)
    degrees=[x.bit_count() for x in adjacency]
    counts,example=max_cliques(adjacency)
    if 2*counts[2]!=sum(degrees):raise ValueError("mismatched graph degrees")
    record={"physical_rays":len(gens),"rank_five_double_projections":len(codes),
        "survivors_by_support_dimension":counted,
        "largest_degree":max(degrees),"cliques_by_size_including_empty":counts,
        "six_clique_examples":example}
    (OUT/"logical-local-x-complete-graph.json").write_text(json.dumps(record,indent=2)+"\n")
    print(record)
