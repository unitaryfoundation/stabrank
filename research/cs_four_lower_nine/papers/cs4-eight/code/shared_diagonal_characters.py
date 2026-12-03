"""Necessary first-four-qubit character and recovering-measurement lift tests."""

from collections import defaultdict,Counter
from functools import cache
from itertools import combinations_with_replacement
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np

from shared_diagonal_lifts import q2_pairs
from two_copy_cut import stabilizers
from two_cut_flat_census import make_pauli_masks

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'out'


def killing_codes():
    data=np.load(OUT/'review-projection-physical-m4.npz')
    encoded=data['killing']
    source=encoded[np.all((encoded&0xf0f0)==0,axis=1)]
    small=(source&15)|((source>>4)&240)|((source>>8)&256)
    # A nonidentity physical Pauli alone also kills any three sharers.
    double={tuple(sorted(map(int,k))) for k in small}
    codes=sorted(double)+[(p,) for p in range(1,512) if p!=256]
    codes_for=[0]*512
    for i,labels in enumerate(codes):
        for p in labels:codes_for[p]|=1<<i
    return codes_for,len(double)


def groups_and_lifts(small,sector):
    u0=np.array([(x&1)*((x>>1&1)+(x>>2&1)) for x in range(8)])
    phase=np.array([(x>>2&1)*(1+2*(x&1)) for x in range(8)])
    target=(u0+sector*phase)%4
    pairs,_=q2_pairs(small,target)
    pool=sorted({a for p in pairs for a in p})
    x=np.arange(8)
    def phys_index(s):
        return (x&3)|(((x&1)^s)<<2)|((x&4)<<1)
    low,high=phys_index(sector),phys_index(1-sector)
    all4=stabilizers(4)
    lookup={v.tobytes():i for i,v in enumerate(all4)}
    # Use actual physical order x<<4 | z. make_pauli_masks uses that order.
    pauli4=make_pauli_masks(all4)
    codes,ncodes=killing_codes()
    fp=0
    for k in (0,2):
        for u,v,sign in json.loads((OUT/'local-symmetry.json').read_text())['forbidden_as_shared_in_eight']:
            p=((u<<k)<<4)|(v<<k)|(256*int(sign<0))
            fp|=1<<p
    # The two physical sharers are in sector 1-s.
    shared=5|(256*(1-sector))
    measured=shared^256
    commutes=sum(1<<p for p in range(512) if not (((p>>4)&5).bit_count()%2))
    @cache
    def flags(subgroup):
        out=0
        for p in range(512):
            if subgroup>>p&1:out|=codes[p]
        return out
    choices={}
    for a in pool:
        states=set()
        # Every Pauli translate in the other sector, modulo phase. The
        # computational Pauli signs depend only on its Z-mask.
        for shift in range(8):
            for z in range(8):
                opposite=np.where(small[a,x^shift]==4,4,
                       (small[a,x^shift]+2*np.array([int(t&z).bit_count()%2 for t in x]))%4)
                physical=np.full(16,4,dtype=np.uint8)
                physical[low]=small[a]
                physical[high]=opposite
                root=np.flatnonzero(physical!=4)[0]
                physical=np.where(physical==4,4,(physical.astype(int)-int(physical[root]))%4).astype(np.uint8)
                index=lookup[physical.tobytes()]
                subgroup=pauli4(index)&commutes
                assert subgroup.bit_count()==7
                states.add(subgroup)
        assert len(states)==8
        choices[a]=[]
        for sub in sorted(states):
            mask=flags(sub)
            if mask & codes[shared]:continue
            choices[a].append((sub&fp,mask))
    return pairs,choices,ncodes


def compatible(rays,choices):
    # Any completion violates the actual physical constraints if these
    # commuting subgroups already contain a forbidden set.
    data=sorted((choices[a] for a in rays),key=len)
    def visit(i,once,twice,single):
        if i==6:return True
        for f,k in data[i]:
            if f&single or k&twice:continue
            if visit(i+1,once|k,twice|(once&k),single|f):return True
        return False
    return visit(0,0,0,0)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    small=stabilizers(3)
    records=[]
    for sector in (0,1):
        pairs,choices,ncodes=groups_and_lifts(small,sector)
        # Pair ordering amongst the three spectator groups has no
        # effect on the tests confined to the first four physical qubits.
        survivors=[]
        for ids in combinations_with_replacement(range(15),3):
            selected=tuple(i for k in ids for i in pairs[k])
            if compatible(selected,choices):
                survivors.append(ids)
        records.append({'measured_sector':sector,'local_two_Pauli_recovering_codes':ncodes,
            'input_pair_order':pairs,'individual_lift_counts':dict(sorted(Counter(map(len,choices.values())).items())),
            'pair_multisets_tested':680,'surviving_pair_multisets':survivors,'survivor_count':len(survivors)})
        print('sector',sector,'codes',ncodes,'surviving',len(survivors),flush=True)
    result={'scope':'first four physical qubits, diagonal control parity, six logical product-type survivors',
            'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'records':records}
    args.out.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
