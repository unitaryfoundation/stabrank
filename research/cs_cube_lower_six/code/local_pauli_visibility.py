"""Test visibility of fewer than four terms in the low-probability local X sector."""
from functools import lru_cache
import json
from two_full_terms import ORBITS, RAW, TARGET, pack, unpack


def times(code, scalar):
    a,b = scalar
    return pack(tuple((a*c-b*d, a*d+b*c) for c,d in unpack(code)))


@lru_cache(maxsize=None)
def pair_sums(a,b,conjugate):
    unit = (1,-1) if conjugate else (1,1)
    A = [times(x,unit) for x in ORBITS[a]]
    B = [times(x,unit) for x in ORBITS[b]]
    return {x+y for x in A for y in B}


def main():
    records = []
    for i in range(3):
        first = [a for a in range(3) if a != i]
        lhs = pair_sums(*first,True)
        for j in range(48):
            if ORBITS[i] != ORBITS[j]:
                continue
            second = [a for a in range(3*(j//3),3*(j//3)+3) if a!=j]
            rhs = pair_sums(*second,False)
            hits = sum(2*TARGET-x in rhs for x in lhs)
            records.append([i,j,len(lhs),len(rhs),hits])
    # A synthetic sum built by selecting one actual element of every orbit.
    a,b = 0,1
    ctrl = times(pack(RAW[a])+pack(RAW[b]),(2,0))
    L = pair_sums(a,b,True)
    R = pair_sums(a,b,False)
    assert any(ctrl-x in R for x in L)
    print(json.dumps(dict(compatible_shared_choices=len(records), hits=sum(r[-1] for r in records),
                          records=records, positive_control=True),indent=2))

if __name__=="__main__":
    main()
