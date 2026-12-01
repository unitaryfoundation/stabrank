"""Stream exact original support parametrizations or weighted rephased orbits."""
from math import comb
from pathlib import Path
import sys

CODE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(CODE))
from rotation_orbit_support import affine_supports,support_orbits


def support_input(m,orbit,output):
    if orbit:
        records=list(support_orbits(m))
    else:
        records=[(mask,coords,1) for mask,coords in sorted(affine_supports(m))]
    metadata=[]
    print(m,int(orbit),len(records),file=output)
    for mask,(a,basis),weight in records:
        k=len(basis)
        if orbit and k==2*m:
            chars=[]
            for w in range(m+1):
                physical=sum(1<<(2*j) for j in range(w))
                l=sum(((physical&b).bit_count()%2)<<j for j,b in enumerate(basis))
                chars.append((l,comb(m,w)*3**w))
        else:
            chars=[(l,1) for l in range(1<<k)]
        print(k,a,weight,len(chars),*basis,*(x for row in chars for x in row),file=output)
        metadata.append((mask,a,basis,weight))
    return metadata


if __name__=='__main__':
    if len(sys.argv)!=3 or sys.argv[2] not in ('direct','orbits'):
        raise SystemExit('Usage: supports.py 2|3 direct|orbits')
    support_input(int(sys.argv[1]),sys.argv[2]=='orbits',sys.stdout)
