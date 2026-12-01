"""Clifford decoder for two independent commuting signed six-qubit Pauli checks.

Public interface: decode_branch((x1,z1,sign1),(x2,z2,sign2)). A signed Hermitian
is sign*i**popcount(x&z)*X**x*Z**z; both encoded checks are postselected at +1.
"""
import argparse
from fractions import Fraction
import json
from pathlib import Path

import numpy as np

N=6
DIM=1<<N
IDX=np.arange(DIM)
ROOTS=np.array([(1,0),(0,1),(-1,0),(0,-1)],dtype=np.int64)
TARGET=ROOTS[[sum(((x>>(2*j))&3)==3 for j in range(3)) for x in range(DIM)]]


def valid(p):
    return len(p)==3 and all(isinstance(a,(int,np.integer)) for a in p) and 0<=p[0]<64 and 0<=p[1]<64 and p[2] in (-1,1)


def commuting(p,q):
    return ((p[0]&q[1]).bit_count()+(p[1]&q[0]).bit_count())%2==0


def apply_pauli(p,v):
    x,z,sign=p
    ee=[((x&z).bit_count()+2*(z&j).bit_count()+2*(sign<0))%4 for j in range(DIM)]
    re,im=ROOTS[ee].T
    out=np.empty_like(v)
    out[IDX^x,0]=re*v[:,0]-im*v[:,1]
    out[IDX^x,1]=im*v[:,0]+re*v[:,1]
    return out


def apply_gate(gate,v):
    kind,*bits=gate
    a=1<<bits[0]
    out=v.copy()
    if kind=="H":
        left=IDX[(IDX&a)==0]
        out[left]=v[left]+v[left^a]
        out[left^a]=v[left]-v[left^a]
    elif kind=="Sdg":
        mask=(IDX&a)!=0
        out[mask,0]=v[mask,1]
        out[mask,1]=-v[mask,0]
    else:
        b=1<<bits[1]
        if kind=="CX":
            perm=IDX^np.where((IDX&a)!=0,b,0)
        elif kind=="SWAP":
            perm=IDX^np.where(((IDX&a)!=0)!=((IDX&b)!=0),a|b,0)
        else:
            raise ValueError("unknown gate")
        out[perm]=v
    return out


def conjugate(gate,p):
    x,z,sign=p
    kind,*bits=gate
    mask=1<<bits[0]
    xc,zc=bool(x&mask),bool(z&mask)
    if kind=="H":
        if xc and zc:sign=-sign
        if xc!=zc:x^=mask;z^=mask
    elif kind=="Sdg":
        if xc and not zc:sign=-sign
        if xc:z^=mask
    else:
        bm=1<<bits[1]
        xt,zt=bool(x&bm),bool(z&bm)
        if kind=="CX":
            if xc and zt and xt==zc:sign=-sign
            if xc:x^=bm
            if zt:z^=mask
        elif kind=="SWAP":
            if xc!=xt:x^=mask|bm
            if zc!=zt:z^=mask|bm
        else:
            raise ValueError("unknown gate")
    return x,z,sign


def product_signed(p,q):
    if not commuting(p,q):raise ValueError("Hermitian product requires commutation")
    x,z=p[0]^q[0],p[1]^q[1]
    ph=((p[0]&p[1]).bit_count()+(q[0]&q[1]).bit_count()-(x&z).bit_count()+2*(p[1]&q[0]).bit_count())%4
    assert ph in (0,2)
    return x,z,p[2]*q[2]*(1 if ph==0 else -1)


def gaussian_divide(a,b):
    ar,ai=a;br,bi=b
    n=br*br+bi*bi
    qr=(2*(ar*br+ai*bi)+n)//(2*n)
    qi=(2*(ai*br-ar*bi)+n)//(2*n)
    return (qr,qi),(ar-qr*br+qi*bi,ai-qr*bi-qi*br)


def primitive(rows):
    d=(0,0)
    for a in rows:
        b=tuple(map(int,a))
        while b!=(0,0):
            _,r=gaussian_divide(d,b);d,b=b,r
    if d==(0,0):
        return d,[(0,0)]*len(rows)
    re,im=d
    for candidate in ((re,im),(-im,re),(-re,-im),(im,-re)):
        if candidate[0]>0 and candidate[1]>=0:
            d=candidate
            break
    out=[]
    for a in rows:
        q,r=gaussian_divide(tuple(map(int,a)),d)
        assert r==(0,0)
        out.append(q)
    return d,out


def decode_branch(g,h):
    g,h=tuple(g),tuple(h)
    if not valid(g) or not valid(h) or g[:2]==(0,0) or h[:2]==(0,0) or g[:2]==h[:2] or not commuting(g,h):
        raise ValueError("expected two independent commuting six-qubit signed Hermitian Paulis")
    checks=[g,h]
    gates=[]; generator_row_operations=[]
    def enact(gate):
        nonlocal checks
        gates.append(gate)
        checks=[conjugate(gate,a) for a in checks]
    for pivot in range(2):
        x,z,s=checks[pivot]
        assert (x|z)&((1<<pivot)-1)==0
        for bit in range(pivot,N):
            mask=1<<bit
            if checks[pivot][0]&mask:
                if checks[pivot][1]&mask:enact(("Sdg",bit))
                enact(("H",bit))
        assert checks[pivot][0]==0
        first=next(bit for bit in range(pivot,N) if checks[pivot][1]>>bit&1)
        if first!=pivot:enact(("SWAP",first,pivot))
        for bit in range(pivot+1,N):
            if checks[pivot][1]>>bit&1:enact(("CX",bit,pivot))
        assert checks[pivot][:2]==(0,1<<pivot)
        if pivot==0 and checks[1][1]&1:
            checks[1]=product_signed(checks[1],checks[0])
            generator_row_operations.append({"after_gate_count":len(gates),"replace_second_by_second_times_first":True})
        if pivot==0:assert (checks[1][0]|checks[1][1])&1==0
    assert checks[0][:2]==(0,1) and checks[1][:2]==(0,2)
    value=(checks[0][2]<0)+2*(checks[1][2]<0)
    direct=TARGET+apply_pauli(h,TARGET)
    direct=direct+apply_pauli(g,direct)
    encoded=TARGET.copy()
    test=direct.copy()
    for gate in gates:
        encoded=apply_gate(gate,encoded)
        test=apply_gate(gate,test)
    mask=(IDX&3)==value
    assert np.all(test[~mask]==0) and np.array_equal(test[mask],4*encoded[mask])
    raw=encoded[mask]
    scale,small=primitive(raw)
    proj_norm=Fraction(int(np.sum(direct*direct)),16*64)
    nh=sum(gate[0]=="H" for gate in gates)
    assert Fraction(int(np.sum(raw*raw)),64*2**nh)==proj_norm
    bound=max(r*r+i*i for r,i in small)
    return {"signed_generators":[g,h],"signed_subgroup":[g,h,product_signed(g,h)],
            "bit_convention":"physical index x=32*x0+16*x1+8*x2+4*x3+2*x4+x5; gate bit 0 is x5",
            "circuit_in_order":gates,"generator_row_operations":generator_row_operations,
            "transformed_signed_generators":checks,"fixed_two_low_bits_value":value,
            "logical_index":"logical y=0..15 corresponds to transformed physical x=4*y+fixed_two_low_bits_value",
            "unnormalized_hadamard_count":nh,"raw_decoded_amplitudes":raw.tolist(),
            "common_gaussian_divisor":scale,"primitive_amplitudes":small,
            "max_primitive_entry_norm_squared":bound,"checked_65537_minor_budget":0<bound<256,
            "branch_probability":str(proj_norm)}


def parse_signed(value):
    x=value.split(",")
    if len(x)!=3:raise argparse.ArgumentTypeError("use x,z,sign")
    return tuple(int(z,0) for z in x)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--g",required=True,type=parse_signed)
    ap.add_argument("--h",required=True,type=parse_signed)
    ap.add_argument("--out",type=Path)
    args=ap.parse_args()
    r=decode_branch(args.g,args.h)
    s=json.dumps(r,indent=2)+"\n"
    if args.out:args.out.write_text(s)
    else:print(s,end="")
