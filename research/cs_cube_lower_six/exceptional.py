"""Exceptional pair: complete coefficient set followed by stabilizer contractions."""
from fractions import Fraction
from functools import lru_cache
from itertools import combinations
from math import gcd, lcm
import subprocess
import numpy as np
from decoder import primitive
from single_pauli import local_stabilizers

def hyperplanes():
    rays = local_stabilizers()
    triples = rays[np.array(list(combinations(range(60), 3)))]
    def det(a):
        u,v,w = a.transpose(1, 2, 0)
        return u[0]*(v[1]*w[2]-v[2]*w[1])-u[1]*(v[0]*w[2]-v[2]*w[0])+u[2]*(v[0]*w[1]-v[1]*w[0])
    normals = np.column_stack([(-1)**i * det(triples[:, :, [j for j in range(4) if j != i]])
                               for i in range(4)])
    normals = normals[np.any(normals, axis=1)]
    assert len(normals) == 33300
    # Projective normalization by conjugating the first nonzero entry and clearing its content.
    p = normals[np.arange(len(normals)), np.argmax(normals != 0, axis=1)]
    integral = normals*p.conj()[:,None]
    coords = np.column_stack((integral.real, integral.imag)).astype(np.int64)
    coords //= np.gcd.reduce(abs(coords), axis=1)[:,None]
    distinct = np.unique(coords,axis=0)
    return distinct[:,:4]+1j*distinct[:,4:]


def columns():
    k = np.array([sum(((x >> (2*j)) & 3)==3 for j in range(3)) for x in range(64)])
    return np.column_stack((1j**k,np.ones(64),(-1)**k))


def contract(record,logical=2):
    cols=columns()
    idx=np.arange(64)
    if record.get('pauli'):
        x,z,sg=record['pauli']
        phase=np.array([sg * 1j**(((x&z).bit_count()+2*(a&z).bit_count())%4) for a in range(64)])
        cols=cols+(phase[:,None]*cols)[idx^x]
        assert not np.any(cols[:,record['annihilate']])
    for kind,a,b in record['circuit']:
        bit=1<<a
        if kind=='H':
            l=idx[(idx&bit)==0]; r=l^bit
            plus=cols[l]+cols[r]; minus=cols[l]-cols[r]
            cols[l]=plus; cols[r]=minus
        elif kind=='S':
            cols[(idx&bit)!=0]*=1j
        else:
            assert kind=='CX'
            cols=cols[idx^np.where(idx&bit,1<<b,0)]
        assert np.max(abs(cols.real))+np.max(abs(cols.imag)) < 2**29
    width=1<<logical
    start=width*record['outcome']
    return cols[start:start+width]


def ratio(a,b):
    nr,ni,dr,di=map(int,(a.real,a.imag,b.real,b.imag))
    n=dr*dr+di*di
    r=nr*dr+ni*di; i=ni*dr-nr*di
    g=gcd(gcd(abs(r),abs(i)),n)
    return (r//g,i//g,n//g)


def constraint(normals,record):
    out=contract(record)
    if not np.any(out[:,3-record['annihilate']]):
        return None
    # sum of integral products; all intermediates fit in the integer-exact range of binary64.
    assert np.max(abs(out.real)+abs(out.imag))*np.max(abs(normals.real)+abs(normals.imag))*4<2**50
    ab=normals @ out[:,[0,3-record['annihilate']]]
    if np.any((ab[:,0]==0)&(ab[:,1]==0)):
        return None
    return {ratio(a,b) for a,b in ab if b}


def conjugate(z):
    return (z[0],-z[1],z[2])


@lru_cache(None)
def parts(z):
    return Fraction(z[0],z[2]),Fraction(z[1],z[2])


def norm(r,i):
    return r*r+i*i


def gram_possible(c,d):
    cr,ci=parts(c); dr,di=parts(d)
    remaining=2-norm(cr,ci)-norm(dr,di)
    tol=3*remaining/64
    return (norm(cr+dr/8-Fraction(18,64),ci+di/8-Fraction(26,64))<=tol and
            norm(dr+cr/8-Fraction(18,64),di+ci/8+Fraction(26,64))<=tol)


def single_gram_possible(d):
    r,i=parts(d)
    return norm(r-Fraction(18,64),i+Fraction(26,64)) <= (2-norm(r,i))/16


def make_pairs(allowed):
    allowed=sorted(d for d in allowed if single_gram_possible(d))
    return [(conjugate(e),d) for e in allowed for d in allowed if gram_possible(conjugate(e),d)]


def initial(normals,records):
    allowed=None
    for rec in records:
        assert rec['annihilate']==1
        subset=constraint(normals,rec)
        assert subset is not None
        allowed=subset if allowed is None else allowed & subset
    assert allowed is not None
    return allowed


def modular_checks(exe,targets):
    lines=[str(len(targets))]
    for target in targets:
        lines.append(' '.join(f'{int(z.real)} {int(z.imag)}' for z in target))
    process=subprocess.run([str(exe.resolve())],input='\n'.join(lines)+'\n',text=True,
                           capture_output=True,check=True)
    out=list(map(int,process.stdout.split()))
    assert len(out)==len(targets) and all(x in (0,1) for x in out)
    return out


def controls(exe):
    rays=np.eye(8,dtype=complex)
    # Last vector is an independently certified rank-four 2-qubit vector tensored with |0>.
    hard=np.array([8+1j,-8-2j,-4-6j,-2-8j,0,0,0,0],dtype=complex)
    assert modular_checks(exe,[rays[0],rays[0]+2j*rays[1],rays[0]+2j*rays[1]+3*rays[2],hard])==[1,1,1,0]


def screen(exe,record,pairs):
    columns=contract(record,3)
    targets=[]
    for c,d in pairs:
        den=lcm(c[2],d[2])
        alpha=(c[0]+1j*c[1])*(den//c[2])
        beta=(d[0]+1j*d[1])*(den//d[2])
        assert (den+abs(alpha.real)+abs(alpha.imag)+abs(beta.real)+abs(beta.imag))*np.max(abs(columns.real)+abs(columns.imag))<2**49
        targets.append(den*columns[:,0]-alpha*columns[:,1]-beta*columns[:,2])
    results=modular_checks(exe,targets)
    return [pair for pair,has_span in zip(pairs,results) if has_span]


def reduced(pair,rec):
    c,d=pair
    n=lcm(c[2],d[2])
    a=(c[0]+1j*c[1])*(n//c[2]); b=(d[0]+1j*d[1])*(n//d[2])
    cols=contract(rec,4)
    assert (n+abs(a.real)+abs(a.imag)+abs(b.real)+abs(b.imag))*max(abs(z.real)+abs(z.imag) for z in cols.ravel())<2**49
    v=n*cols[:,0]-a*cols[:,1]-b*cols[:,2]
    _,rows=primitive([(int(z.real),int(z.imag)) for z in v])
    return [list(x) for x in rows]


def check(exe,rows,work):
    bound=max(a*a+b*b for a,b in rows)
    if not 0<bound<256:return None
    p=work/'logical.txt'
    p.write_text(''.join(f'{a} {b}\n' for a,b in rows))
    result=subprocess.run([str(exe.resolve()),str(p)],text=True,capture_output=True,check=True)
    if result.stdout.startswith('rank >=4\n'):
        assert 'all_pairs 674160840' in result.stdout and 'actual_triples 0' in result.stdout
        return result.stdout
    assert result.stdout.splitlines()[0] in ('rank 1','rank 2','rank 3')
    return None
