"""Lift even Z checks of six projected atoms through a shared Z block."""
import sys
from collections import Counter
from functools import cache
from itertools import combinations


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def bits(x):
    while x:
        m=x&-x
        yield m.bit_length()-1
        x^=m


def groups(path):
    data=set()
    with open(path) as f:
        for line in f:
            b,*vals=map(int,line.split())
            group=[]
            for x,y in zip(vals[::2],vals[1::2]):
                group.append(tuple(sorted(z+(s<<7) for s,m in enumerate([x,y])
                                          for z in bits(m) if z and not z.bit_count()%2)))
            data.add((b,tuple(sorted(group))))
    return data


@cache
def lifts(b,g):
    # Seven physical bits = rest, k, j. j equals the parity of b-1 rest bits.
    # The profile already converted the sixth bit to physical k.
    q=(1<<(b-1))-1
    p=q|64
    base=list(g)
    require(all((t&127).bit_count()%2==0 for t in base), "odd mask in even subgroup")
    out={sum(1<<(t^(p if (u&t).bit_count()%2 else 0)) for t in base) for u in range(128)}
    require(len(out)==len(g)+1, "wrong number of linear sections")
    out.add((1<<p)+sum((1<<t)+(1<<(t^p)) for t in base))
    return tuple(out)


W={w:sum(1<<t for t in range(256) if (t&127).bit_count()==w) for w in (2,4,6)}
PAIR=list(combinations(range(6),2))


def graphs(data):
    for b,G in sorted(data):
        opts=sorted((lifts(b,g) for g in G),key=len,reverse=True)
        groups=[]
        def search(seen,twice):
            i=len(groups)
            if i==6:
                caps=tuple((g&(W[4]|W[6])).bit_count() for g in groups)
                edges=tuple(((groups[j]&groups[k]&W[4]).bit_count(),
                             (groups[j]&groups[k]&W[6]).bit_count()) for j,k in PAIR)
                yield b,caps,edges
                return
            for g in opts[i]:
                if g&twice or g&seen&W[2]:
                    continue
                groups.append(g)
                yield from search(seen|g,twice|(seen&g))
                groups.pop()
        yield from search(0,0)


def certify(table):
    four=[(c,e) for m,c,e in table if m==4]
    six=[(c,e) for m,c,e in table if m==6]
    require(len(four)==231 and len(six)==11, "unexpected lift summary counts")
    for m,rows in ((4,four),(6,six)):
        print('block',m,'graphs',len(rows),
              Counter(tuple(sorted(v for v in e if sum(v))) for c,e in rows))
    # A weight-six edge forces a disjoint triple of weight-four checks.
    # It cannot also be a weight-four edge, by looking at the same six
    # outsiders when that other projector is chosen.
    require(all((3,0) in e for c,e in six), "missing disjoint triple")
    require(all((3,0) not in e for c,e in four), "unexpected disjoint triple")
    require(max(sum(c)-sum(map(sum,e)) for c,e in six)==8, "weight-six capacity bound")
    # Consequently all shared labels have weight four. Keep counting
    # unshared weight-six checks as potential capacity, an overestimate.
    rows=[(c,e) for c,e in four if not any(y for x,y in e)]
    require(len(rows)==114, "wrong weight-four summary count")
    require({v for c,e in rows for v in c}=={0,1,2,3,5,6,9,11}, "unexpected capacity set")
    require(all(sum(map(sum,e))<=1 for c,e in rows), "too many internal checks")
    require(max(sum(min(v,2) for v in c) for c,e in rows)==6, "capacity clipped at two")
    require(max(sum(min(v,4) for v in c) for c,e in rows if not any(map(sum,e)))==6, "capacity clipped at four")
    print('Z4 only:',len(rows),'internal <= 1, clipped sums <= 6')


if __name__=='__main__':
    data=groups(sys.argv[1])
    require(Counter(b for b,g in data)=={4:1578,6:136}, "unexpected projected list counts")
    table=set(graphs(data))
    certify(table)
    if len(sys.argv)>2:
        with open(sys.argv[2],'x') as f:
            for b,c,e in sorted(table):
                print(b,*c,*(x+8*y for x,y in e),file=f)
