"""Generate physical symmetry maps, enumerate orbits, and check their masses."""
from collections import Counter
from itertools import permutations
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

import anchor_census as ac


def signed_maps():
    n = 2
    paulis = {tuple(ac.act(n, p, x) for x in range(4)): p for p in range(32)}
    maps = []
    identity = tuple(range(4))
    def mk(label, perm, anti):
        result = [None] * 4
        for x in range(4):
            y, e = ac.act(n, label, x)
            g_x = (perm[x] == 3) - (x == 3)
            g_y = (perm[y] == 3) - (y == 3)
            if anti:
                g_x += 2*(x == 3)
                g_y += 2*(y == 3)
                e = -e
            result[perm[x]] = perm[y], (e + g_y - g_x) % 4
        return paulis[tuple(result)]
    # All block permutations come from a transposition and a four-cycle.
    generators = [
        ((1,0,2,3), identity, False), ((1,2,3,0), identity, False),
        (identity, (1,0,2,3), False), (identity, (1,2,3,0), False),
        (identity, identity, True),
    ]
    arr = np.arange(1 << 17, dtype=np.uint32)
    for perm, where, anti in generators:
        dest = arr & (1 << 16)
        for i in range(4):
            rule = np.array([mk(p, perm if i == 0 else identity, anti) for p in range(16)], dtype=np.uint32)
            p = ((arr >> (2*i)) & 3) | (((arr >> (8 + 2*i)) & 3) << 2)
            z = rule[p]
            dest ^= ((z >> 4) << 16) | ((z & 3) << (2*where[i])) | (((z >> 2) & 3) << (8 + 2*where[i]))
        assert len(np.unique(dest)) == len(dest)
        e = np.array(ac.signed_expectation8())
        assert np.array_equal(e[dest], e)
        maps.append(dest)
    return maps


def run():
    counts, catalog = ac.census()
    e = ac.signed_expectation8()
    root = ac.OUT.parents[3]
    with tempfile.TemporaryDirectory(dir=root/"scratch") as tmp:
        tmp = Path(tmp)
        exe, seeds, mapsf, result = (tmp / n for n in ("run", "seeds.tsv", "maps.bin", "orbits.tsv"))
        subprocess.run(["c++","-std=c++17","-O3",str(Path(__file__).with_suffix(".cpp")),"-o",str(exe)], check=True)
        rows = []
        for k, i, j, a, b, indices, scores in catalog:
            cg = ac.choi_states(k)[0]
            for s in indices:
                rows.append((int(scores[s]), *ac.lift_group(k,a,b,cg[s])))
        rows.sort(reverse=True)
        np.savetxt(seeds,np.array(rows),fmt="%d",delimiter="\t")
        maps = signed_maps()
        with mapsf.open("wb") as h:
            np.array([len(maps)], dtype="<u4").tofile(h)
            for m in maps:
                m.astype("<u4").tofile(h)
        subprocess.run([str(exe),str(seeds),str(mapsf),str(result)],check=True)
        orbit_rows = []
        totals = Counter()
        for line in result.read_text().splitlines():
            f, mass, *gens = map(int,line.split())
            assert len(gens) == 8 and len(set(ac.generated(8,gens))) == 256
            assert sum(e[p] for p in ac.generated(8,gens)) == f
            orbit_rows.append(dict(fidelity_score_65536=f,size=mass,generators=gens))
            totals[f] += mass
        assert totals == counts["rays_by_score"]
        orbit_rows.sort(key=lambda r:(-r["fidelity_score_65536"],r["generators"]))
        for filename, cut in [("anchor-first-orbits.json",ac.FIRST_SCORE),("anchor-second-orbits.json",ac.MIN_SCORE)]:
            data = [r for r in orbit_rows if r["fidelity_score_65536"] >= cut]
            body = dict(group="(S4^4 : S4) extended by the global antiunitary (CZ^4)K",
                        ray_convention="p=(negative<<16)|(x<<8)|z; Y=iXZ; block 0 is the low two bits",
                        score_lower=cut, ray_count=sum(r["size"] for r in data), orbit_count=len(data), orbits=data)
            (ac.OUT / filename).write_text(json.dumps(body,indent=1)+"\n")
            print(filename,body["orbit_count"],body["ray_count"])


if __name__ == "__main__":
    run()
