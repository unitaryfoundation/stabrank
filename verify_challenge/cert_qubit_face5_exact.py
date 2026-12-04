"""Exact four-site parity slice and lift: chi(qubit_T^5), chi(qubit_T^6) >= 6.

Here qubit_T is the Bravyi--Kitaev face state, not the pi/8 gate state. Set
z=(1+i)(sqrt(3)-1)/2, so that its unnormalized five-copy amplitudes are z^|x|.
The minimal polynomial is z^2+(1+i)z-i; write z^w=A_w+B_w z over Z[i]. Any
complex span of Gaussian stabilizer columns containing the target contains
both A and B over Q(i): solve over Q(i,z) and equate coefficients. This
containment survives i -> 256 in F_65537. Indeed an independent subfamily of
k<=5 columns has a nonzero k-minor with Gaussian norm <= k^k <= 3125 by
Hadamard (entries 0 or fourth roots of unity). Its determinant stays
invertible, so Cramer's rule introduces no bad denominator.

Why only TWO branches suffice. Every five-qubit stabilizer ray has a signed
Pauli of weight four in its stabilizer. To see this, let A_j now denote the
number of its weight-j stabilizers. For a subsystem S, purity is 2^(-|S|)
times the number of stabilizers supported in S (partial trace of the Pauli
expansion). Sum the equality of purities of complementary subsystems over
all singletons and over all pairs. Respectively this gives
    8(5+A_1)       = 5+4A_1+3A_2+2A_3+A_4,
    2(10+4A_1+A_2) = 10+6A_1+3A_2+A_3.
Hence A_2+A_4=15. If each pair supports at most one weight-two stabilizer,
A_2<=10. Otherwise two different commuting weight-two Paulis on some pair
use different letters at BOTH sites. No weight-two stabilizer can then join
one of those sites to an outside site. At most three occur on each remaining
pair (distinct commuting strings have distinct letters at either site), so
A_2<=3+3*binom(3,2)=12. In either case A_4>0.

Pick a term of a hypothetical <=5-term decomposition. Single-site SH cycles
X,Z,Y without signs and fixes (1,z) projectively. Use these cycles and site
permutations to turn a weight-four stabilizer of the term into +/- ZZZZI.
On the opposite parity slice this term vanishes. The other <=4 terms project
to four-qubit stabilizer rays or zero: the bijective binary coordinate chart
is (b,y)=(parity(x & 15), x>>1), i.e. a Clifford followed by a Z measurement.

For each b the kernel excludes all <=3-ray covers of the projected Gaussian
plane P. Four-ray covers are therefore independent. Their quotients modulo
P span a two-dimensional space. Anchor one nonzero quotient ray up to a
branch symmetry and group the other rays by proportionality after a further
quotient by the anchor. Test all independent four-subsets containing it in
each fiber. The symmetries used lift to BOTH slices: permutations of the four
measured sites, SH on the fifth, and [[0,1],[-i,0]] on all five (exchanges z
with its conjugate -i/z). The kernel checks preservation of the full target
plane and bijectivity on the branch dictionary. All hash keys have exact
equality checks. No list of covers is read from disk.

Given a cover, the visible terms' two Gaussian coefficient vectors are now
unique. On the other slice each visible term is either absent or a phased
Pauli translate of its known base ray. Indeed, a stabilizer with both slices
present has a stabilizing Pauli flipping the parity bit (otherwise its Z
would commute with the full stabilizer and belong to it up to sign). The
other-slice options are precisely the superset we need: zero, plus 16 Pauli
rays times four relative phases. For each of the 65^4 choices subtract these
contributions on that slice. The residual must be zero, or a single
stabilizer times a pair of field coefficients. Reject unless the nonzero
coordinate pairs all agree up to a simultaneous fourth root of unity, then
look up the entire resulting phase vector in the four-qubit dictionary.
A planted five-term two-slice instance must be recovered at its prescribed
option indices. The actual target admits no lift for either parity.

<0| on the last copy projects the six-copy target to the five-copy target
up to a nonzero scalar, and cannot increase stabilizer rank. No offline data,
floating point, or five-qubit stabilizer dictionary is used. The shared C++
header from the H^5 certificate supplies just the field, dictionary and linear
algebra primitives; none of its H-specific kernels are executed.

Run with Python 3 and an OpenMP-capable C++17 compiler. verify_base() also
provides the wholly rerun five-copy floor to certificates of other sizes.
"""

import os
import subprocess
import tempfile
from itertools import combinations, product
from math import comb
from pathlib import Path

import sympy as sp

if __package__:
    from .cert_qubit_h5_gaussian_base import DICTIONARY
    from .stabrank_verify import orbit_state
else:
    from cert_qubit_h5_gaussian_base import DICTIONARY
    from stabrank_verify import orbit_state


KERNEL = r'''#include "stabilizer_dictionary.hpp"
#include <set>

using namespace certificate;
using Column = Vector<16>;
using Full = Vector<32>;
using Cover = std::array<int, 4>;
using Scalar = std::array<Word, 2>;
using Coefficients = std::array<Scalar, 4>;
static_assert(prime == 65537 && fourth_root[1] == 256);

std::array<Full, 2> target_plane() {
    std::array<Scalar, 6> ab{};
    ab[0] = {1, 0};
    for (int w = 1; w <= 5; ++w) {
        auto [a, b] = ab[w - 1];
        Word ib = product(fourth_root[1], b);
        ab[w] = {ib, difference(a, (b + ib) % prime)};
    }
    std::array<Full, 2> full;
    for (int x = 0; x < 32; ++x)
        for (int h = 0; h < 2; ++h) full[h][x] = ab[weight(x)][h];
    return full;
}

int physical(int b, int y) {
    int x = y << 1;
    return x | (parity(x & 15) ^ b);
}

std::array<Column, 2> branch_target(const std::array<Full, 2>& full, int b) {
    std::array<Column, 2> target;
    for (int h = 0; h < 2; ++h)
        for (int y = 0; y < 16; ++y) target[h][y] = full[h][physical(b, y)];
    return target;
}

// Unnormalized physical Cliffords, acting in computational coordinates.
Full act(const Full& v, int g) {
    Full out{};
    if (g < 3) {  // adjacent swap in the measured four sites
        for (int x = 0; x < 32; ++x) {
            int t = ((x >> g) ^ (x >> (g + 1))) & 1;
            out[x ^ ((3 * t) << g)] = v[x];
        }
    } else if (g == 3) {  // SH on the fifth
        for (int x = 0; x < 16; ++x) {
            out[x] = (v[x] + v[16 + x]) % prime;
            out[16 + x] = product(fourth_root[1], difference(v[x], v[16 + x]));
        }
    } else {  // [[0,1],[-i,0]] on every site
        for (int x = 0; x < 32; ++x)
            out[x] = product(fourth_root[(3 * weight(x)) & 3], v[31 ^ x]);
    }
    return out;
}

std::vector<std::vector<int>> permutations(const std::vector<Ray>& rays, const Index& index,
                                           const std::array<Full, 2>& full, int b) {
    Basis<32> plane;
    require(plane.insert(full[0]) && plane.insert(full[1]), "full target plane lost rank");
    std::vector<std::vector<int>> generators;
    for (int g = 0; g < 5; ++g) {
        for (const auto& v : full)
            require(is_zero(plane.reduce(act(v, g))), "symmetry moved the full target plane");
        std::vector<bool> seen(rays.size());
        generators.emplace_back();
        for (const Ray& s : rays) {
            Full v{};
            for (int y = 0; y < 16; ++y) v[physical(b, y)] = s.amplitude(y);
            Full out = act(v, g);
            std::array<int, 32> phases;
            phases.fill(-1);
            Word normalize = 0;
            for (int y = 0; y < 16; ++y) {
                require(!out[physical(1 - b, y)], "symmetry mixed the slices");
                Word value = out[physical(b, y)];
                if (!value) continue;
                if (!normalize) normalize = inverses[value];
                value = product(value, normalize);
                auto it = std::find(fourth_root.begin(), fourth_root.end(), value);
                require(it != fourth_root.end(), "symmetry produced a non-stabilizer phase");
                phases[y] = it - fourth_root.begin();
            }
            int id = index.at(from_phases(phases));
            require(!seen[id], "branch action is not a permutation");
            seen[id] = true;
            generators.back().push_back(id);
        }
    }
    return generators;
}

int leading(const Column& v) {
    int j = 0;
    while (j < 16 && !v[j]) ++j;
    return j;
}

Column projective(Column v) {
    int p = leading(v);
    if (p != 16) {
        Word scale = inverses[v[p]];
        for (int j = p; j < 16; ++j) v[j] = product(v[j], scale);
    }
    return v;
}

struct ColumnHash {
    std::size_t operator()(const Column& v) const {
        Wide h = 0;
        for (int j = 0; j < 16; j += 2) h = mix(h ^ (Wide(v[j]) << 32 | v[j + 1]));
        return h;
    }
};
using Buckets = std::unordered_map<Column, std::vector<int>, ColumnHash>;

bool reaches(const std::vector<Column>& columns, const std::vector<int>& common,
             const std::vector<int>& fiber, int rank) {
    if (common.size() + fiber.size() < std::size_t(rank)) return false;
    Basis<16> basis;
    for (const auto* group : {&common, &fiber})
        for (int i : *group)
            if (basis.insert(columns[i]) && int(basis.pivots.size()) == rank) return true;
    return false;
}

std::vector<Cover> covers(const std::vector<Column>& columns, const std::array<Column, 2>& target,
                          const std::vector<std::vector<int>>& generators, int b) {
    Basis<16> plane;
    require(plane.insert(target[0]) && plane.insert(target[1]), "parity slice lost target rank");
    std::vector<Column> quotient;
    std::vector<int> zero;
    Buckets points;
    for (int i = 0; i < int(columns.size()); ++i) {
        Column q = projective(plane.reduce(columns[i]));
        quotient.push_back(q);
        if (is_zero(q)) zero.push_back(i);
        else points[q].push_back(i);
    }
    require(!reaches(columns, {}, zero, 2), "two-ray base cover exists");
    for (const auto& point : points)
        require(!reaches(columns, zero, point.second, 3), "three-ray base cover exists");

    std::vector<int> anchors;
    std::vector<bool> visited(columns.size());
    for (int i = 0; i < int(columns.size()); ++i) if (!visited[i]) {
        visited[i] = true;
        std::vector<int> orbit{i};
        for (std::size_t j = 0; j < orbit.size(); ++j) for (const auto& gen : generators) {
            int k = gen[orbit[j]];
            require(is_zero(quotient[k]) == is_zero(quotient[i]), "inconsistent quotient orbit");
            if (!visited[k]) { visited[k] = true; orbit.push_back(k); }
        }
        if (!is_zero(quotient[i])) anchors.push_back(i);
    }

    std::set<Cover> rooted;
    #pragma omp parallel for schedule(dynamic)
    for (int it = 0; it < int(anchors.size()); ++it) {
        int a = anchors[it], p = leading(quotient[a]);
        auto common = zero;
        Buckets lines;
        lines.reserve(columns.size());
        for (int i = 0; i < int(columns.size()); ++i) if (!is_zero(quotient[i])) {
            auto r = quotient[i];
            Word scale = r[p];
            if (scale)
                for (int j = p; j < 16; ++j) r[j] = difference(r[j], product(scale, quotient[a][j]));
            if (is_zero(r)) common.push_back(i);
            else lines[projective(r)].push_back(i);
        }
        for (const auto& entry : lines) {
            if (!reaches(columns, common, entry.second, 4)) continue;
            auto ids = common;
            ids.insert(ids.end(), entry.second.begin(), entry.second.end());
            ids.erase(std::find(ids.begin(), ids.end(), a));  // choose other three from here
            for (int i = 0; i < int(ids.size()); ++i)
                for (int j = i + 1; j < int(ids.size()); ++j)
                    for (int k = j + 1; k < int(ids.size()); ++k) {
                        Cover c{a, ids[i], ids[j], ids[k]};
                        Basis<16> span;
                        for (int id : c) span.insert(columns[id]);
                        if (span.pivots.size() != 4) continue;
                        require(is_zero(span.reduce(target[0])) && is_zero(span.reduce(target[1])),
                                "fiber basis misses target");
                        std::sort(c.begin(), c.end());
                        #pragma omp critical
                        rooted.insert(c);
                    }
        }
    }

    std::set<Cover> seen;
    std::vector<Cover> reps;
    for (const Cover& c : rooted) if (seen.insert(c).second) {
        reps.push_back(c);
        std::vector<Cover> orbit{c};
        for (std::size_t i = 0; i < orbit.size(); ++i) for (const auto& gen : generators) {
            Cover t = orbit[i];
            for (int& id : t) id = gen[id];
            std::sort(t.begin(), t.end());
            if (seen.insert(t).second) orbit.push_back(t);
        }
    }
    require(anchors.size() == (b ? 410u : 472u) && seen.size() == (b ? 1089u : 24u)
            && reps.size() == (b ? 75u : 3u), "base-cover census mismatch");
    std::cout << "parity " << b << ": " << anchors.size() << " anchors, " << seen.size()
              << " four-covers in " << reps.size() << " orbits\n";
    return reps;
}

Coefficients solve(const std::vector<Ray>& rays, const Cover& c, const std::array<Column, 2>& target) {
    Word m[16][6]{};
    for (int y = 0; y < 16; ++y) {
        for (int j = 0; j < 4; ++j) m[y][j] = rays[c[j]].amplitude(y);
        for (int h = 0; h < 2; ++h) m[y][4 + h] = target[h][y];
    }
    for (int j = 0; j < 4; ++j) {
        int p = j;
        while (p < 16 && !m[p][j]) ++p;
        require(p < 16, "dependent base rays");
        if (p != j) std::swap(m[j], m[p]);  // C++17 array swap requires disjoint ranges
        Word scale = inverses[m[j][j]];
        for (int h = j; h < 6; ++h) m[j][h] = product(m[j][h], scale);
        for (int k = 0; k < 16; ++k) if (k != j) {
            Word v = m[k][j];
            for (int h = j; h < 6; ++h) m[k][h] = difference(m[k][h], product(v, m[j][h]));
        }
    }
    for (int k = 4; k < 16; ++k) require(!m[k][4] && !m[k][5], "unsolved base cover");
    Coefficients coeff;
    for (int j = 0; j < 4; ++j) coeff[j] = {m[j][4], m[j][5]};
    return coeff;
}

// At each coordinate, digit 0 is absent; 1,2,3,4 represent 1,i,-1,-i.
using Digits = std::array<unsigned char, 16>;
std::vector<Digits> options(const Ray& s) {
    std::unordered_set<Ray, RayHash> translated;
    std::vector<Digits> opts(1);  // all-zero slice
    for (int x = 0; x < 16; ++x) for (int z = 0; z < 16; ++z) {
        std::array<int, 32> e;
        e.fill(-1);
        for (int y = 0; y < 16; ++y) if (s.phase(y) >= 0)
            e[x ^ y] = (s.phase(y) + 2 * parity(y & z)) & 3;
        Ray t = from_phases(e);
        if (!translated.insert(t).second) continue;
        for (int k = 0; k < 4; ++k) {
            Digits op{};
            for (int y = 0; y < 16; ++y) if (t.phase(y) >= 0) op[y] = 1 + ((t.phase(y) + k) & 3);
            opts.push_back(op);
        }
    }
    require(opts.size() == 65, "wrong phased Pauli translate count");
    return opts;
}

using Pairs = std::vector<std::array<unsigned short, 16>>;
Pairs pairs(const std::vector<Digits>& a, const std::vector<Digits>& b, int factor) {
    Pairs out;
    out.reserve(a.size() * b.size());
    for (const auto& u : a) for (const auto& v : b) {
        out.emplace_back();
        for (int y = 0; y < 16; ++y) out.back()[y] = factor * (5 * u[y] + v[y]);
    }
    return out;
}

// Return {number of equal-phase-orbit residuals, number of zero/stabilizer residuals}.
std::array<int, 2> lift(const std::vector<Ray>& rays, const Index& index, const Cover& c,
                        const Coefficients& coeff, std::array<Column, 2> other, bool plant = false) {
    std::array<std::vector<Digits>, 4> opts;
    for (int j = 0; j < 4; ++j) opts[j] = options(rays[c[j]]);
    const Cover planted{0, 6, 22, 60};
    if (plant) {
        // Construct the other slice independently using these four options and a hidden ray.
        for (int y = 0; y < 16; ++y) for (int h = 0; h < 2; ++h) {
            Word value = product(h ? 11 : 7, rays.back().amplitude(y));
            for (int j = 0; j < 4; ++j) {
                int d = opts[j][planted[j]][y];
                if (d) value = (value + product(coeff[j][h], fourth_root[d - 1])) % prime;
            }
            other[h][y] = value;
        }
    }

    // Four local digits have only 625 possibilities. Cache the two residual
    // coefficients modulo a common fourth-root phase, and the removed phase.
    unsigned short color[16][625]{};
    signed char exponent[16][625]{};
    std::unordered_map<Wide, int> names;
    for (int y = 0; y < 16; ++y) for (int d = 0; d < 625; ++d) {
        Scalar v{other[0][y], other[1][y]};
        int digits = d;
        for (int j = 3; j >= 0; --j) {
            int k = digits % 5;
            digits /= 5;
            if (k) for (int h = 0; h < 2; ++h)
                v[h] = difference(v[h], product(fourth_root[k - 1], coeff[j][h]));
        }
        if (!v[0] && !v[1]) { exponent[y][d] = -1; continue; }
        Wide smallest = UINT64_MAX;
        int phase = 0;
        for (int j = 0; j < 4; ++j) {
            Wide key = (Wide(product(v[0], fourth_root[j])) << 32) | product(v[1], fourth_root[j]);
            if (key < smallest) { smallest = key; phase = (-j) & 3; }
        }
        auto it = names.emplace(smallest, 1 + names.size()).first;
        color[y][d] = it->second;  // <= 16*625; 0 reserved for the zero pair
        exponent[y][d] = phase;
    }

    auto left = pairs(opts[0], opts[1], 25), right = pairs(opts[2], opts[3], 1);
    int shapes = 0, hits = 0;
    bool recovered = false;
    for (int l = 0; l < int(left.size()); ++l) for (int r = 0; r < int(right.size()); ++r) {
        const auto& u = left[l]; const auto& v = right[r];
        int first = 0, y = 0;
        for (; y < 16; ++y) {
            int key = color[y][u[y] + v[y]];
            if (first && key && first != key) break;
            if (key) first = key;
        }
        if (y < 16) continue;
        ++shapes;
        bool hit = !first;  // zero residual: would already be a four-term lift
        if (first) {
            std::array<int, 32> e;
            e.fill(-1);
            for (int h = 0; h < 16; ++h) e[h] = exponent[h][u[h] + v[h]];
            hit = index.count(from_phases(e)) != 0;
        }
        hits += hit;
        if (hit && l == 65 * planted[0] + planted[1] && r == 65 * planted[2] + planted[3])
            recovered = true;
    }
    require(!plant || recovered, "prescribed positive lift was not recovered");
    return {shapes, hits};
}

int main() try {
    auto full = target_plane();
    auto rays = dictionary(4);
    auto index = index_rays(rays);
    std::vector<Column> columns;
    for (const Ray& s : rays) columns.push_back(amplitudes<16>(s));
    for (int b = 0; b <= 1; ++b) {
        auto base = branch_target(full, b), other = branch_target(full, 1 - b);
        auto reps = covers(columns, base, permutations(rays, index, full, b), b);
        if (!b) {
            lift(rays, index, reps[0], solve(rays, reps[0], base), other, true);
            std::cout << "Recovered prescribed planted five-term lift.\n";
        }
        int shapes = 0, hits = 0;
        #pragma omp parallel for schedule(dynamic) reduction(+:shapes,hits)
        for (int j = 0; j < int(reps.size()); ++j) {
            auto result = lift(rays, index, reps[j], solve(rays, reps[j], base), other);
            shapes += result[0]; hits += result[1];
        }
        require(hits == 0, "a possible zero/stabilizer residual survived");
        require(shapes == (b ? 8 : 36), "residual shape count mismatch");
        std::cout << "parity " << b << ": " << Wide(65)*65*65*65*reps.size() << " lifts, "
                  << shapes << " phase-compatible residuals, " << hits << " zero/stabilizer\n";
    }
    std::cout << "Both parity branches exhausted.\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "Face exclusion failed: " << e.what() << '\n';
    return 1;
}
'''


def check_input_and_weight_four() -> None:
    a, b = orbit_state("qubit_T")
    z = (1 + sp.I) * (sp.sqrt(3) - 1) / 2
    if a.is_positive is not True or any(sp.simplify(sp.expand_complex(v)) != 0 for v in
                                        ((b - a*z)*a.conjugate(), z*z + (1+sp.I)*z - sp.I)):
        raise RuntimeError("board ray/minimal polynomial mismatch")

    # Coefficients of the singleton and pair complementary-purity equations.
    def coefficient(s, j):
        return comb(5-j, s-j) if j <= s else 0

    def purity(s, j):
        return 2**(5-2*s) * coefficient(s, j) - coefficient(5-s, j)

    if [purity(1, j) - 2*purity(2, j) for j in range(6)] != [15, 0, -1, 0, -1, 0]:
        raise RuntimeError("purity equations do not force A2 + A4 = 15")
    words = tuple(product("XYZ", repeat=2))

    def commute(p, q):
        return sum(x != y and x != 'I' and y != 'I' for x, y in zip(p, q)) % 2 == 0

    for p, q in combinations(words, 2):
        if commute(p, q):
            outside = [(s, 'I') for s in 'XYZ'] + [('I', s) for s in 'XYZ']
            if any(commute(p, u) and commute(q, u) for u in outside):
                raise RuntimeError("a twice-occupied pair could connect to another site")
    if any(all(commute(p, q) for p, q in combinations(group, 2))
           for group in combinations(words, 4)) or max(comb(5, 2), 3 + 3*comb(3, 2)) >= 15:
        raise RuntimeError("pair bound failed to force a weight-four check")


def verify_base() -> None:
    """Rebuild and exhaust the five-copy certificate, failing closed on any mismatch."""
    check_input_and_weight_four()
    with tempfile.TemporaryDirectory(prefix="face5-exact-") as directory:
        build = Path(directory)
        (build / "stabilizer_dictionary.hpp").write_text(DICTIONARY, encoding="utf-8")
        (build / "face.cpp").write_text(KERNEL, encoding="utf-8")
        env = dict(os.environ, OMP_NUM_THREADS="2", OMP_DYNAMIC="FALSE", TMPDIR=directory)
        subprocess.run(
            [os.environ.get("CXX", "g++"), "-O3", "-std=c++17", "-fopenmp", "face.cpp", "-o", "face"],
            cwd=build, env=env, check=True,
        )
        run = subprocess.run([str(build / "face")], cwd=build, env=env, check=True,
                             stdout=subprocess.PIPE, text=True)
    print(run.stdout, end="", flush=True)
    if run.stdout.splitlines()[-1:] != ["Both parity branches exhausted."]:
        raise RuntimeError("five-copy kernel did not finish its exclusion")
    print("CERTIFIED chi(qubit_T^5) >= 6", flush=True)


def main() -> None:
    verify_base()
    print("CERTIFIED chi(qubit_T^6) >= 6", flush=True)  # <0| projection monotonicity


if __name__ == "__main__":
    main()
