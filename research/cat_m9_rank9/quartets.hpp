// Four columns without a shared check.
#pragma once
#include "branches.hpp"

#include <tuple>
#include <array>
#include <bit>
#include <algorithm>
using namespace amp;
Z piScale(Z w, int power) {
    while (power > 0) {
        w = w * Z{1, 1};
        power--;
    }
    while (power < 0) {
        w = w * Z{1, -1};
        assert((w.r | w.i) % 2 == 0);
        w.r /= 2;
        w.i /= 2;
        power++;
    }
    return w;
}
// The decoded target is v divided by (1+i)^power up to a global unit.
struct Chart {
    V v;
    vector<Split> list;
    int power = 8, N = 0, n, d;
    void add_check(int t) {
        list.emplace_back(v.size(), t);
        v = list.back().halves(v).first;
        power += list.back().x != 0;
    }
    Chart(int a, int b, bool decode = true) {
        v = catket(9);
        add_check(511 * 512);
        add_check(list[0].restrict_p(a));
        add_check(list[1].restrict_p(list[0].restrict_p(b)));
        if (!norm(v)) {
            return;
        }
        if (decode) {
            while (v.size() > 1) {
                auto g = checks(expectations(v));
                if (g.empty()) {
                    break;
                }
                add_check(g[0]);
            }
        }
        d = v.size();
        n = lg(d);
        int scale = 12 - n - power;
        N = (norm(v) << (scale > 0 ? scale : 0)) >> (scale < 0 ? -scale : 0);
        assert(1LL * N * (1 << power) == 1LL * norm(v) * (1 << (12 - n)));
    }
};
struct Code {
    int k, rank;
    int x[64] = {}, q[64] = {};
    // coefficient modulation is (-1)^(pair mask) i^(dot modulation)
    int width;
};
// One basis and one aligned complement for each binary support direction.
vector<Code> codes(int n) {
    vector<Code> out;
    for (int k = 0; k <= n; k++) {
        for (int piv = 0; piv < 1 << n; piv++) {
            if (wt(piv) == k) {
                vector<pair<int, int>> keys;
                int b[6] = {};
                for (int i = 0, l = 0; i < n; i++) {
                    if (piv >> i & 1) {
                        b[l] = 1 << i;
                        for (int j = i + 1; j < n; j++) {
                            if (!(piv >> j & 1)) {
                                keys.emplace_back(l, j);
                            }
                        }
                        ++l;
                    }
                }
                for (int j = 0, l = k; j < n; j++) {
                    if (!(piv >> j & 1)) {
                        b[l++] = 1 << j;
                    }
                }
                for (int a = 0; a < 1 << keys.size(); a++) {
                    int m[6];
                    copy(b, b + n, m);
                    for (int j = 0; j < int(keys.size()); j++) {
                        if (a >> j & 1) {
                            m[keys[j].first] |= 1 << keys[j].second;
                        }
                    }
                    Code c{};
                    c.k = k;
                    c.rank = 1 << k;
                    c.width = k * (k - 1) / 2;
                    for (int i = 0; i < n; i++) {
                        for (int j = 0; j < 1 << i; j++) {
                            int t = j + (1 << i);
                            c.x[t] = c.x[j] ^ m[i];
                            c.q[t] = i < k ? c.q[j] ^ (j << (i * (i - 1) / 2)) : c.q[j];
                        }
                    }
                    out.push_back(c);
                }
            }
        }
    }
    return out;
}
template <class Solver> void survey(const Chart &H, Solver &solve) {
    int d = H.d, n = H.n;
    auto deck = codes(n);
    int count = 0;
    int root = n == 6 ? 8000 : n == 5 ? 5657 : 4000;
    int lo = (H.N * (d * 1000 - 3 * root) + 3999) / 4000;
    for (auto &c : deck) {
        int k = c.k, h = c.rank, w = 12 - H.power - k;
        int min0 = (lo + (w > 0 ? (1 << w) - 1 : 0)) >> (w > 0 ? w : 0);
        if (w < 0) {
            min0 <<= -w;
        }
        Z aligned[64];
        for (int i = 0; i < d; i++) {
            aligned[i] = H.v[c.x[i]];
        }
        int lim = 1 << c.width;
        // Unnormalized Walsh transforms, cosets in the high bits
        for (int slope = 0; slope < h; slope++) {
            Z base[64], out[64];
            for (int i = 0; i < d; i++) {
                base[i] = aligned[i].rot(-wt(slope & i));
            }
            for (int g = 0; g < lim; g++) {
                for (int i = 0; i < d; i++) {
                    out[i] = par(c.q[i] & g) ? -base[i] : base[i];
                }
                for (int m = 1; m < h; m *= 2) {
                    for (int j = 0; j < d; j += 2 * m) {
                        for (int i = j; i < j + m; i++) {
                            Z a = out[i], b = out[i + m];
                            out[i] = a + b;
                            out[i + m] = a - b;
                        }
                    }
                }
                count++;
                int mx = 0;
                for (int i = 0; i < d; i++) {
                    mx = max(mx, out[i].norm());
                }
                if (mx >= min0) {
                    solve.analyze(H, c, slope, g, out, w, min0, root);
                }
            }
        }
    }
    int expect = 1;
    for (int i = 1; i <= n; i++) {
        expect *= (1 << i) + 1;
    }
    assert(count == expect);
    solve.bases = count;
}
#include <bitset>
#include <unordered_map>
#include <functional>
namespace words {
struct Sig {
    int a;
    Z y0;
    // other amplitudes after normalization, modulo units
    vector<Z> alphabet;
    auto operator<=>(const Sig &) const = default;
};
using Triple = array<Z, 3>;
struct Temp {
    Triple x;
    Z origin;
    int weight;
};
// Possible energies and coordinate alphabets of the three companions.
struct Data {
    Triple x;
    int total;
    int normallow[5 * 5 * 5], count;
    int k;
    vector<pair<Z, int>> b;
    vector<Z> magnitudes;
    Data(Triple v, int a, int t, int n) : x(v), total(t), count(1), k(a) {
        normallow[0] = (1 << n) * total;
        Z r = piScale({1, 0}, n).conj();
        for (int j = 0; j < 3; j++) {
            for (int l = 0; l < j; l++) {
                Z p = r * x[j] * x[l].conj();
                for (int i = 0; i < 4; i++) {
                    for (int m = 0; m < count; m++) {
                        normallow[(i + 1) * count + m] = normallow[m] + 2 * p.rot(i).r;
                    }
                }
                count *= 5;
            }
        }
        sort(normallow, normallow + count);
        count = unique(normallow, normallow + count) - normallow;
        for (int i = 0; i < 1 << (2 * a); i++) {
            Z b0{};
            bool ok = true;
            for (int j = 0; j < a; j++) {
                if (j && x[j] == x[j - 1] && ((i >> (j * 2)) & 3) < ((i >> (j * 2 - 2)) & 3)) {
                    ok = false;
                }
                b0 = b0 + x[j].rot(i >> (j * 2));
            }
            if (ok) {
                b.emplace_back(b0, i);
            }
        }
        vector<Z> s = {{0, 0}};
        for (int j = 0; j < 3; j++) {
            vector<Z> add;
            Z w = piScale(x[j], j >= a);
            for (Z t0 : s) {
                if (j >= a) {
                    add.push_back(t0);
                }
                for (int u = 0; u < 4; u++) {
                    add.push_back(t0 + w.rot(u));
                }
            }
            s.swap(add);
        }
        for (Z v0 : s) {
            magnitudes.push_back(v0.canonical());
        }
        sort(magnitudes.begin(), magnitudes.end());
        magnitudes.erase(unique(magnitudes.begin(), magnitudes.end()), magnitudes.end());
    }
};
struct Catalog {
    int n, d, N;
    vector<Data> pool[4];
    map<Sig, vector<Temp>> groups;
    void prepare(int a, int bound) {
        auto &bank = pool[a];
        vector<Z> choices;
        for (int i = 1; i * i <= bound; i++) {
            for (int j = 0; i * i + j * j <= bound; j++) {
                choices.push_back({i, j});
            }
        }
        sort(choices.begin(), choices.end(),
             [](Z x, Z y) { return x.norm() != y.norm() ? x.norm() < y.norm() : x < y; });
        Triple x;
        auto rec = [&](auto &self, int j, int first, int total) -> void {
            if (j == 3) {
                bank.emplace_back(x, a, total, n);
                return;
            }
            if (j == a) {
                first = 0;
            }
            for (int i = first; i < (int)choices.size(); i++) {
                int t = total + choices[i].norm();
                if (t + 2 - j > bound) {
                    break;
                }
                x[j] = choices[i];
                self(self, j + 1, i, t);
            }
        };
        rec(rec, 0, 0, 0);
    }
    Catalog(int bits, int norm) : n(bits), d(1 << n), N(norm) {
        int root = n == 6 ? 8000 : n == 5 ? 5657 : 4000;
        for (int a = 0; a <= 3; a++) {
            int bound = ((3 * d * 1000 + a * root) * N) / (4 * (1000 * d - 2 * root - 1000 * a));
            prepare(a, bound);
        }
    }
    vector<Temp> &find(const Sig &s) {
        auto [it, ok] = groups.try_emplace(s);
        auto &v = it->second;
        if (!ok) {
            return v;
        }
        int E = d * N - s.y0.norm();
        for (const Data &m : pool[s.a]) {
            if (m.normallow[0] > E + s.a * m.total || m.normallow[m.count - 1] < E) {
                continue;
            }
            if (!includes(m.magnitudes.begin(), m.magnitudes.end(), s.alphabet.begin(),
                          s.alphabet.end())) {
                continue;
            }
            for (auto &[b, r] : m.b) {
                int e = E + b.norm();
                if (!binary_search(m.normallow, m.normallow + m.count, e)) {
                    continue;
                }
                Z w = s.y0 - b;
                if (!w || w.norm() % d) {
                    continue;
                }
                Triple q = m.x;
                for (int j = 0; j < s.a; j++) {
                    q[j] = q[j].rot(r >> (2 * j));
                }
                v.push_back({q, piScale(w, -n), m.total});
            }
        }
        return v;
    }
};
using Mask = unsigned;
Mask one(int u) {
    return 1u << u;
}
using Dom = array<Mask, 64>;
struct Signs {
    int n, d, a;
    array<Mask, 64> masks;
    // enumerate five choices per orthogonal column, four choices per full one
    map<Z, Mask> poss;
    map<Z, vector<array<int, 3>>> exact;

    Triple x;
    Signs(const Temp &opt, int k, int a0) : n(k), d(1 << k), a(a0), x(opt.x) {
        array<int, 3> c;
        auto rec = [&](auto &self, int j, Z u, int m) -> void {
            if (j == 3) {
                poss[u] |= one(m);
                exact[u].push_back(c);
                return;
            }
            if (j >= a) {
                c[j] = -1;
                self(self, j + 1, u, m);
            }
            Z v = piScale(x[j], j >= a);
            for (int i = 0; i < 4; i++) {
                c[j] = i;
                self(self, j + 1, u + v.rot(i), m + ((j < a ? (i & 1) : 1) << j));
            }
        };
        rec(rec, 0, {}, 0);
    }
    static Mask moved(Mask x, int r) {
        if (r & 1) {
            x = ((x & 0x55) << 1) | ((x & 0xaa) >> 1);
        }
        if (r & 2) {
            x = ((x & 0x33) << 2) | ((x & 0xcc) >> 2);
        }
        if (r & 4) {
            x = ((x & 15) << 4) | ((x & 240) >> 4);
        }
        return x;
    }
    bool reduce(const Z *y) {
        masks[0] = 1;
        for (int j = 1; j < d; j++) {
            masks[j] = poss[y[j]];
            if (!masks[j]) {
                return false;
            }
        }
        for (;;) {
            bool change = false;
            for (int i = 1; i < d; i++) {
                if (wt(masks[i]) < 5) {
                    for (int j = 1; j < d; j++) {
                        if (i != j) {
                            Mask t = masks[i], s = 0;
                            for (; t; t &= t - 1) {
                                s |= moved(masks[j], __builtin_ctz(t));
                            }
                            auto &h = masks[i ^ j];
                            if (h & ~s) {
                                h &= s;
                                if (!h) {
                                    return false;
                                }
                                change = true;
                            }
                        }
                    }
                }
            }
            if (!change) {
                break;
            }
        }
        for (int j = a; j < 3; j++) {
            for (int k = a; k <= j; k++) {
                int u = (1 << j) | (1 << k), s = 0;
                for (int i = 0; i < 8; i++) {
                    if (par(i & u)) {
                        s |= 1 << i;
                    }
                }
                int t = 0, b = 0;
                for (int i = 0; i < d; i++) {
                    t += bool(masks[i] & s);
                    b += bool(masks[i] & ~s);
                }
                if (t < d / 2 || b < d / 2) {
                    return false;
                }
            }
        }
        return true;
    }
};
} // namespace words

namespace words {
// Exact phase interpolation with binary equations on the two bits of each exponent.
using Word = __uint128_t;
using U = uint64_t;
struct Xor {
    Word row[88] = {};
    int weight = 0;
    static int first(Word x) {
        return U(x) ? __builtin_ctzll(U(x)) : 64 + __builtin_ctzll(U(x >> 64));
    }
    Word reduce(Word x) const {
        while (x > 1) {
            int i = first(x & ~Word(1));
            if (!row[i]) {
                break;
            }
            x ^= row[i];
        }
        return x;
    }
    bool put(Word x) {
        x = reduce(x);
        if (x <= 1) {
            return !x;
        }
        row[first(x & ~Word(1))] = x;
        weight++;
        return true;
    }
};
struct Expr {
    Word form[6] = {};
    U domain = 0;
    Word sum(int t) const {
        Word w = 0;
        for (; t; t &= t - 1) {
            w ^= form[__builtin_ctz(t)];
        }
        return w;
    }
    bool set(Xor &sys, int r) const {
        for (int j = 0; j < 6; j++) {
            if (!sys.put(form[j] ^ ((r >> j) & 1))) {
                return false;
            }
        }
        return true;
    }
    // Intersect a six-bit domain with all relations implied by existing equations.
    U restrict_to(const Xor &sys) const {
        Word w[6];
        int pat[6], pivot[6], l = 0;
        U h = domain;
        for (int i = 0; i < 6; i++) {
            Word y = form[i];
            int z = 1 << i;
            for (;;) {
                y = sys.reduce(y);
                if (y <= 1) {
                    const static auto mask = []() {
                        array<U, 64> a{};
                        for (int j = 1; j < 64; j++) {
                            for (int k = 0; k < 64; k++) {
                                if (par(j & k)) {
                                    a[j] |= U(1) << k;
                                }
                            }
                        }
                        return a;
                    }();
                    h &= y ? mask[z] : ~mask[z];
                    if (!h) {
                        return 0;
                    }
                    break;
                }
                int t = Xor::first(y & ~Word(1)), j = 0;
                while (j < l && pivot[j] != t) {
                    j++;
                }
                if (j == l) {
                    w[l] = y;
                    pat[l] = z;
                    pivot[l++] = t;
                    break;
                }
                y ^= w[j];
                z ^= pat[j];
            }
        }
        return h;
    }
    // Impose every binary equation true on the surviving phase tuples.
    bool contribute(Xor &sys, U s) const {
        int b = __builtin_ctzll(s);
        if (!(s & (s - 1))) {
            return set(sys, b);
        }
        int base[6] = {};
        for (; s; s &= s - 1) {
            int z = __builtin_ctzll(s) ^ b;
            while (z) {
                int i = __builtin_ctz(z);
                if (base[i]) {
                    z ^= base[i];
                } else {
                    base[i] = z;
                    break;
                }
            }
        }
        for (int i = 0; i < 6; i++) {
            if (!base[i]) {
                int h = 1 << i;
                for (int k = i - 1; k >= 0; k--) {
                    if (par(h & base[k])) {
                        h |= 1 << k;
                    }
                }
                if (!sys.put(sum(h) ^ par(h & b))) {
                    return false;
                }
            }
        }
        return true;
    }
};
struct Phase {
    const Signs &s;
    const Z *y;
    int n, d, a;
    int active[3] = {}; // linear forms, only for the last z columns
    Expr eq[64];
    long long nodes = 0, raw = 0, ok = 0;
    Phase(const Signs &g, const Z *v) : s(g), y(v), n(g.n), d(g.d), a(g.a) {}
    template <class F> void finish(Xor &sys, F &emit) {
        ++raw;
        vector<V> terms(4, V(d));
        terms[0][0] = y[0];
        for (int j = 0; j < 3; j++) {
            Z value = piScale(s.x[j], j >= a);
            for (int k = 0; k < d; k++) {
                if (j < a || par(active[j] & k)) {
                    Word l = sys.reduce(eq[k].form[2 * j]), h = sys.reduce(eq[k].form[2 * j + 1]);
                    assert(l <= 1 && h <= 1);
                    terms[j + 1][k] = value.rot(int(l + 2 * h));
                }
            }
            terms[0][0] = terms[0][0] - terms[j + 1][0];
        }
        for (int k = 0; k < d; k++) {
            assert(y[k] == terms[0][k] + terms[1][k] + terms[2][k] + terms[3][k]);
        }
        for (int j = 1; j < 4; j++) {
            assert(ray(terms[j]));
        }
        // The center has no shared signed checks by the support pattern.
        vector<int> g[4];
        for (int j = 1; j < 4; j++) {
            for (int k = 1; k < j; k++) {
                Z u = dot(terms[j], terms[k]);
                if (u) {
                    if (u.norm() * d != norm(terms[j]) * norm(terms[k])) {
                        return;
                    }
                } else {
                    if (g[j].empty()) {
                        g[j] = checks(expectations(terms[j]));
                    }
                    if (g[k].empty()) {
                        g[k] = checks(expectations(terms[k]));
                    }
                    for (int r : g[j]) {
                        if (find(g[k].begin(), g[k].end(), r) != g[k].end()) {
                            return;
                        }
                    }
                }
            }
        }
        ++ok;
        emit(terms);
    }
    template <class F> void dfs(Xor sys, F &emit) {
        ++nodes;
        int pick = 0;
        U options = 0;
        for (;;) {
            int old = sys.weight, least = 65;
            pick = 0;
            for (int i = 1; i < d; i++) {
                U t = eq[i].restrict_to(sys);
                if (!t || !eq[i].contribute(sys, t)) {
                    return;
                }
                int j = __builtin_popcountll(t);
                if (j > 1 && j < least) {
                    pick = i;
                    options = t;
                    least = j;
                }
            }
            if (!pick) {
                finish(sys, emit);
                return;
            }
            if (old == sys.weight) {
                break;
            }
        }
        for (U w = options; w; w &= w - 1) {
            Xor next = sys;
            if (eq[pick].set(next, __builtin_ctzll(w))) {
                dfs(next, emit);
            }
        }
    }
    template <class F> void phases(F &emit) {
        for (int k = 0; k < d; k++) {
            eq[k] = {};
        }
        int counter = 1;
        for (int j = 0; j < 3; j++) {
            int u = active[j], bits = ((d - 1) ^ (u & -u));
            for (int w = 0; w <= 1; w++) {
                for (int t = 0; t < d; t++) {
                    if (!(t & ~bits) && wt(t) <= 1 + w && (t || u)) {
                        Word v = Word(1) << counter++;
                        for (int k = 0; k < d; k++) {
                            if ((!u || par(k & u)) && (k & t) == t) {
                                eq[k].form[2 * j + w] |= v;
                            }
                        }
                    }
                }
            }
        }
        assert(counter < 88);
        for (int i = 1; i < d; i++) {
            int h = 0;
            for (int j = a; j < 3; j++) {
                if (par(active[j] & i)) {
                    h |= 1 << j;
                }
            }
            for (auto &r : s.exact.at(y[i])) {
                int m = 0, t = 0;
                for (int j = 0; j < 3; j++) {
                    if (r[j] >= 0) {
                        t |= r[j] << (2 * j);
                        if (j >= a) {
                            m |= 1 << j;
                        }
                    }
                }
                if (h == m) {
                    eq[i].domain |= U(1) << t;
                }
            }
            if (!eq[i].domain) {
                return;
            }
        }
        dfs(Xor{}, emit);
    }
    template <class F> void solve(int j, F &emit) {
        if (j == 3) {
            phases(emit);
            return;
        }
        for (int t = 1; t < d; t++) {
            bool ok = true;
            for (int k = a; k < j; k++) {
                if (active[k] == t) {
                    ok = false;
                }
            }
            if (!ok) {
                continue;
            }
            active[j] = t;
            int m = (1 << (j + 1)) - (1 << a);
            for (int i = 1; i < d; i++) {
                int u = 0;
                for (int k = a; k <= j; k++) {
                    u |= par(active[k] & i) << k;
                }
                unsigned allowed = 0;
                for (int l = 0; l < 8; l++) {
                    if ((l & m) == u) {
                        allowed |= one(l);
                    }
                }
                if (!(allowed & s.masks[i])) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                solve(j + 1, emit);
            }
        }
    }
};
vector<V> original(const Chart &H, const Code &c, int slope, int g, int index, int rotation,
                   const vector<V> &terms) {
    int d = H.d, h = c.rank;
    vector<V> ans(4, V(d));
    V sum(d);
    for (int j = 0; j < 4; j++) {
        V out(d);
        for (int i = 0; i < d; i++) {
            out[i] = terms[j][i ^ index];
        }
        for (int m = 1; m < h; m *= 2) {
            for (int b = 0; b < d; b += 2 * m) {
                for (int i = b; i < b + m; i++) {
                    Z a = out[i], v = out[i + m];
                    out[i] = a + v;
                    out[i + m] = a - v;
                }
            }
        }
        for (int i = 0; i < d; i++) {
            Z z = out[i].rot(wt(slope & i) + 2 * par(c.q[i] & g) - rotation + c.k - 5);
            ans[j][c.x[i]] = piScale(z, H.power - 2 - c.k);
        }
        assert(ray(ans[j]));
        sum = add(sum, ans[j]);
    }
    assert(sum == scale(H.v, 32));
    sort(ans.begin(), ans.end());
    return ans;
}
} // namespace words

using namespace words;
// Use every potential high-overlap row of the transform as the origin.
struct Solver {
    Catalog bank;
    set<vector<V>> solutions;
    long long nodes = 0, raw = 0, ok = 0;
    long long trials = 0, left = 0;
    int survived[4] = {};
    Solver(const Chart &H) : bank(H.n, H.N) {}
    int bases = 0;
    long long high = 0, basic = 0, passed = 0;
    int which[4] = {};
    map<array<int, 3>, int> profiles;
    void analyze(const Chart &H, const Code &c, int slope, int g, const Z *out, int w, int lo,
                 int root) {
        int n = H.n, d = H.d, P[64], f = 0, b = 0, nz = 0;
        for (int i = 0; i < d; i++) {
            int m = out[i].norm();
            P[i] = w >= 0 ? m << w : m >> (-w);
            if (m >= lo) {
                high++;
            }
            if (m) {
                nz++;
            }
            if (P[i] > f) {
                b = f;
                f = P[i];
            } else {
                b = max(b, P[i]);
            }
        }
        for (int i = 0; i < d; i++) {
            if (out[i].norm() >= lo) {
                int F = P[i], B = P[i] == f ? b : f;
                for (int z = 0; z <= 3; z++) {
                    int a = 3 - z;
                    if (4000 * F < H.N * (1000 * d - a * root)) {
                        break;
                    }
                    int L = 1000 * d - 2 * root - a * 1000;
                    int E = d * H.N - F;
                    if (B * L > 1000 * E * (3 + z)) {
                        continue;
                    }
                    ++basic;
                    if (!a && d - nz < d / 8 - 1) {
                        continue;
                    }
                    if (z) {
                        int first = 0, size = 1, span[64] = {};
                        bool used[64] = {};
                        used[0] = true;
                        for (int j = 1; j < d; j++) {
                            if (P[i ^ j] * L <= 1000 * E * (z + 1)) {
                                continue;
                            }
                            if (!first) {
                                first = j;
                                continue;
                            }
                            int r = j ^ first;
                            if (used[r]) {
                                continue;
                            }
                            for (int l = 0; l < size; l++) {
                                used[span[l + size] = r ^ span[l]] = true;
                            }
                            size += size;
                        }
                        if (first && (used[first] || d / (2 * size) < z)) {
                            continue;
                        }
                        bool ok = true;
                        for (int j = 1; j < size; j++) {
                            if (P[i ^ span[j]] * L > 1000 * E * a) {
                                ok = false;
                                break;
                            }
                        }
                        if (!ok) {
                            continue;
                        }
                    }
                    ++passed;
                    which[z]++;
                    profiles[{F, B, z}]++;
                    Z y[64];
                    for (int j = 0; j < d; j++) {
                        y[j] = piScale(out[i ^ j], w);
                    }
                    assert(y[0].norm() == F);
                    int rotation = 0;
                    while (y[0].r <= 0 || y[0].i < 0) {
                        rotation++;
                        for (int j = 0; j < d; j++) {
                            y[j] = y[j].rot(1);
                        }
                    }
                    Sig sig;
                    sig.a = a;
                    sig.y0 = y[0];
                    for (int j = 1; j < d; j++) {
                        sig.alphabet.push_back(y[j].canonical());
                    }
                    sort(sig.alphabet.begin(), sig.alphabet.end());
                    sig.alphabet.erase(unique(sig.alphabet.begin(), sig.alphabet.end()),
                                       sig.alphabet.end());
                    for (const Temp &t : bank.find(sig)) {
                        ++trials;
                        Signs s(t, n, a);
                        if (!s.reduce(y)) {
                            continue;
                        }
                        ++left;
                        ++survived[z];
                        Phase solver(s, y);
                        auto emit = [&](const vector<V> &terms) {
                            solutions.insert(original(H, c, slope, g, i, rotation, terms));
                        };
                        solver.solve(a, emit);
                        nodes += solver.nodes;
                        raw += solver.raw;
                        ok += solver.ok;
                    }
                }
            }
        }
    }
};
#include <ctime>
