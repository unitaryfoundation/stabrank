// Lift the weighted columns back through two commuting measurements.
#pragma once
#include "census.hpp"

#include <random>
#include <fstream>
#include <memory>
namespace lifts {
using namespace maps;

// Choose the section that acts by the same Pauli in both halves.
struct Factor {
    Split s;
    vector<int> inv;
    Factor(int d, int p) : s(d, p), inv(d * d / 4) {
        Split t(d, -p);
        for (int j = 1; j < d * d; j++) {
            if (j != abs(p) && commute(j, p, d)) {
                int a = s.restrict_p(j);
                if (t.restrict_p(j) != a) {
                    continue;
                }
                assert(!inv[abs(a)]);
                inv[abs(a)] = a > 0 ? j : -j;
            }
        }
        for (int j = 1; j < (int)inv.size(); j++) {
            assert(inv[j]);
        }
    }
    int down(int j) const { return s.restrict_p(j); }
    int up(int j) const { return j > 0 ? inv[j] : -inv[-j]; }
    V project(const V &v) const { return s.halves(v).first; }
    V lift(const V &v) const { return s.join(v, V(s.d / 2)); }
};
struct Root {
    int p;
    Factor P;
    V f;
    Root(int p) : p(p), P(256, p), f(P.project(cs4())) {}
    int down(int t) const { return P.down(t); }
    int up(int t) const { return P.up(t); }
    V lift(const V &v) const { return P.lift(v); }
    V project(const V &v) const { return P.project(v); }
};
struct Action {
    int anti, src, id;
    int m[128], e[128];
    int idx[4], perm[4], a[4][4];
    int move(int i) const {
        int u = 0;
        for (int j = 0; j < 4; j++) {
            u |= a[j][i >> (2 * idx[j]) & 3] << (2 * j);
        }
        return u;
    }
    int ph(int i) const { return wt(i & (i >> 1) & 85); }
    int power(int i) const { return ph(move(i)) - (1 - 2 * anti) * ph(i); }
    bool transforms(int r, int s) const {
        for (int i = 0; i < 256; i++) {
            int u = i ^ (abs(r) & 255);
            if ((move(u) ^ move(i)) != (abs(s) & 255)) {
                return false;
            }
            int h1 = exponent(r, 256) + 2 * par((abs(r) >> 8) & i);
            int h2 = exponent(s, 256) + 2 * par((abs(s) >> 8) & move(i));
            if (((1 - 2 * anti) * h1 + power(u) - power(i) - h2) & 3) {
                return false;
            }
        }
        return true;
    }
    V act(const V &z) const {
        V y(256);
        for (int i = 0; i < 256; i++) {
            y[move(i)] = (anti ? z[i].conj() : z[i]).rot(power(i));
        }
        return y;
    }
    V operator()(const V &z) const {
        V y(128);
        for (int i = 0; i < 128; i++) {
            y[m[i]] = (anti ? z[i].conj() : z[i]).rot(e[i]);
        }
        return y;
    }
    void init(const Root &R, int dst) {
        assert(anti == 0 || anti == 1);
        for (int j = 0; j < 4; j++) {
            assert(idx[j] >= 0 && idx[j] < 4);
            for (int k = 0; k < j; k++) {
                assert(idx[k] != idx[j]);
            }
            iota(a[j], a[j] + 4, 0);
            for (int t = 0; t < perm[j]; t++) {
                bool ok = next_permutation(a[j], a[j] + 4);
                assert(ok);
            }
        }
        assert(transforms(R.p, R.p));
        assert(transforms(src, dst) || transforms(src, pmul(dst, R.p, 256)));
        auto &s = R.P.s;
        bool seen[128] = {};
        for (int i = 0; i < 128; i++) {
            int k = s.y[i], v = move(k), h = power(k);
            int b = s.pivot;
            if (s.x && (v & b)) {
                v ^= s.x;
                h -= s.h + 2 * par(v & s.z);
            }
            m[i] = (v & (b - 1)) | ((v >> 1) & -b);
            e[i] = h & 3;
            assert(s.y[m[i]] == v && !seen[m[i]]);
            seen[m[i]] = true;
        }
        V z(128);
        for (int j = 0; j < 128; j++) {
            z[j] = {j + 1, 2 * j + 1};
        }
        assert((*this)(R.f) == R.f);
        assert(R.project(act(R.lift(z))) == scale((*this)(z), 2));
    }
};
struct Archive {
    V v;
    vector<V> columns;
    vector<Indices> rows;

    int p = 0, q = 0;
};
struct Library {
    map<int, Archive> original;
    Archive &at(int id) { return original.at(id); }
};
struct Channel {
    int p, q, id;
    vector<V>
        columns; // weighted vectors in the first code, sum across a row is 32 times the projection
    const vector<Indices> *rows;
    Channel(Library &L, const Root &R, int y, int i) : p(R.p), q(y), id(i) {
        auto &a = L.at(id);
        rows = &a.rows;
        Split s(128, R.down(q));
        V h = s.halves(R.f).first;
        vector<Split> extra;
        V b = compress(h, extra);
        assert(extra.size() <= 1 && b.size() == a.v.size());
        Text A(a.v), B(b);
        Match M(A, B);
        M.limit = 120;
        mt19937 seed(19799);
        int round = 0;
        while (!M.match() && round++ < 32) {
            for (auto &[m, z] : A.buckets) {
                shuffle(z.begin(), z.end(), seed);
            }
            for (auto &[m, z] : B.buckets) {
                shuffle(z.begin(), z.end(), seed);
            }
        }
        if (round > 32) {
            cerr << "missing " << p << " " << q << " " << id << endl;
            abort();
        }
        Transform f(Map(M), a.v, b);
        for (auto &v : a.columns) {
            V u = f(v);
            V w = extra.empty() ? scale(u, 2) : extra[0].join(u, V(32));
            columns.push_back(s.join(w, V(64)));
        }
        check(R, 0);
    }
    void check(const Root &R, int) const {
        V goal = scale(add(R.f, apply_p(R.down(q), R.f)), 16);
        for (auto &row : *rows) {
            for (int j = 0; j < 128; j++) {
                Z x{};
                for (int t : row) {
                    x = x + columns[t][j];
                }
                assert(x == goal[j]);
            }
        }
    }
};
bool shortcase(int i) {
    return i == 1;
}
struct Context {
    Root R;
    map<int, Action> act;
    map<int, int> permits, reverse;
    map<int, unique_ptr<Channel>> channels;
    Library &L;
    Context(int p, Library &L) : R(p), L(L) {
        ifstream in(".actions");
        int u, v;
        while (in >> u >> v) {
            Action a{};
            in >> a.id >> a.src >> a.anti;
            for (int j = 0; j < 4; j++) {
                in >> a.idx[j] >> a.perm[j];
            }
            if (u != p) {
                continue;
            }
            a.init(R, v);
            int t = R.down(v);
            assert(!act.count(v) && !permits.count(t));
            act[v] = a;
            permits[t] = a.id;
            reverse[t] = v;
        }
    }
    Channel &get(int q) {
        auto &a = act.at(q);
        auto &h = channels[a.src];
        if (!h) {
            h = make_unique<Channel>(L, R, a.src, a.id);
        }
        return *h;
    }
};
} // namespace lifts
#include <bitset>
namespace lifts {
using ListI = vector<int>;
ListI common(const ListI &a, const ListI &b) {
    ListI h;
    int j = 0;
    for (int u : a) {
        while (j < (int)b.size() && abs(b[j]) < abs(u)) {
            ++j;
        }
        if (j < (int)b.size() && b[j] == u) {
            h.push_back(u);
        }
    }
    return h;
}
ListI binary_order(const ListI &g, int d) {
    ListI h = {0};
    for (int u : g) {
        if (abs(u) > abs(h.back())) {
            int n = h.size();
            for (int i = 0; i < n; ++i) {
                h.push_back(pmul(h[i], u, d));
            }
        }
    }
    assert(h.size() == g.size() + 1);
    return h;
}
template <class F> bool permits_pair(const ListI &g, int d, const F &func) {
    int m = g.size() + 1;
    if (m < 4) {
        return true;
    }
    auto b = binary_order(g, d);
    unsigned opt[128] = {};
    for (int i = 1; i < m; i++) {
        opt[i] = func(-b[i]);
    }
    // A pair retains the kernel of the difference of two linear characters.
    for (int t = 1; t < m; t++) {
        for (int x = 0; x < m; x++) {
            if (x & (t & -t)) {
                continue;
            }
            bool ok = true;
            for (int j = 1; j < m; j++) {
                if (!par(j & t) && !(opt[j] & (1 << par(x & j)))) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                return true;
            }
        }
    }
    return false;
}
int primarytype(int t) {
    int x = abs(t) % 256, z = abs(t) / 256;
    int a = (x | x >> 1) & 85, b = (z | z >> 1) & 85;
    int w = wt(a), l = wt(b & ~a);
    if (l) {
        return w * 100 + l * 10;
    }
    static auto E = expectations(cs4());
    return w * 100 + int((t < 0) != (E[abs(t)] < 0));
}
bool admissible(int t, int phase) {
    int k = primarytype(t);
    if (k == 10 || k == 101) {
        return false;
    }
    if (phase == 0) {
        return true;
    }
    if (k != 20 && k != 40 && k != 110 && k != 200 && k != 201) {
        return false;
    }
    return true;
}
struct Six {
    Context &C;
    map<V, ListI> mem;
    map<ListI, int> scores;
    Six(Context &c) : C(c) {}
    const ListI &group(const V &x) {
        auto [it, ok] = mem.try_emplace(x);
        if (ok) {
            it->second = checks(expectations(x));
            assert(it->second.size() == 127);
        }
        return it->second;
    }
    int quality(const ListI &g) {
        if (g.size() < 3) {
            return 5;
        }
        auto [it, fresh] = scores.try_emplace(g);
        if (!fresh) {
            return it->second;
        }
        int i = 0;
        for (; i < 2; i++) {
            auto test = [&](int t) {
                assert(C.permits.count(t));
                int a = C.R.up(t), b = pmul(a, C.R.p, 256);
                return admissible(a, i) + 2 * admissible(b, i);
            };
            if (!permits_pair(g, 128, test)) {
                break;
            }
        }
        return it->second = i + 1;
    }
    int classify(const vector<V> &z, array<int, 15> &shape) {
        const ListI *G[6];
        for (int i = 0; i < 6; i++) {
            G[i] = &group(z[i]);
        }
        int r = 5, l = 0;
        for (int i = 0; i < 6; i++) {
            for (int j = 0; j < i; j++) {
                auto g = common(*G[i], *G[j]);
                shape[l++] = lg(1 + g.size());
                if (g.size() < 3) {
                    continue;
                }
                if (g.size() >= 7) {
                    for (int k = 0; k < j; k++) {
                        if (common(*G[k], g).size() >= 7) {
                            r = 0;
                        }
                    }
                }
                r = min(r, quality(g));
            }
        }
        sort(shape.rbegin(), shape.rend());
        return r;
    }
};
} // namespace lifts

#include <unordered_map>
#include <numeric>
namespace slices {
using namespace lifts;
using Parts = array<V, 4>;
struct Coordinates {
    Split A, B, C;
    Coordinates(int p, int q)
        : A(128, p), B(64, A.restrict_p(q)), C(64, Split(128, -p).restrict_p(q)) {
        assert(abs(B.p) == abs(C.p));
    }
    Parts operator()(const V &v) const {
        auto [x, y] = A.halves(v);
        auto [a, b] = B.halves(x);
        auto [c, d] = C.halves(y);
        return {a, b, c, d};
    }
    V restore(const Parts &p) const { return A.join(B.join(p[0], p[1]), C.join(p[2], p[3])); }
};
struct Pool {
    unordered_multimap<uint64_t, int> hash;
    vector<V> data;
    Pool() { assert(!intern(V(32))); }
    int intern(const V &v) {
        auto h = hash_v(v);
        auto [i, j] = hash.equal_range(h);
        for (; i != j; i++) {
            if (data[i->second] == v) {
                return i->second;
            }
        }
        int k = data.size();
        data.push_back(v);
        hash.emplace(h, k);
        return k;
    }
};
using Edge = array<Indices, 2>;
using Sorted = array<pair<int, int>, 4>;
Sorted ordered_edge(const Edge &a) {
    Sorted t;
    for (int k = 0; k < 4; k++) {
        t[k] = {a[0][k], a[1][k]};
    }
    sort(t.begin(), t.end());
    return t;
}
Indices sorted(Indices a) {
    sort(a.begin(), a.end());
    return a;
}
struct Slice {
    Context &C;
    int q, r;
    Coordinates X;
    Parts goal;
    Pool pool;
    Slice(Context &c, int q, int r)
        : C(c), q(q), r(r), X(c.R.down(q), c.R.down(r)), goal(X(scale(c.R.f, 32))) {}
    vector<Edge> load(int t, int i, int j, const vector<int> *subset = nullptr) {
        auto &g = C.act.at(t);
        auto &h = C.get(t);
        vector<pair<int, int>> items;
        for (auto &v : h.columns) {
            auto p = X(g(v));
            for (int a = 0; a < 4; a++) {
                if (a != i && a != j) {
                    assert(!norm(p[a]));
                }
            }
            items.emplace_back(pool.intern(p[i]), pool.intern(p[j]));
        }
        vector<Edge> tbl;
        auto append = [&](const Indices &row) {
            Edge b;
            for (int a = 0; a < 4; a++) {
                auto [e, f] = items[row[a]];
                b[0][a] = e;
                b[1][a] = f;
            }
            tbl.push_back(b);
        };
        if (subset) {
            for (int k : *subset) {
                append(h.rows->at(k));
            }
        } else {
            for (auto &row : *h.rows) {
                append(row);
            }
        }
        return tbl;
    }
    long long head = 0, matched = 0, pairs0 = 0;
    template <class F> void meet(int s, F &callback) {
        assert(C.R.down(s) == -pmul(C.R.down(q), C.R.down(r), 128));
        auto A = load(q, 0, 1);
        auto B = load(r, 0, 2);
        bool three = !shortcase(C.act.at(s).id);
        vector<Edge> T;
        if (three) {
            T = load(s, 1, 2);
        }
        struct Index {
            map<Indices, vector<int>> by;
            set<Sorted> tail;
            set<Edge> flat;
            void setup(const vector<Edge> &v, bool full) {
                for (int k = 0; k < int(v.size()); k++) {
                    auto &a = v[k];
                    by[sorted(a[0])].push_back(k);
                    if (full) {
                        tail.insert(ordered_edge(a));
                        flat.insert({sorted(a[0]), sorted(a[1])});
                    }
                }
            }
        } J, K;
        J.setup(B, three);
        K.setup(T, three);
        for (auto &a : A) {
            auto j = J.by.find(sorted(a[0]));
            if (j == J.by.end()) {
                continue;
            }
            auto l = K.by.find(sorted(a[1]));
            if (three && l == K.by.end()) {
                continue;
            }
            bool rev = three && l->second.size() < j->second.size();
            Index &rest = rev ? J : K;
            for (int k : rev ? l->second : j->second) {
                ++head;
                auto &b = rev ? T[k] : B[k];
                if (three && !rest.flat.count({sorted(a[!rev]), sorted(b[1])})) {
                    continue;
                }
                ++pairs0;
                Indices perm = {0, 1, 2, 3};
                do {
                    Indices c;
                    bool ok = true;
                    for (int i = 0; i < 4; i++) {
                        if (a[rev][i] != b[0][perm[i]]) {
                            ok = false;
                            break;
                        }
                        c[i] = b[1][perm[i]];
                    }
                    if (!ok || (three && !rest.tail.count(ordered_edge({a[!rev], c})))) {
                        continue;
                    }
                    ++matched;
                    callback(a[0], a[1], c);
                } while (next_permutation(perm.begin(), perm.end()));
            }
        }
    }
};
struct Panels {
    Library L;
    unique_ptr<Context> c;
    vector<array<int, 8>> rows;
    Panels() {
        ifstream f(".panels");
        array<int, 8> r;
        while (f >> r[0]) {
            for (int j = 1; j < 8; j++) {
                f >> r[j];
            }
            assert(f.good());
            rows.push_back(r);
        }
    }
    Context &context(int p) {
        if (!c || p != c->R.p) {
            c = make_unique<Context>(p, L);
        }
        return *c;
    }
    template <class F> void run(F &f, int first = 0, int last = 1000000, int which = 0) {
        for (int j = first; j < last && j < (int)rows.size(); j++) {
            auto &[p, q, r, s, z, w, a, m] = rows[j];
            if (which && which != p) {
                continue;
            }
            if (shortcase(w)) {
                continue;
            }
            Slice x(context(p), q, r);
            f(j, x, s);
        }
    }
};
} // namespace slices

namespace slices {
// Complete the four surviving columns, then solve the missing two exactly.
// An unsigned group of dimension five meets any six-dimensional space.
// Keeping the opposite sign must give zero or a stabilizer ray.
inline bool possible_pair(const V &v) {
    assert(v.size() == 32);
    static auto probes = []() {
        vector<Split> h;
        for (int p = 1; p < 64; p++) {
            h.emplace_back(32, p);
            h.emplace_back(32, -p);
        }
        return h;
    }();
    Z samples[16];
    for (auto &s : probes) {
        int n = 0, c = 0;
        bool ok = true;
        for (int j = 0; j < 16; j++) {
            int t = s.y[j];
            Z z = v[t];
            if (s.x) {
                z = z + v[t ^ s.x].rot(-s.e[j]);
            }
            samples[j] = z;
            if (z) {
                c++;
                if (!n) {
                    n = z.norm();
                } else if (z.norm() != n) {
                    ok = false;
                    break;
                }
            }
        }
        if (ok && (!c || (!(c & (c - 1)) && ray(V(samples, samples + 16))))) {
            return true;
        }
    }
    return false;
}

struct Restore {
    Slice &x;
    Pool &pool;
    map<pair<int, int>, int> travel;
    map<array<int, 3>, vector<int>> cache;
    map<V, vector<pair<V, V>>> answers;
    long long attempted = 0, cand = 0, passed = 0, sol = 0;
    Restore(Slice &x) : x(x), pool(x.pool) {}
    // Encode a translation combined with a sign character and a phase.
    int path(int a, int b) {
        auto [it, ok] = travel.try_emplace({a, b}, -1);
        if (!ok) {
            return it->second;
        }
        auto &left = pool.data[a], &right = pool.data[b];
        int y = 0;
        while (y < 32 && !left[y]) {
            y++;
        }
        assert(y < 32);
        for (int v = 0; v < 32; v++) {
            if (right[y ^ v]) {
                for (int j = 0; j < 4; j++) {
                    if (right[y ^ v] == left[y].rot(j)) {
                        for (int z = 0; z < 32; z++) {
                            int t = j ^ 2 * par(z & y), i = 0;
                            for (; i < 32; i++) {
                                if (right[i ^ v] != left[i].rot(t + 2 * par(z & i))) {
                                    break;
                                }
                            }
                            if (i == 32) {
                                return it->second = 4 * (z * 32 + v) + t;
                            }
                        }
                    }
                }
            }
        }
        return -1;
    }
    const vector<int> &allowed(int a, int b, int c) {
        assert((a || b) && (a || c));
        auto [it, ok] = cache.try_emplace({a, b, c});
        auto &r = it->second;
        if (!ok) {
            return r;
        }
        int m = !!a + !!b + !!c;
        if (m == 1) {
            for (auto &w : shifts(pool.data[a])) {
                r.push_back(pool.intern(w));
            }
        } else if (m == 2) {
            if (path(a ? a : b, c ? c : b) >= 0) {
                r.push_back(0);
            }
        } else {
            int j = path(a, b);
            if (j < 0 || path(a, c) < 0) {
                return r;
            }
            V w = apply_p(j / 4, pool.data[c]);
            for (auto &v : w) {
                v = v.rot(j - exponent(j / 4, 32));
            }
            r.push_back(pool.intern(w));
            r.push_back(pool.intern(scale(w, -1)));
        }
        return r;
    }
    template <class F>
    void finish(const Indices &a, const Indices &b, const Indices &c, F &result) {
        const vector<int> *opts[4];
        long long count = 1;
        for (int j = 0; j < 4; j++) {
            opts[j] = &allowed(a[j], b[j], c[j]);
            if (opts[j]->empty()) {
                return;
            }
            count *= opts[j]->size();
        }
        assert(count <= 8 * 129);
        attempted++;
        Indices d;
        auto &v = pool.data;
        for (int e : *opts[0]) {
            for (int f : *opts[1]) {
                for (int g : *opts[2]) {
                    for (int h : *opts[3]) {
                        ++cand;
                        d = {e, f, g, h};
                        V w = x.goal[3];
                        for (int r : d) {
                            for (int j = 0; j < 32; j++) {
                                w[j] = w[j] - v[r][j];
                            }
                        }
                        int sc = simplify(w);
                        if (!sc || ray(w)) {
                            continue;
                        }
                        if (answers.size() >= 9000) {
                            answers.clear();
                        }
                        auto [it, add0] = answers.try_emplace(w);
                        if (add0) {
                            if (possible_pair(w)) {
                                it->second = pairs(w);
                            }
                        }
                        if (it->second.empty()) {
                            continue;
                        }
                        passed++;
                        vector<V> ans(6);
                        for (int j = 0; j < 4; j++) {
                            ans[j] = scale(x.X.restore({v[a[j]], v[b[j]], v[c[j]], v[d[j]]}), 2);
                            assert(ray(ans[j]));
                        }
                        for (auto &[y, z] : it->second) {
                            ans[4] = x.X.restore({v[0], v[0], v[0], scale(y, sc)});
                            ans[5] = x.X.restore({v[0], v[0], v[0], scale(z, sc)});
                            assert(ray(ans[4]) && ray(ans[5]));
                            sol++;
                            result(ans);
                        }
                    }
                }
            }
        }
    }
    template <class F> void search(int s, F &callback) {
        auto visit = [&](auto &a, auto &b, auto &c) { finish(a, b, c, callback); };
        x.meet(s, visit);
    }
};
} // namespace slices
namespace lifts {
// Minimal quartets are catalogued after decoding every fixed check. Use the
// uncompressed six-bit intersection size to identify the thin cases.
int maximum_pair(const vector<vector<int>> &groups, const Indices &row, int extra) {
    int best = 0;
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < i; j++) {
            best = max(best, lg(1 + common(groups[row[i]], groups[row[j]]).size()));
        }
    }
    return extra + best;
}
const set<int> five_bits = {4, 34}, six_bits = {22, 32, 76, 108};
void catalogs(Library &L) {
    ifstream in("positive");
    int id, p, q, count = 0, total = 0;
    set<int> thin;
    while (in >> id >> p >> q) {
        Chart H(p, q);
        V v = H.v;
        simplify(v);
        assert(norm(v) > 0 && checks(expectations(v)).empty());
        if (shortcase(id)) {
            assert(H.n == 4);
            Triples T(v);
            assert(!T.raycount && T.answers.size() == 16);
            continue;
        }
        assert(H.n == 5 || H.n == 6);
        assert(primitive(v)[0] * 2 <= 256);
        Study S(v);
        assert(!S.rays);
        if (S.yes >= 3 * (H.d - 1)) {
            Triples T(v);
            assert(T.answers.empty() && !T.raycount);
        }
        Solver solver(H);
        survey(H, solver);
        assert(solver.solutions.empty());
        Book book(v);
        book.compute(S);
        assert(!book.tuples.empty());
        vector<vector<int>> groups;
        for (auto &x : book.list) {
            auto g = checks(expectations(x));
            assert(g.size() == v.size() - 1);
            groups.push_back(move(g));
        }
        for (auto &t : book.tuples) {
            int h = maximum_pair(groups, t, 6 - H.n);
            assert(h >= 1);
            if (h == 1) {
                assert(id == 108);
            }
            if (h <= 2) {
                assert((H.n == 5 ? five_bits : six_bits).count(id));
                thin.insert(id);
            }
        }
        count++;
        total += book.tuples.size();
        Archive &a = L.original[id];
        assert(!a.p);
        a.p = p;
        a.q = q;
        a.v = v;
        a.columns = move(book.list);
        a.rows = move(book.tuples);
        cout << "Seed " << id << ", weighted quartets: " << a.rows.size() << endl;
    }
    assert(in.eof() && count == 13 && total == 183118);
    assert(thin.size() == five_bits.size() + six_bits.size());
}
void all_planes(slices::Panels &P) {
    map<int, int> by_root;
    int jobs = 0, triples = 0, restricted = 0;
    for (auto &r : P.rows) {
        if (shortcase(r[5])) {
            assert(shortcase(r[4]) && shortcase(r[6]));
        }
    }
    auto visit = [&](int, slices::Slice &x, int s) {
        ++jobs;
        Six S(x.C);
        auto examine = [&](const vector<V> &sol) {
            for (int i = 0; i < 128; i++) {
                Z a{};
                for (auto &y : sol) {
                    a = a + y[i];
                }
                assert(a == x.C.R.f[i] * 256);
            }
            int p = x.C.R.p;
            ++by_root[p];
            array<int, 15> prof{};
            int t = S.classify(sol, prof);
            if (t == 0) {
                ++triples;
                return;
            }
            assert(p == 1280 && (t == 1 || t == 2));
            ++restricted;
        };
        slices::Restore r(x);
        r.search(s, examine);
        if (jobs % 25 == 0) {
            cout << "Planes checked: " << jobs << endl;
        }
    };
    assert(P.rows.size() == 174);
    P.run(visit);
    assert(jobs == 155 && triples == 1760 && restricted == 90748);
    assert(by_root.size() == 2 && by_root.at(1280) == 92326 && by_root.at(-5) == 182);
    cout << "Planes with at least two rank-four outcomes: " << jobs
         << ", rejected by triple test: " << triples << ", by pair test: " << restricted << endl;
}
} // namespace lifts
