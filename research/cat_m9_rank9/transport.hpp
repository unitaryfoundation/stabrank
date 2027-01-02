// Verified changes of Pauli coordinates and weighted quartet catalogs.
#pragma once
#include "branches.hpp"

#include <iostream>
using namespace amp;
struct Text {
    int p, q, d, k;
    vector<int> e;
    vector<pair<int, int>> stat;
    map<int, vector<int>> buckets;
    Text(const V &v) : p(0), q(0) {
        d = v.size();
        k = lg(d);
        e = primitive(v);
        for (int j = 1; j < d * d; j++) {
            buckets[abs(e[j])].push_back(j);
        }
        for (auto &[m, items] : buckets) {
            stat.push_back({m, (int)items.size()});
        }
    }
};
// A limited search is only a way to suggest witnesses. Map verifies each success.
struct Match {
    Text &A;
    Text &B;
    int d;
    vector<int> x, y, phase, member, image;
    int nodes = 0, limit = 400;
    int anti = 0;
    Match(Text &a, Text &b)
        : A(a), B(b), d(a.d), x(d * d), y(d * d), phase(d * d), member(d * d), image(d * d) {}
    int cosine(int g, int h) {
        return (exponent(g, d) + exponent(h, d) + 2 * par((g / d) & h) - exponent(g ^ h, d)) & 3;
    }
    bool candidate(int u, int v, int n, int sgn) {
        for (int i = 1; i < n; i *= 2) {
            if (commute(u, x[i], d) != commute(v, y[i], d)) {
                return false;
            }
        }
        for (int i = 0; i < n; i++) {
            int a = A.e[x[i] ^ u], b = B.e[y[i] ^ v];
            if (abs(a) != abs(b)) {
                return false;
            }
            if (a) {
                int t = cosine(y[i], v) - (anti ? -1 : 1) * cosine(x[i], u);
                assert(!(t & 1));
                int sign = phase[i] ^ sgn ^ ((t >> 1) & 1);
                if ((a < 0) != (sign ^ (b < 0))) {
                    return false;
                }
            }
        }
        return true;
    }
    bool go(int n) {
        if (n == d * d) {
            return true;
        }
        if (++nodes > limit) {
            return false;
        }
        int u = 0;
        vector<pair<int, int>> list;
        vector<pair<int, int>> order;
        for (auto &entry : A.stat) {
            order.push_back({entry.second, entry.first});
        }
        sort(order.begin(), order.end());
        for (auto [size, m] : order) {
            auto &b = A.buckets.at(m);
            for (int a : b) {
                if (!member[a]) {
                    u = a;
                    break;
                }
            }
            if (u) {
                break;
            }
        }
        assert(u);
        for (int v : B.buckets[abs(A.e[u])]) {
            if (!image[v]) {
                for (int s = 0; s < 2; s++) {
                    if (candidate(u, v, n, s)) {
                        list.push_back({v, s});
                    }
                }
            }
        }
        for (auto [v, t] : list) {
            for (int i = 0; i < n; i++) {
                member[x[n + i] = x[i] ^ u] = 1;
                image[y[n + i] = y[i] ^ v] = 1;
                int a = cosine(y[i], v) - (anti ? -1 : 1) * cosine(x[i], u);
                phase[n + i] = phase[i] ^ t ^ ((a >> 1) & 1);
            }
            if (go(n * 2)) {
                return true;
            }
            for (int i = 0; i < n; i++) {
                member[x[n + i]] = image[y[n + i]] = 0;
            }
            if (nodes > limit) {
                break;
            }
        }
        return false;
    }
    bool force(int u, int v, int n) {
        int i = abs(u), j = abs(v);
        int t = (u < 0) ^ (v < 0);
        if (!i || !j || member[i] || image[j] || !candidate(i, j, n, t)) {
            return false;
        }
        for (int r = 0; r < n; r++) {
            member[x[n + r] = x[r] ^ i] = 1;
            image[y[n + r] = y[r] ^ j] = 1;
            int a = cosine(y[r], j) - (anti ? -1 : 1) * cosine(x[r], i);
            phase[n + r] = phase[r] ^ t ^ ((a >> 1) & 1);
        }
        return true;
    }
    bool force_map(pair<int, int> a, pair<int, int> b, int t) {
        nodes = 0;
        anti = t;
        return force(a.first, b.first, 1) &&
               (a.second ? force(a.second, b.second, 2) && go(4) : go(2));
    }
    bool match() {
        for (anti = 0; anti < 2; anti++) {
            nodes = 0;
            if (go(1)) {
                return true;
            }
        }
        return false;
    }
};

#include <tuple>
#include <ctime>
namespace maps {
using Pair = pair<int, int>;
struct Map {
    int d, anti;
    vector<int> image;
    Map(const Match &M) : d(M.d), anti(M.anti), image(d * d) {
        vector<bool> seen(d * d);
        for (int i = 1; i < d * d; i++) {
            assert(M.x[i] > 0 && M.y[i] > 0 && !image.at(M.x[i]) && !seen.at(M.y[i]));
            seen[M.y[i]] = true;
            image[M.x[i]] = M.y[i] * (M.phase[i] ? -1 : 1);
        }
        // Check a signed symplectic basis with its extension, including antiunitary signs.
        for (int x = 1; x < d * d; x <<= 1) {
            for (int y = 0; y < d * d; y++) {
                int u = image[x], v = image[y], w = image[x ^ y];
                assert((abs(u) ^ abs(v)) == abs(w));
                int a = exponent(x, d) + exponent(y, d) - exponent(x ^ y, d) + 2 * par((x / d) & y);
                int b = exponent(u, d) + exponent(v, d) - exponent(w, d) +
                        2 * par((abs(u) / d) & abs(v));
                assert(((a + (anti ? b : -b)) & 3) == 0);
            }
        }
        for (int j = 0; j < d * d; j++) {
            int t = image[j];
            assert(M.A.e[j] == (t < 0 ? -1 : 1) * M.B.e[abs(t)]);
        }
    }
    int operator()(int i) const { return i < 0 ? -image[-i] : image[i]; }
    Pair operator()(Pair a) const {
        int p = (*this)(a.first), q = (*this)(a.second);
        if (q && q < p) {
            swap(p, q);
        }
        return {p, q};
    }
};
// Partition single and double searches under verified symmetries of one target.
struct Cases {
    Text H;
    Study &S;
    int n;
    map<Pair, int> index;
    vector<Pair> points;
    map<vector<int>, vector<int>> groups;
    vector<int> parent, rank;
    vector<Map> aut;
    int trials = 0;
    int root(int j) {
        if (parent[j] == j) {
            return j;
        }
        return parent[j] = root(parent[j]);
    }
    bool merge(int x, int y) {
        int a = root(x), b = root(y);
        if (a == b) {
            return false;
        }
        if (rank[a] < rank[b]) {
            swap(a, b);
        }
        parent[b] = a;
        rank[a] += rank[b];
        return true;
    }
    bool enlist(const Map &M) {
        bool added = false;
        for (int i = 0; i < n; i++) {
            int j = index.at(M(points[i]));
            if (merge(i, j)) {
                added = true;
            }
        }
        if (added) {
            aut.push_back(M);
        }
        return added;
    }
    vector<int> typ(int p) {
        if (!p) {
            return {};
        }
        auto &g = S.row.at(p);
        return {g.e, (int)g.L.size(), (int)g.good.size(), H.e[abs(p)] * (p < 0 ? -1 : 1)};
    }
    void add(Pair a) {
        auto u = typ(a.first), v = typ(a.second);
        if (u > v) {
            swap(u, v);
        }
        u.insert(u.end(), v.begin(), v.end());
        groups[u].push_back(points.size());
        index[a] = points.size();
        points.push_back(a);
    }
    Cases(Study &s) : H(s.v), S(s) {
        for (auto &[p, e] : S.row) {
            if (e.e <= 1) {
                add({p, 0});
            }
            for (int q : e.good) {
                if (q > p) {
                    add({p, q});
                }
            }
        }
        n = points.size();
        parent.resize(n);
        iota(parent.begin(), parent.end(), 0);
        rank.assign(n, 1);
    }
    bool seek(int i, int j, int budget = 18) {
        auto a = points[i], b = points[j];
        ++trials;
        for (int swapbits = 0; swapbits <= int(b.second != 0); swapbits++) {
            if (swapbits) {
                swap(b.first, b.second);
            }
            if (typ(a.first) != typ(b.first)) {
                continue;
            }
            for (int anti : {0, 1}) {
                Match M(H, H);
                M.limit = budget;
                if (M.force_map(a, b, anti)) {
                    return enlist(Map(M));
                }
            }
        }
        return false;
    }
    void build() {
        for (auto &[t, items] : groups) {
            if (items.size() > 1) {
                int r = 0;
                for (int i : items) {
                    for (int j : items) {
                        if (i >= j || root(i) == root(j)) {
                            continue;
                        }
                        if (++r > 24) {
                            break;
                        }
                        seek(i, j);
                    }
                }
            }
        }
    }
    vector<Pair> starts() {
        set<int> seen;
        vector<Pair> out;
        for (int i = 0; i < n; i++) {
            if (seen.insert(root(i)).second) {
                out.push_back(points[i]);
            }
        }
        return out;
    }
};
} // namespace maps

namespace maps {
// Lift the signed Pauli images to a map of vectors, normalized on the given target.
struct Transform {
    int d, anti;
    vector<V> basis;
    Z a;
    int den = 0;
    V multiply(const V &v) const {
        V ans(d);
        for (int j = 0; j < d; j++) {
            if (v[j]) {
                Z x = anti ? v[j].conj() : v[j];
                for (int i = 0; i < d; i++) {
                    ans[i] = ans[i] + x * basis[j][i];
                }
            }
        }
        return ans;
    }
    V operator()(const V &v) const {
        auto w = multiply(v);
        for (auto &x : w) {
            Z t = x * a;
            assert(t.r % den == 0 && t.i % den == 0);
            x = {t.r / den, t.i / den};
        }
        return w;
    }
    Transform(const Map &m, const V &src, const V &dst) : d(m.d), anti(m.anti), basis(d) {
        for (int i = 0; i < d; i++) {
            V z(d);
            z[i] = {1};
            for (int t = 1; t < d; t *= 2) {
                z = add(z, apply_p(m(d * t), z));
            }
            if (simplify(z)) {
                basis[0] = z;
                break;
            }
        }
        assert(norm(basis[0]) > 0);
        for (int t = 1; t < d; t *= 2) {
            for (int j = 0; j < t; j++) {
                basis[t + j] = apply_p(m(t), basis[j]);
            }
        }
        auto y = multiply(src);
        for (int i = 0; i < d; i++) {
            if (y[i]) {
                a = dst[i] * y[i].conj();
                den = y[i].norm();
                int g = gcd(den, gcd(a.r, a.i));
                a.r /= g;
                a.i /= g;
                den /= g;
                break;
            }
        }
        assert(den > 0 && (*this)(src) == dst);
    }
};
using Indices = array<int, 4>;
struct Hasher {
    uint64_t operator()(const Indices &a) const {
        uint64_t u = 0;
        for (int x : a) {
            u = u * UINT64_C(0x9e3779b97f4a7c15) + x;
        }
        return u;
    }
};
struct Book {
    V v;
    vector<V> list;
    vector<Indices> tuples;
    map<V, int> ref;
    unordered_set<Indices, Hasher> known;
    int initial = 0;
    Book(V v) : v(v) {}
    int get(const V &x) {
        auto [it, ok] = ref.try_emplace(x, list.size());
        if (ok) {
            assert(ray(x));
            list.push_back(x);
        }
        return it->second;
    }
    void addrow(Indices a) {
        sort(a.begin(), a.end());
        if (known.insert(a).second) {
            tuples.push_back(a);
        }
    }
    void insert(const vector<V> &t) {
        Indices row;
        for (int i = 0; i < 4; i++) {
            row[i] = get(t[i]);
        }
        addrow(row);
    }
    void check() {
        for (auto &t : tuples) {
            for (int j = 0; j < (int)v.size(); j++) {
                Z x{};
                for (int k : t) {
                    x = x + list[k][j];
                }
                assert(x == v[j] * 8);
            }
        }
    }
    void expand(const vector<Map> &aut) {
        vector<Transform> lift;
        for (auto &m : aut) {
            lift.emplace_back(m, v, v);
        }
        vector<vector<int>> images(aut.size());
        for (int l = 0; l < (int)tuples.size(); l++) {
            for (int j = 0; j < (int)lift.size(); j++) {
                auto &cache = images[j];
                Indices a = tuples[l];
                for (int &k : a) {
                    if (k >= int(cache.size())) {
                        cache.resize(list.size(), -1);
                    }
                    if (cache[k] < 0) {
                        cache[k] = get(lift[j](list[k]));
                    }
                    k = cache[k];
                }
                addrow(a);
            }
        }
        check();
    }
    void compute(Study &S, bool allow_split = false) {
        Cases C(S);
        C.build();
        auto a = C.starts();
        for (auto [p, q] : a) {
            Rec r;
            if (q) {
                cross(r, S.v, S.row.at(p), S.row.at(q));
            } else {
                single(r, S.v, S.row.at(p));
            }
            assert(allow_split || !r.triple);
            for (auto &t : r.sol) {
                insert(t);
            }
        }
        initial = tuples.size();
        expand(C.aut);
    }
};
} // namespace maps
