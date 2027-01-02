// Three populated sectors after a local measurement.
#pragma once
#include "local.hpp"

namespace sector {
using namespace geom9;
using Row = array<int, 4>;
using Key = pair<int, int>;
using Sig = vector<int>;
using Problem = array<int, 6>;

// The two branch vectors b_e. All rows here are scaled to sum to 32 b_e.
// A key records an unsigned group and a squared norm in the common scale.
struct Deck {
    vector<Sig> rows[2][2];
    map<Key, int> ids;
    map<Sig, int> gid;
    vector<int> groups = {0};
    vector<V> witness = {V()};
    map<V, array<int, 2>> memo;
    array<int, 2> keys(const V &v) {
        auto [it, ok] = memo.try_emplace(v);
        if (ok) {
            Sig u = local::unsigned_group(v);
            int g = gid.try_emplace(u, gid.size() + 1).first->second;
            int m = norm(v);
            assert(m == 8192 || m == 16384 || m == 32768);
            for (int j : {0, 1}) {
                auto [pos, fresh] = ids.try_emplace({g, m * (1 + j)}, ids.size() + 1);
                it->second[j] = pos->second;
                if (fresh) {
                    groups.push_back(g);
                    V b = v;
                    if (j) {
                        for (auto &z : b) {
                            z = z * Z{1, 1};
                        }
                    }
                    witness.push_back(std::move(b));
                }
            }
        }
        return it->second;
    }
    void add_row(vector<V> terms, int factor) {
        for (V &v : terms) {
            v = scale(v, factor);
        }
        for (int e : {0, 1}) {
            V t(32);
            Sig row[2];
            for (V &v : terms) {
                if (e) {
                    for (int y = 0; y < 32; y++) {
                        v[y] = v[y].rot(-par(y));
                    }
                }
                auto k = keys(v);
                for (int j : {0, 1}) {
                    row[j].push_back(k[j]);
                }
                t = add(t, v);
            }
            assert(t == scale(local::branch(5, e), 32));
            for (int j : {0, 1}) {
                sort(row[j].begin(), row[j].end());
                rows[e][j].push_back(std::move(row[j]));
            }
        }
    }
    Deck() {
        V v = local::branch(5, 0);
        Triples T(v);
        assert(T.answers.size() == 16 && !T.raycount);
        for (auto &row : T.answers) {
            add_row(row, 8);
        }
        Chart H(131072, -192);
        H.v = v;
        H.n = 5;
        H.d = 32;
        H.N = 16;
        H.power = 8;
        Solver solver(H);
        survey(H, solver);
        assert(solver.solutions.size() == 960);
        for (auto &row : solver.solutions) {
            add_row(row, 1);
        }
        Study S(v);
        assert(!S.rays);
        Book book(v);
        book.compute(S, true);
        vector<Sig> gr;
        for (auto &u : book.list) {
            gr.push_back(checks(expectations(u)));
        }
        for (auto &r : book.tuples) {
            if (maximum_pair(gr, r, 0) <= 1) {
                vector<V> a;
                for (int z : r) {
                    a.push_back(book.list[z]);
                }
                add_row(a, 4);
            }
        }
        assert(rows[0][0].size() == 64624 && gid.size() == 4210 && memo.size() == 36000);
        for (int e : {0, 1}) {
            for (int a : {0, 1}) {
                for (auto &r : rows[e][a]) {
                    set<int> seen;
                    for (int id : r) {
                        assert(seen.insert(groups[id]).second);
                    }
                }
            }
        }
        cout << "Five-bit lists: 16 triples, 960 unshared and 63648 shared quartets." << endl;
    }
    // A triple cannot meet any compatible list at the same parity with the
    // other scale. Two triples also necessarily repeat a group with unequal mass.
    void same_sign() const {
        for (int e : {0, 1}) {
            for (int j : {0, 1}) {
                for (auto &x : rows[e][j]) {
                    if (x.size() != 3) {
                        break;
                    }
                    for (auto &y : rows[e][1 - j]) {
                        bool conflict = false;
                        for (int a : x) {
                            for (int b : y) {
                                assert(a != b);
                                conflict |= groups[a] == groups[b];
                            }
                        }
                        if (y.size() == 3) {
                            assert(conflict);
                        }
                    }
                }
            }
        }
    }
    // A term occurs in at most two of the three sectors. Remove a row
    // when it cannot supply enough matches with the other two lists.
    void short_lists(int different) const {
        vector<Sig> t[3] = {rows[0][1], rows[different == 2][0], rows[different != 0][0]};
        bool changed;
        do {
            changed = false;
            for (int j = 0; j < 3; j++) {
                vector<int> bound(ids.size() + 1);
                for (int l = 1; l <= 2; l++) {
                    for (auto &a : t[(j + l) % 3]) {
                        for (int x : a) {
                            bound[x] |= l;
                        }
                    }
                }
                changed |= erase_if(t[j], [&](const Sig &a) {
                               int k = a.size(), du = 0, dv = 0, c = 0;
                               for (int x : a) {
                                   du += bool(bound[x] & 1);
                                   dv += bool(bound[x] & 2);
                                   c += bool(bound[x]);
                               }
                               return du < k - 3 || dv < k - 3 || c < 2 * k - 6;
                           }) > 0;
            }
        } while (changed);
        if (different < 2) {
            for (auto &u : t) {
                assert(u.size() == 16 && u.back().size() == 3);
            }
            return;
        }
        // Three quartets would give exactly two terms per pair of sectors.
        set<Key> pair_keys;
        for (auto &a : t[1]) {
            if (a.size() == 4) {
                for (int j = 0; j < 4; j++) {
                    for (int k = 0; k < j; k++) {
                        pair_keys.emplace(a[k], a[j]);
                    }
                }
            }
        }
        assert(t[1] == t[2]);
        for (auto &a : t[0]) {
            if (a.size() == 4) {
                for (int j = 1; j <= 3; j++) {
                    int c = 1 + (j % 3), d = 1 + (c % 3);
                    if (c > d) {
                        swap(c, d);
                    }
                    assert(!pair_keys.count({a[0], a[j]}) || !pair_keys.count({a[c], a[d]}));
                }
            }
        }
    }
};

// A permutation of the six physical sites or an even twist acts on
// unsigned groups in the same way for both choices of the last parity.
V move6(const V &a, int j, int e) {
    V b(32);
    for (int x = 0; x < 32; x++) {
        int y = x + 32 * (e ^ par(x));
        Z z = a[x];
        if (j < 5) {
            y ^= (((y ^ (y >> 1)) >> j & 1) * (3 << j));
        } else {
            z = z.rot(1 - wt(y & 3)), y ^= 3;
        }
        b[y & 31] = z;
    }
    return b;
}

struct Tests {
    Deck &d;
    vector<Sig> act;
    Tests(Deck &d) : d(d) {
        for (int j = 0; j < 6; j++) {
            for (int e : {0, 1}) {
                V v = local::branch(5, e);
                assert(move6(v, j, e) == v);
            }
            Sig u(d.groups.size());
            for (int k = 1; k < int(u.size()); k++) {
                V a = d.witness[k];
                simplify(a);
                Sig h = local::unsigned_group(move6(a, j, 0));
                if (j == 4) {
                    assert(h == local::unsigned_group(move6(a, j, 1)));
                }
                u[k] = d.ids.at({d.gid.at(h), norm(d.witness[k])});
            }
            for (int k = 1; k < int(u.size()); k++) {
                assert(u[u[k]] == k);
            }
            act.push_back(u);
        }
    }
    map<Problem, int> covered;
    vector<int> targets;
    vector<Problem> tasks;
    void submit(Problem p, int target) {
        sort(p.begin(), p.end());
        int n = tasks.size();
        auto [pos, ok] = covered.try_emplace(p, n);
        if (!ok) {
            targets[pos->second] |= 1 << target;
            return;
        }
        targets.push_back(1 << target);
        tasks.push_back(p);
        vector<Problem> orbit = {p};
        for (int i = 0; i < int(orbit.size()); i++) {
            for (auto &f : act) {
                auto t = orbit[i];
                for (auto &x : t) {
                    x = f[x];
                }
                sort(t.begin(), t.end());
                if (covered.try_emplace(t, n).second) {
                    orbit.push_back(t);
                }
            }
        }
    }
    // One triple and a triple or quartet, with opposite parities. The other
    // sector needs at least five terms. No term in both lists is available.
    void test(int i, int j, int k, int c) {
        for (auto &x : d.rows[0][i]) {
            if (x.size() != 3) {
                break;
            }
            for (auto &y : d.rows[1][j]) {
                int e = 0;
                bool ok = true;
                for (int u : x) {
                    for (int v : y) {
                        if (d.groups[u] == d.groups[v]) {
                            if (u != v) {
                                ok = false;
                            }
                            ++e;
                        }
                    }
                }
                if (!ok || int(y.size()) > 3 + e) {
                    continue;
                }
                int fresh = 3 - int(y.size()) + e;
                Sig z;
                set_symmetric_difference(x.begin(), x.end(), y.begin(), y.end(), back_inserter(z));
                if (fresh + int(z.size()) < 5) {
                    continue;
                }
                assert(fresh == 0);
                for (int m = 0; m < (1 << z.size()); m++) {
                    if (wt(m) >= 5) {
                        Problem t = {};
                        int pos = 0;
                        for (int l = 0; l < int(z.size()); l++) {
                            if (m >> l & 1) {
                                t[pos++] = z[l];
                            }
                        }
                        submit(t, 2 * c + k);
                    }
                }
            }
        }
    }
};
using lift4::hash_v;
V wanted(int s) {
    V a(32);
    for (int j = 0; j < 32; j++) {
        a[j] = Z{32, 32 * (s & 1)}.rot((wt(j) + 1 - (s >> 1)) / 2);
    }
    return a;
}
using Hash = uint64_t;
struct Lookup {
    vector<int> next, slot;
    vector<Hash> value;
    int bit;
    int index(Hash x) const { return int((x * 11995408973635179863ULL) >> (64 - bit)); }
    Lookup(int n) : next(1 << n), slot(1 << (n + 2), -1), value(1 << n), bit(n + 2) {}
    void put(int p, Hash x) {
        int i = index(x);
        next[p] = slot[i];
        slot[i] = p;
        value[p] = x;
    }
};
long long hunt(const vector<vector<V>> &opts, const V &target) {
    int n = opts.size();
    long long res = 0;
    vector<array<Hash, 128>> h(n);
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < 128; j++) {
            h[i][j] = hash_v(opts[i][j + 1]);
        }
    }
    bool six = n == 6;
    Lookup L(six ? 21 : 14);
    for (int i = 0; i < 128; i++) {
        for (int j = 0; j < 128; j++) {
            for (int k = 0; k < (six ? 128 : 1); k++) {
                L.put(i + j * 128 + k * 16384, h[0][i] + h[1][j] + (six ? h[2][k] : 0));
            }
        }
    }
    auto t = hash_v(target);
    for (int i = 0; i < 128; i++) {
        for (int j = 0; j < 128; j++) {
            for (int k = 0; k < 128; k++) {
                Hash y = t - h[n - 3][i] - h[n - 2][j] - h[n - 1][k];
                for (int m = L.slot[L.index(y)]; m != -1; m = L.next[m]) {
                    if (L.value[m] == y) {
                        V v = target;
                        for (int a = 0; a < n - 3; a++) {
                            v = add(v, opts[a][1 + (m >> (7 * a) & 127)], -1);
                        }
                        v = add(v, opts[n - 3][1 + i], -1);
                        v = add(v, opts[n - 2][1 + j], -1);
                        v = add(v, opts[n - 1][1 + k], -1);
                        if (!norm(v)) {
                            res++;
                        }
                    }
                }
            }
        }
    }
    return res;
}
void run() {
    Deck d;
    d.same_sign();
    for (int j = 0; j < 3; j++) {
        d.short_lists(j);
    }
    Tests h(d);
    for (int c : {0, 1}) {
        for (int k : {0, 1, 2}) {
            if (k == 2 || c == int(k == 1)) {
                h.test(k == 0, k == 1, k == 2, c);
            }
        }
    }
    int fives = 0, sixes = 0;
    for (int j = 0; j < int(h.tasks.size()); j++) {
        auto p = h.tasks[j];
        vector<vector<V>> opts;
        for (int x : p) {
            if (x) {
                opts.push_back(shifts(d.witness[x]));
            }
        }
        assert(opts.size() == 5 || opts.size() == 6);
        if (opts.size() == 5) {
            fives++;
        } else {
            sixes++;
        }
        for (int s = 0; s < 4; s++) {
            if ((h.targets[j] >> s) & 1) {
                assert(hunt(opts, wanted(s)) == 0);
            }
        }
    }
    assert(fives == 31 && sixes == 6);
    cout << "Long sectors: 31 five-term and 6 six-term lists excluded." << endl;
}
} // namespace sector
