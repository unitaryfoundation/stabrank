// Comparison of rank-three branches and the small incidence test.
#pragma once
#include "planes.hpp"

namespace local {
using namespace geom9;

V branch(int n, int e) {
    int d = 1 << n;
    V v(d);
    for (int y = 0; y < d; y++) {
        v[y] = Z{1, 0}.rot((wt(y) + 1 - e) / 2);
    }
    return v;
}

// All triples, not just one representative, are needed for the comparison of
// two slices. The factor four is the common output scale of Triples.
using Group = vector<int>;
Group unsigned_group(const V &u) {
    auto g = checks(expectations(u));
    assert(g.size() == u.size() - 1);
    for (int &x : g) {
        x = abs(x);
    }
    return g;
}

void triple_facts(int n) {
    map<Group, Group> partner;
    set<Group> small, large;
    for (int e : {0, 1}) {
        V target = branch(n, e);
        Triples T(target);
        assert(T.raycount == 0 && T.answers.size() == 16);
        int N = norm(target);
        set<Group> sparse, full;
        map<V, int> where;
        int j = 0;
        for (auto &row : T.answers) {
            vector<Group> both;
            for (auto &v : row) {
                assert(where.emplace(v, j).second);
                auto g = unsigned_group(v);
                if (norm(v) == 4 * N) {
                    sparse.insert(g);
                } else {
                    assert(norm(v) == 8 * N);
                    full.insert(g);
                    both.push_back(g);
                }
            }
            assert(both.size() == 2);
            for (int t : {0, 1}) {
                auto [it, ok] = partner.try_emplace(both[t], both[1 - t]);
                assert(it->second == both[1 - t]);
            }
            ++j;
        }
        assert(where.size() == 48 && full.size() == 32 && sparse.size() == 1);
        small.insert(sparse.begin(), sparse.end());
        large.insert(full.begin(), full.end());
        int pairs = 0;
        for (auto &[x, r] : where) {
            for (auto &[y, s] : where) {
                if (x < y) {
                    V d = add(x, y, -1);
                    // Distinct rays, including the sparse rays sharing an unsigned group.
                    Z a = dot(x, y);
                    assert(a.norm() < norm(x) * norm(y));
                    if (ray(d)) {
                        assert(r != s && norm(x) == norm(y) && norm(d) == 8 * N);
                        pairs++;
                    }
                }
            }
        }
        assert(pairs == 360);
    }
    int factor = n == 4 ? 1 : 2;
    assert(large.size() == size_t(32 * factor) && small.size() == size_t(factor));
    for (auto &g : small) {
        assert(!large.count(g));
    }
}
using B = __uint128_t;
inline int count(B x) {
    return __builtin_popcountll(x) + __builtin_popcountll(x >> 64);
}
inline B bit(int x) {
    return B(1) << x;
}
struct Node {
    B have = 0, bad = ~B(0);
};
struct Search {
    vector<Node> nodes;
    vector<int> first, last;
    array<int, 6> chosen;
    long long total = 0;
    long long visits = 0;
    void dfs(int j, int start, int k, B used, B shared, B triple, B bad) {
        ++visits;
        if (j == 6) {
            for (int a = 0; a < 6; a++) {
                for (int b = 0; b < a; b++) {
                    for (int c = 0; c < b; c++) {
                        if (count(nodes[chosen[a]].have & nodes[chosen[b]].have &
                                  nodes[chosen[c]].have) >= 7) {
                            return;
                        }
                    }
                }
            }
            assert(count(shared) == 4 && shared == triple);
            set<B> pairs;
            for (int u : chosen) {
                B hits = nodes[u].have & shared;
                assert(count(hits) == 2 && pairs.insert(hits).second);
            }
            ++total;
            return;
        }
        auto &next = j < k ? first : last;
        for (int i = start; i < (int)next.size(); i++) {
            int u = next[i];
            B h = nodes[u].have;
            if (h & triple) {
                continue;
            }
            B invalid = bad | nodes[u].bad, s = shared | (used & h);
            if (invalid & s) {
                continue;
            }
            chosen[j] = u;
            dfs(j + 1, j + 1 == k ? 0 : i, k, used | h, s, triple | (h & shared), invalid);
        }
    }
    long long run(int t) {
        visits = 0;
        total = 0;
        first.clear();
        last.clear();
        for (int j = 0; j < (int)nodes.size(); j++) {
            auto &a = nodes[j];
            if (a.bad & bit(t)) {
                continue;
            }
            (a.have & bit(t) ? last : first).push_back(j);
        }
        for (int k : {3, 4}) {
            dfs(0, 0, k, 0, 0, 0, 0);
        }
        return total;
    }
};
void incidence() {
    ifstream in(".groups");
    int p, n, m, k, j, cases = 0;
    long long count = 0;
    while (in >> p >> n >> m >> k >> j) {
        assert(n == 3 && m == 126 && k == 2467 && j > 0 && j <= 4);
        Search S;
        S.nodes.resize(k);
        vector<int> targets(j);
        for (int &t : targets) {
            in >> t;
        }
        for (auto &g : S.nodes) {
            int a, t;
            in >> a;
            while (a--) {
                in >> t;
                assert(t >= 0 && t < 126);
                g.have |= bit(t);
            }
            in >> a;
            while (a--) {
                in >> t;
                assert(t >= 0 && t < 126);
                g.bad ^= bit(t);
            }
        }
        assert(in);
        for (int t : targets) {
            cases++;
            count += S.run(t);
        }
    }
    assert(in.eof() && cases == 14 && count == 109375);
    cout << "Local three-qubit groups: " << count << " assignments on " << cases << " outcomes."
         << endl;
}

// The only rank-three outcome after the first positive eight-site flip.
using Three = array<int, 3>;
struct Lift3 {
    Root R;
    Factor Q;
    V A, B;
    vector<V> terms;
    array<vector<V>, 3> side;
    using Table = array<array<int, 257>, 3>;
    struct Act {
        Table table;
        Three sigma;
        Three operator()(Three x) const {
            Three y;
            for (int i = 0; i < 3; i++) {
                y[sigma[i]] = table[i][x[i]];
            }
            return y;
        }
    };
    vector<Act> group;
    static V exchange(const V &z, int k) {
        V a(512);
        for (int j = 0; j < 512; j++) {
            a[j ^ (((j ^ (j >> 1)) >> k & 1) * (3 << k))] = z[j];
        }
        return a;
    }
    V transport(const V &v, int k, int a) const {
        V z(64);
        auto y = a ? Q.s.join(z, v) : Q.s.join(v, z);
        auto [c, d] = Q.s.halves(R.project(exchange(R.lift(y), k)));
        if (a) {
            swap(c, d);
        }
        assert(!norm(d));
        for (auto &w : c) {
            assert(w.r % 8 == 0 && w.i % 8 == 0);
            w.r /= 8;
            w.i /= 8;
        }
        return c;
    }
    Lift3() : R(255), Q(128, R.down(130560)) {
        auto [a, b] = Q.s.halves(R.f);
        A = a;
        B = b;
        Triples T(A);
        assert(T.answers.size() == 1);
        terms = *T.answers.begin();
        for (int i = 0; i < 3; i++) {
            side[i] = shifts(terms[i]);
        }
        for (int k = 0; k < 7; k++) {
            Act g;
            assert(transport(A, k, 0) == A && transport(B, k, 1) == B);
            for (int i = 0; i < 3; i++) {
                auto w = transport(terms[i], k, 0);
                int h = find(terms.begin(), terms.end(), w) - terms.begin();
                assert(h < 3);
                g.sigma[i] = h;
                for (int j = 0; j < 257; j++) {
                    auto y = transport(side[i][j], k, 1);
                    int m = find(side[h].begin(), side[h].end(), y) - side[h].begin();
                    assert(m < 257);
                    g.table[i][j] = m;
                }
            }
            group.push_back(g);
        }
    }
    static int idx(Three u) { return (u[0] * 257 + u[1]) * 257 + u[2]; }
    static Three from(int x) { return {x / 257 / 257, (x / 257) % 257, x % 257}; }
    V residual(Three a) {
        V y = scale(B, 4);
        for (int j = 0; j < 3; j++) {
            y = add(y, side[j][a[j]], -1);
        }
        simplify(y);
        return y;
    }
    void all() {
        constexpr int lim = 257 * 257 * 257;
        vector<bool> seen(lim);
        int count = 0, large = 0;
        static const Scorer<6> scorer;

        for (int i = 0; i < lim; i++) {
            if (!seen[i]) {
                auto a = from(i);
                seen[i] = true;
                vector<Three> orb = {a};
                for (int j = 0; j < (int)orb.size(); j++) {
                    for (auto &g : group) {
                        auto b = g(orb[j]);
                        int k = idx(b);
                        if (!seen[k]) {
                            seen[k] = true;
                            orb.push_back(b);
                        }
                    }
                }
                count++;
                auto w = residual(a);
                if (!norm(w)) {
                    continue;
                }
                auto ep = primitive(w);
                if (!checks(ep).empty()) {
                    continue;
                }

                if (ep[0] > 128) {
                    large++;
                }
                int hits = 0;
                for (int h = 1; h < 4096; h++) {
                    if (h >= 128 && (h & (h - 1)) == 0 && hits < 3 * (h / 64 - 1)) {
                        break;
                    }
                    for (int sign : {1, -1}) {
                        if (scorer.pass(ep.data(), h, sign)) {
                            hits++;
                        }
                    }
                    if (hits >= 189) {
                        break;
                    }
                }
                assert(hits < 189);
            }
        }
        assert(count == 6907 && !large);
        cout << "Exceptional triple: " << count << " shift orbits excluded." << endl;
    }
};
} // namespace local
