// Comparison of rank-three branches and the small incidence test.
#pragma once
#include "planes.hpp"

namespace local {
using namespace lifts;

V two_blocks() {
    V v(16);
    for (int j = 0; j < 16; j++) {
        v[j] = Z{1, 0}.rot(wt(j & (j >> 1) & 5));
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

void triple_facts() {
    map<Group, Group> partner;
    set<Group> small, large;
    {
        V target = two_blocks();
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
    int factor = 1;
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

            set<B> comb;
            for (int u : chosen) {
                B t = nodes[u].have & shared;
                assert(count(t) == 2);
                comb.insert(t);
            }
            assert(count(shared) == 4 && shared == triple && comb.size() == 6);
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
int tid(int x) {
    assert(x && abs(x) < 64);
    return 2 * (abs(x) - 1) + (x < 0);
}
B maskOf(const vector<int> &g) {
    B b = 0;
    for (int x : g) {
        if (x) {
            b |= bit(tid(x));
        }
    }
    return b;
}
void enumerate(vector<Node> &nodes, ListI g, int last) {
    nodes.push_back({maskOf(g), ~B(0)});
    if (g.size() == 8) {
        return;
    }
    for (int x = last + 1; x < 64; x++) {
        bool ok = true;
        for (int y : g) {
            if (!commute(y, x, 8) || (abs(y) ^ x) < x) {
                ok = false;
                break;
            }
        }
        if (!ok) {
            continue;
        }
        for (int a : {x, -x}) {
            vector<int> h = g;
            for (int y : g) {
                h.push_back(pmul(y, a, 8));
            }
            enumerate(nodes, h, x);
        }
    }
}
long long probe(int p) {
    Root R(p);
    V active(8);
    copy(R.f.begin(), R.f.begin() + 8, active.begin());
    V v = two_blocks();
    for (int i = 0; i < 128; i++) {
        assert(R.f[i] == active[i % 8] * v[i / 8]);
    }
    assert(checks(expectations(active)).empty());
    Search S;
    enumerate(S.nodes, {0}, 0);
    assert(S.nodes.size() == 2467);
    Library L;
    Context C(p, L);
    int n = 0;
    for (int j = 1; j < 64; j++) {
        for (int q : {j, -j}) {
            int f = (j % 8 + (j / 8) * 128) * (q > 0 ? 1 : -1);
            auto a = add(active, apply_p(q, active));
            assert(norm(a));
            auto it = C.permits.find(f);
            if (it == C.permits.end()) {
                assert(!ray(a));
                continue;
            }
            n++;
            assert(it->second == 1 && ray(a));
            auto M = maskOf(checks(expectations(a)));
            assert(count(M) == 7);
            int z = tid(-q);
            for (auto &u : S.nodes) {
                bool ok = (u.have & bit(z)) ||
                          ((u.have & bit(tid(q))) ? (M & ~u.have) == 0 : (count(M & u.have) >= 3));
                if (ok) {
                    u.bad ^= bit(z);
                }
            }
        }
    }
    assert(n == (p == 1280 ? 42 : p == 1025 ? 5 : p == 5 ? 2 : 14));
    long long out = 0;
    for (auto &[q, A] : C.act) {
        if (A.id == 1 && A.src == q) {
            assert((abs(q) & 0xf0f0) == 0);
            int f = R.down(q);
            int t = (abs(f) % 128 + (abs(f) / 128) * 8) * (1 - 2 * (f < 0));

            out += S.run(tid(-t));
        }
    }
    return out;
}
void incidence() {
    triple_facts();
    long long total = 0;
    for (int p : {1025, 5, -5, 1280}) {
        total += probe(p);
    }
    assert(total == 156250);
    cout << "Local incidence assignments checked: " << total << endl;
}
} // namespace local
