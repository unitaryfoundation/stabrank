// Small stabilizer sums. Reuse the in-tree exact Pauli and pair routines.
#pragma once
#include "../cat_m10_rank9/four.hpp"

#include <iostream>
using namespace amp;
// The two measured labels commute with physical parity.
V target9(int a, int b) {
    V v = catket(9);
    Split D(512, 511 * 512);
    v = D.halves(v).first;
    int p = D.restrict_p(a);
    Split A(256, p);
    v = A.halves(v).first;
    int q = A.restrict_p(D.restrict_p(b));
    assert(q);
    v = Split(128, q).halves(v).first;
    simplify(v);
    return v;
}

using namespace lift4;
// Exact pair branches and their commuting partners.
struct Study {
    V v;
    map<int, Entry> row;
    int tests = 0, yes = 0, rays = 0, triple = 0;
    Study(V target) : v(target) {
        int d = v.size();
        auto w = d == 64 ? accepts<6>(v) : accepts<5>(v);
        tests = w.size();
        for (int p : w) {
            Split S(d, p);
            auto [a, b] = S.halves(v);
            if (ray(a)) {
                ++rays;
                continue;
            }
            auto L = pairs(a);
            if (L.empty()) {
                continue;
            }
            yes++;
            int e = lg(1 + checks(expectations(a)).size());
            row[p] = {p, a, b, L, e, {}};
        }
        if (rays) {
            return;
        }
        for (;;) {
            bool done = true;
            for (auto it = row.begin(); it != row.end();) {
                auto &[p, E] = *it;
                E.good.clear();
                if (E.e) {
                    Split S(d, p);
                    auto ea = expectations(E.a);
                    for (const auto &[q, T] : row) {
                        if (abs(q) != abs(p) && commute(p, q, d)) {
                            int z = S.restrict_p(q);
                            if (ea[abs(z)] == (z < 0 ? ea[0] : -ea[0])) {
                                E.good.push_back(q);
                            }
                        }
                    }
                }
                if (E.e > 1 && E.good.size() + 1 < (1u << (E.e - 1))) {
                    it = row.erase(it);
                    done = false;
                } else {
                    ++it;
                }
            }
            if (done) {
                break;
            }
        }
    }
    Rec solve(bool stop) {
        Rec r;
        r.first = stop;
        for (const auto &[p, E] : row) {
            if (E.e <= 1) {
                single(r, v, E);
                if (r.done() || (stop && r.triple)) {
                    return r;
                }
            }
            for (int q : E.good) {
                if (q > p) {
                    cross(r, v, E, row.at(q));
                    if (r.done()) {
                        return r;
                    }
                }
            }
        }
        return r;
    }
};

using namespace amp;
// The two measured labels commute with physical parity.
using namespace lift4;
// Complete weighted triples for a target without fixed Pauli labels.
struct Triples {
    Decomp answers;
    int may = 0, raycount = 0, noj = 0;
    vector<int> esp;
    Triples(const V &v) {
        int d = v.size();
        assert(!ray(v) && norm(v));
        auto e = expectations(v);
        assert(checks(e).empty());
        V zero(d / 2);
        for (int j = 1; j < d * d; j++) {
            for (int p : {j, -j}) {
                Split S(d, p);
                auto [a, b] = S.halves(v);
                if (ray(a)) {
                    ++raycount;
                    continue;
                }
                auto pr = pairs(a, j >= 2 * d);
                if (pr.empty()) {
                    continue;
                }
                ++may;
                esp.push_back(p);
                if (j >= 2 * d) {
                    continue;
                }
                for (auto &[x, y] : pr) {
                    auto X = shifts(x);
                    auto Y = shifts(y);
                    auto h = scale(b, 2);
                    for (auto &t : X) {
                        for (auto &u : Y) {
                            auto rem = add(add(h, t, -1), u, -1);
                            ++noj;
                            if (!ray(rem)) {
                                continue;
                            }
                            vector<V> ans = {S.join(x, t), S.join(y, u), S.join(zero, rem)};
                            assert(add(add(ans[0], ans[1]), ans[2]) == scale(v, 4));
                            for (auto &w : ans) {
                                assert(ray(w));
                            }
                            sort(ans.begin(), ans.end());
                            answers.insert(ans);
                        }
                    }
                }
            }
        }
    }
};

// Rank-two necessary tests on signed slices, with early exits.
template <int n> struct Scorer {
    static constexpr int d = 1 << n, N = d * d;
    Probe<n> qs[N];
    int sample[N][32], mu[N][32];
    Scorer() {
        for (int p = 1; p < N; p++) {
            qs[p].init(p);
            unsigned seed = p + 7345731;
            for (int j = 0; j < 32;) {
                seed = 1664525u * seed + 1013904223u;
                int b = seed >> (32 - 2 * n);
                if (sym<n>(p, b)) {
                    continue;
                }
                sample[p][j] = b;
                mu[p][j++] = mul<n>(p, b);
            }
        }
    }
    bool pass(int *e, int p, int s) const {
        int norm = e[0] + s * e[p];
        if (!norm) {
            return true;
        }
        assert(norm > 0);
        if (norm > 256) {
            return true;
        }
        auto &h = spectra[norm];
        if (!h.done.load(memory_order_relaxed)) {
            h.init(norm);
        }
        unsigned long long m = ~0ULL;
        for (int j = 0; j < 32; j++) {
            int u = sample[p][j];
            m &= h.accept[abs(e[u] + s * mu[p][j] * e[u ^ p])];
            if (!m) {
                return false;
            }
        }
        return two(qs[p], e, s);
    }
    bool possible(int *e) const {
        if (!e[0]) {
            return true;
        }
        int ok = 0;
        for (int p = 1; p < N; p++) {
            if (p >= d * 4 && (p & (p - 1)) == 0 && ok < 3 * (p / d - 2)) {
                return false;
            }
            for (int s : {1, -1}) {
                if (pass(e, p, s) && ++ok >= 3 * (d - 2)) {
                    return true;
                }
            }
        }
        return false;
    }
};
template <int n> bool good(const int *e, int p, int s) {
    static const Scorer<n - 1> sc;
    int a[1 << (2 * n - 2)];
    Probe<n> b;
    b.init(p);
    b.apply(e, a, s);
    int ph[1 << (2 * n - 2)] = {};
    for (int j = 0; j < 2 * n - 2; ++j) {
        int u = b.labels[1 << j];
        for (int i = 0; i < 1 << j; ++i) {
            ph[i + (1 << j)] = ph[i] + h<n>(u) + 2 * parity((b.labels[i] >> n) & u);
        }
    }
    for (int i = 0; i < 1 << (2 * n - 2); i++) {
        int z = ph[i] + h<n - 1>(i) - h<n>(b.labels[i]);
        assert(!(z & 1));
        if (z & 2) {
            a[i] = -a[i];
        }
    }
    long long sum = 0;
    for (int u : a) {
        sum += 1LL * u * u;
    }
    assert(sum == (1LL << (n - 1)) * a[0] * a[0]);
    return sc.possible(a);
}
template <int n> pair<int, int> attempt(const int *e) {
    const int d = 1 << n, N = d * d;
    // any subspace with n+j dimensions must contain 4(2^j - 1) signed checks
    unsigned seed = 3617;
    vector<int> span = {0};
    bool used[N] = {};
    used[0] = true;
    while (span.size() < N) {
        seed = seed * 1664525u + 1013904223u;
        int p = seed >> (32 - 2 * n);
        if (used[p]) {
            continue;
        }
        for (int j = span.size() - 1; j >= 0; --j) {
            int k = p ^ span[j];
            span.push_back(k);
            used[k] = true;
        }
    }
    int ok = 0;
    for (int k = 1; k < N; k++) {
        if (k >= 2 * d && (k & (k - 1)) == 0 && ok < 4 * (k / d - 1)) {
            return {k, ok};
        }
        for (int s : {1, -1}) {
            if (good<n>(e, span[k], s) && ++ok >= 4 * (d - 1)) {
                return {N, ok};
            }
        }
    }
    return {N, ok};
}
