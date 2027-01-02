// Require identical basis labels and coefficient rows across two outcomes.
#pragma once
#include "covers.hpp"
namespace trit {

using Slot = Row<3>;
using Fiber = Row<27>;
using Mtx = array<Fiber, 3>;
Mtx values(const Target &v) {
    Mtx m{};
    for (int i = 0; i < v.r; i++) {
        m[i] = modv<27>(v.y[i]);
    }
    return m;
}
struct Weights {
    int r;
    Ids rays;
    vector<Slot> coef;

    Weights(const D3 &d, const Target &w, const Ids &x) : r(w.r), rays(x), coef(ssize(x)) {
        assert(w.d == 27 && ssize(x) <= 6);
        System<27, 6> b;
        Row<6> mix[6]{};
        for (int a : x) {
            auto v = d.t[a];
            int i = b.r;
            mix[i][i] = 1;
            for (int j = 0; j < i; j++) {
                F f = v[b.lead[j]];
                v.minus(f, b.b[j]);
                mix[i].minus(f, mix[j]);
            }
            int z = v.fst();
            assert(z < 27);
            mix[i].times(v[z].inv());
            v.canon();
            b.b[i] = v;
            b.lead[i] = z;
            b.r++;
        }
        for (int j = 0; j < r; j++) {
            auto v = modv<27>(w.y[j]);
            Row<6> cs{};
            for (int i = 0; i < b.r; i++) {
                F f = v[b.lead[i]];
                cs.saxpy(f, mix[i]);
                v.minus(f, b.b[i]);
            }
            assert(v.fst() == 27);
            for (int i = 0; i < b.r; i++) {
                coef[i][j] = cs[i];
                v.saxpy(cs[i], d.t[x[i]]);
            }
            assert(v == modv<27>(w.y[j]));
        }
        for (int i = 0; i < b.r; i++) {
            auto y = coef[i];
            assert(y.canon() < 3);
        }
    }
};
using Tag = pair<int, Slot>;
using Tags = array<Tag, 6>;
struct Solve {
    const D3 &d;
    int comparisons = 0, lifts = 0, steps = 0;

    Solve(const D3 &d) : d(d) {}
    // The basis and the orbit of the coefficient row under cube roots.
    Tags mark(const Weights &w) {
        Tags t;
        for (int i = 0; i < 6; i++) {
            Slot a = w.coef[i], b = a, c = a;
            b.times(rho);
            c.times(rho * rho);
            t[i] = {w.rays[i] / 27, min({a, b, c})};
        }
        return t;
    }
    // Try all phases at the one outcome still allowing two further terms.
    void test(const Weights &w, const Ids &dest, const Mtx &y) {
        auto dfs = [&](auto &self, int i, const Mtx &y) -> void {
            if (i == 6) {
                steps++;
                System<27, 3> g;
                for (auto &r : y) {
                    g.add(r);
                }
                assert(g.r == 3);
                return;
            }
            int p = w.rays[i], q = dest[i];
            assert(p / 27 == q / 27);
            int a = p / 27 * 27 + neg(sum(p % 27, q % 27));
            for (int t = 0; t < 3; t++) {
                Mtx v = y;
                for (int j = 0; j < 3; j++) {
                    v[j].minus(w.coef[i][j] * rt(t), d.t[a]);
                }
                self(self, i + 1, v);
            }
        };
        dfs(dfs, 0, y);
    }
    void run(const Target &v, const Target &u, const Target &last, const Family &A,
             const Family &B) {
        const Mtx y = values(last);
        map<Tags, Family> dict;
        for (auto &x : B) {
            assert(ssize(x) == 6);
            Weights w(d, u, x);
            auto t = mark(w);
            sort(t.begin(), t.end());
            dict[t].push_back(x);
        }
        for (auto &x : A) {
            assert(ssize(x) == 6);
            Weights w(d, v, x);
            auto a = mark(w), key = a;
            sort(key.begin(), key.end());
            auto it = dict.find(key);
            if (it == dict.end()) {
                continue;
            }
            for (auto &y2 : it->second) {
                comparisons++;
                Weights v(d, u, y2);
                auto b = mark(v);
                Ids dest(6);
                auto dfs = [&](auto &self, int i, unsigned used) -> void {
                    if (i == 6) {
                        lifts++;
                        test(w, dest, y);
                        return;
                    }
                    for (int j = 0; j < 6; j++) {
                        if (!(used >> j & 1) && a[i] == b[j]) {
                            dest[i] = v.rays[j];
                            self(self, i + 1, used | (1u << j));
                        }
                    }
                };
                dfs(dfs, 0, 0);
            }
        }
    }
};
void ordinary(Census &b) {
    Target root = Target::orbit();
    Solve p(b.d);
    map<pair<int, int>, Family> cache;
    for (auto [name, q, s] : reps()) {
        if (q == 3240 || q == 324 || q == 52 * 81) {
            continue;
        }
        int t = (s + 1) % 3, u = (s + 2) % 3;
        auto get = [&](int h) -> const Family & {
            auto [it, ok] = cache.try_emplace({q, h});
            if (ok) {
                cout << "Measurement " << name << " at " << h << flush;
                it->second = b.covers(root.project(q, h));
                for (auto &x : it->second) {
                    assert(ssize(x) == 6);
                }
                cout << ", covers " << ssize(it->second) << endl;
            }
            return it->second;
        };
        if (cache.contains({q, u}) && cache[{q, u}].empty()) {
            continue;
        }
        const auto &A = get(t);
        if (A.empty()) {
            continue;
        }
        const auto &B = get(u);
        if (B.empty()) {
            continue;
        }
        cout << "Comparing " << name << " at " << t << " and " << u << endl;
        p.run(root.project(q, t), root.project(q, u), root.project(q, s), A, B);
    }
    assert(p.comparisons == 1 && p.lifts == 1 && p.steps == 729);
    cout << "Matching lists " << p.comparisons << ", assignments " << p.lifts
         << ", full rank tests " << p.steps << endl;
}
// One stabilizer alone gives a zero image, a pair gives equal projective images.
void lower(const D3 &d) {
    auto v = Target::orbit();
    for (int i = 0; i < 3; i++) {
        auto w = v.project(3240, i);
        System<27, 1> g(w);
        assert(g.r == 1);
        set<Row<27>> z;
        for (auto &y : d.t) {
            auto x = g.reduce(y);
            assert(x.canon() < 27 && z.insert(x).second);
        }
        assert(ssize(z) == 30240);
        cout << "Grade " << i << ": " << ssize(z) << " distinct images." << endl;
    }
    // The trace inequality l*h/(h-l) per grade is decreasing in h.
    // Use the largest possible h for the upper estimate as well.
    static_assert(3 * 16 * 27 > 3 * 8 * 7 * 6);
    static_assert((16 * 4 + 5 * 2 * 6) * 27 > (8 * 7 + 2 * 5 * 4) * 6 * 4);
}
} // namespace trit
