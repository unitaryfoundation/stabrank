// Reconstruct the other two sectors of one measurement.
#pragma once
#include "covers.hpp"
namespace trit {

using Slot = Row<2>;
using Fiber = Row<27>;
using Mtx = array<Fiber, 2>;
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
    map<Slot, Ids> groups;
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
            assert(y.canon() < 2);
            groups[y].push_back(i);
        }
    }
};
// Test the remaining two-column array against zero to three missing rays.
struct Check {
    const D3 &d;
    map<Fiber, int> ids;
    long long large_calls = 0;
    Check(const D3 &d) : d(d) {
        for (int i = 0; i < rays3; i++) {
            auto y = d.t[i];
            y.canon();
            assert(ids.emplace(y, i).second);
        }
    }
    // -2 invalid, -1 zero
    int state(Fiber y) const {
        int i = y.fst();
        if (i == 27) {
            return -1;
        }
        auto f = y[i], g = f * rho, h = g * rho;
        for (int j = i + 1; j < 27; j++) {
            if (y[j].a && y[j] != f && y[j] != g && y[j] != h) {
                return -2;
            }
        }
        y.times(f.inv());
        auto it = ids.find(y);
        return it == ids.end() ? -2 : it->second;
    }
    bool one(const Fiber &x, const Fiber &y) const {
        int i = x.fst();
        if (i == 27) {
            return state(y) != -2;
        }
        for (int j = 0; j < 27; j++) {
            if (x[i] * y[j] != y[i] * x[j]) {
                return false;
            }
        }
        return state(x) != -2;
    }
    bool two(const Fiber &x, const Fiber &y, int i, int j) const {
        assert(x[i] * y[j] != x[j] * y[i]);
        Fiber a = x, b = y;
        a.times(y[j]).minus(x[j], y);
        b.times(x[i]).minus(y[i], x);
        int h = (state(a) >= 0) + (state(b) >= 0);
        for (int u = 0; u < 3; u++) {
            auto t = a;
            t.saxpy(rt(u), b);
            h += state(t) >= 0;
        }
        return h >= 2;
    }
    bool check(const Fiber &x, const Fiber &y, int m) {
        if (m == 0) {
            return x.fst() == 27 && y.fst() == 27;
        }
        if (m == 1) {
            return one(x, y);
        }
        assert(m == 2 || m == 3);
        int i = x.fst();
        if (m == 2 && i != 27) {
            for (int j = 0; j < 27; j++) {
                if (x[i] * y[j] != x[j] * y[i]) {
                    return two(x, y, i, j);
                }
            }
        }
        large_calls++;
        System<27, 4> v, g;
        v.add(x);
        v.add(y);
        if (v.r + 1 < m) {
            return true;
        }
        assert(v.r + 1 == m);
        static vector<pair<u64, int>> hash;
        hash.clear();
        for (int i = 0; i < rays3; i++) {
            auto a = v.reduce(d.t[i]);
            if (a.canon() == 27) {
                g.add(d.t[i]);
                if (g.r == v.r) {
                    return true;
                }
            } else {
                hash.emplace_back(a.hash(), i);
            }
        }
        sort(hash.begin(), hash.end());
        for (int i = 0; i < ssize(hash);) {
            int j = i + 1;
            while (j < ssize(hash) && hash[j].first == hash[i].first) {
                j++;
            }
            if (j - i + g.r >= m) {
                auto u = g;
                for (int a = i; a < j; a++) {
                    u.add(d.t[hash[a].second]);
                    if (u.r >= m) {
                        return true;
                    }
                }
            }
            i = j;
        }
        return false;
    }
};

using Code = array<int, 5>;
// Only the quotient by the selected coefficient direction is stored.
// Keys contain every datum of that test.
struct Options {
    const D3 &d;
    const Check &c;
    map<vector<u32>, vector<Code>> memo;
    i64 calls = 0, total = 0;
    Options(const D3 &d, const Check &c) : d(d), c(c) {}
    const vector<Code> &pick(const Ids &js, const Weights &w, int i, int j, F l, const Mtx &y,
                             int m) {
        auto z = y[j];
        z.minus(l, y[i]);
        vector<u32> key;
        for (F f : z) {
            key.push_back(f.a);
        }
        key.push_back(m);
        for (int a : js) {
            key.push_back(w.rays[a] / 27);
            key.push_back((w.coef[a][j] - l * w.coef[a][i]).a);
        }
        auto [it, go] = memo.try_emplace(key);
        auto &ret = it->second;
        if (!go) {
            return ret;
        }
        calls++;
        Fiber list[4][81];
        int h = 0;
        for (int a : js) {
            F f = w.coef[a][j] - l * w.coef[a][i];
            assert(f.a);
            for (int t = 0; t < 81; t++) {
                list[h][t] = d.t[w.rays[a] / 27 * 27 + t / 3];
                list[h][t].times(f * rt(t));
            }
            h++;
        }
        Code fix{};
        auto dfs = [&](auto &self, int a, const Fiber &q) -> void {
            if (a + 1 == h) {
                total += 81;
                for (int t = 0; t < 81; t++) {
                    auto &x = list[a][t];
                    if (!m) {
                        if (q != x) {
                            continue;
                        }
                    } else {
                        int u = 0;
                        while (u < 27 && q[u] == x[u]) {
                            u++;
                        }
                        if (u < 27) {
                            F f = q[u] - x[u], g = f * rho, h = g * rho;
                            int b = u + 1;
                            for (; b < 27; b++) {
                                auto a = q[b] - x[b];
                                if (a.a && a != f && a != g && a != h) {
                                    break;
                                }
                            }
                            if (b != 27) {
                                continue;
                            }
                            auto e = q;
                            e.minus(1, x);
                            if (c.state(e) < 0) {
                                continue;
                            }
                        }
                    }
                    fix[a] = t;
                    ret.push_back(fix);
                }
                return;
            }
            for (int t = 0; t < 81; t++) {
                auto e = q;
                e.minus(1, list[a][t]);
                fix[a] = t;
                self(self, a + 1, e);
            }
        };
        assert(h >= 1 && h <= 4);
        dfs(dfs, 0, z);
        return ret;
    }
};
struct Hlift {
    const D3 &d;
    Check c;
    Options op;
    long long plans = 0, steps = 0, rep = 0, lev1 = 0, lev2 = 0, lev3 = 0;
    Hlift(const D3 &d) : d(d), c(d), op(d, c) {}
    int third(int src, int alt) const {
        int u = src / 27;
        assert(u == alt / 27);
        return u * 27 + neg(sum(src % 27, alt % 27));
    }
    // Test sector u after t is determined
    bool last(const Weights &w, const Ids &act, const Code &shifts, const Mtx &y, int m) {
        auto dfs = [&](auto &self, int h, const Fiber &a, const Fiber &b) -> bool {
            if (h == ssize(act)) {
                lev3++;
                return c.check(a, b, m);
            }
            int i = act[h];
            int id = third(w.rays[i], shifts[i]);
            for (int u = 0; u < 3; u++) {
                Fiber p = a, q = b;
                p.minus(w.coef[i][0] * rt(u), d.t[id]);
                q.minus(w.coef[i][1] * rt(u), d.t[id]);
                if (self(self, h + 1, p, q)) {
                    return true;
                }
            }
            return false;
        };
        return dfs(dfs, 0, y[0], y[1]);
    }
    bool plan(const Weights &w, int pure, const Mtx &y, int m, const Mtx &z, int q) {
        plans++;
        int n = ssize(w.rays);
        assert(m <= 1 && q <= 3);
        Ids act, js, ks;
        for (int a = 0; a < n; a++) {
            if (a != pure) {
                act.push_back(a);
            }
        }
        int best = -1;
        for (auto &[key, group] : w.groups) {
            int t = ssize(group) * 2 - (find(group.begin(), group.end(), pure) != group.end());
            if (t > best) {
                best = t;
                ks = group;
            }
        }
        erase(ks, pure);
        assert(!ks.empty() && ssize(ks) <= 2);
        for (int a : act) {
            if (find(ks.begin(), ks.end(), a) == ks.end()) {
                js.push_back(a);
            }
        }
        auto h = w.coef[ks[0]];
        int i = h.fst(), j = 1 - i;
        F l = h[j] * h[i].inv();
        auto &list = op.pick(js, w, i, j, l, y, m);
        lev1 += ssize(list);
        set<Code> seen;
        Code shift{};
        auto dfs = [&](auto &self, int u, const Fiber &a, const Fiber &b) -> bool {
            if (u == ssize(ks)) {
                steps++;
                if (!c.check(a, b, m)) {
                    return false;
                }
                lev2++;
                if (!seen.insert(shift).second) {
                    return false;
                }
                rep++;
                return last(w, act, shift, z, q);
            }
            int v = ks[u];
            for (int r = 0; r < 27; r++) {
                int id = shift[v] = w.rays[v] / 27 * 27 + r;
                for (int p = 0; p < 3; p++) {
                    auto f = a, g = b;
                    f.minus(w.coef[v][0] * rt(p), d.t[id]);
                    g.minus(w.coef[v][1] * rt(p), d.t[id]);
                    if (self(self, u + 1, f, g)) {
                        return true;
                    }
                }
            }
            return false;
        };
        for (auto code : list) {
            Fiber a = y[0], b = y[1];
            for (int u = 0; u < ssize(js); u++) {
                int v = js[u], t = code[u];
                int id = shift[v] = w.rays[v] / 27 * 27 + t / 3;
                a.minus(w.coef[v][0] * rt(t), d.t[id]);
                b.minus(w.coef[v][1] * rt(t), d.t[id]);
            }
            if (dfs(dfs, 0, a, b)) {
                cerr << " nonempty deleted " << pure << " m " << m << " q " << q << " x";
                for (int a : w.rays) {
                    cerr << " " << a;
                }
                cerr << " y";
                for (int a : act) {
                    cerr << " " << shift[a];
                }
                cerr << endl;
                return true;
            }
        }
        return false;
    }
};
void check_structure(const Family &lists, int four, int five) {
    int counts[2]{};
    for (auto &x : lists) {
        assert(ssize(x) == 4 || ssize(x) == 5);
        counts[ssize(x) - 4]++;
        if (ssize(x) != 4) {
            continue;
        }
        // A rank-four span cannot contain another dictionary ray.
        for (auto &y : lists) {
            if (&x != &y && ssize(y) == 4) {
                int common = 0;
                for (int i : x) {
                    common += find(y.begin(), y.end(), i) != y.end();
                }
                assert(common < 3);
            }
        }
    }
    cout << ", irredundant lists " << counts[0] << " and " << counts[1] << endl;
    assert(counts[0] == four && counts[1] == five);
}
void shared() {
    Census census;
    census.check_readouts();
    auto root = Target::orbit();
    auto orbits = reps();
    assert(ssize(orbits) == 16);
    array<Family, 16> all;
    const int four[16] = {4, 4, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    const int five[16] = {1872, 1872, 0, 52, 22, 0, 468, 0, 0, 0, 0, 0, 12, 0, 0, 0};
    for (int n = 0; n < 16; n++) {
        auto [name, q, s] = orbits[n];
        cout << "Measurement " << name << " at " << s << flush;
        all[n] = census.covers(root.project(q, s));
        check_structure(all[n], four[n], five[n]);
    }
    // The repeated-sign case for AAII is checked before any use of
    // the argument ruling out two identical projected columns.
    for (int n : {3, 4, 12, 6, 0, 1}) {
        auto [name, q, s] = orbits[n];
        auto w = root.project(q, s);
        Hlift p(census.d);
        for (int a = 1; a <= 2; a++) {
            int t = (s + a) % 3, u = (s + 3 - a) % 3;
            Mtx y = values(root.project(q, t)), z = values(root.project(q, u));
            for (auto &x : all[n]) {
                Weights weights(census.d, w, x);
                int h = ssize(x);
                if (n >= 2) {
                    if (h != 5) {
                        assert(n == 6);
                        continue;
                    }
                    if (n == 3 && u == 0) {
                        assert(!p.plan(weights, -1, y, 0, z, 2));
                    }
                    if (a == 1) {
                        assert(!p.plan(weights, -1, y, 1, z, 1));
                    }
                } else {
                    // The chosen sector has fewest pure terms. The two
                    // other counts satisfy i <= j and 2 <= i+j <= 7-h.
                    for (int i = 0; i <= 1; i++) {
                        for (int j = 1; j <= 3; j++) {
                            if (i + j >= 2 && i + j + h <= 7 && j >= i) {
                                if (a == 2 && (i == j || s == 0)) {
                                    continue;
                                }
                                // -1 indicates no pure term. Otherwise f marks that term.
                                for (int f = -1; f < (i ? h : 0); f++) {
                                    assert(!p.plan(weights, f, y, i, z, j));
                                }
                            }
                        }
                    }
                }
            }
        }
        cout << "Lifts " << name << " at " << s << ", assignments " << p.plans << ", first tests "
             << p.op.total << ", last tests " << p.lev3 << endl;
    }
}
} // namespace trit
