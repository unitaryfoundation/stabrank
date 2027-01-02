// Independent covers of the measured three-site targets.
#pragma once
#include "lines.hpp"
namespace trit {
using Graph = vector<Rset>;
using Ids = vector<int>;
using Sys = System<27, 10>;
struct Search {
    const D3 &d;
    const Graph &a;
    const Target &w;
    int k;
    vector<Ids> hits;

    Search(const D3 &d, const Graph &a, const Target &w, int k) : d(d), a(a), w(w), k(k) {}
    bool supports(const Sys &g) const {
        for (auto &v : w.y) {
            if (g.reduce(modv<27>(v)).fst() != 27) {
                return false;
            }
        }
        return true;
    }
    bool minimal(const Ids &x) const {
        for (int z : x) {
            Sys g;
            for (int i : x) {
                if (i != z) {
                    g.add(d.t[i]);
                }
            }
            if (supports(g)) {
                return false;
            }
        }
        return true;
    }
    void dfs(Ids &sel, Ids &left, const Sys &basis, const Sys &all) {

        if (all.r == basis.r) {
            if (minimal(sel)) {
                auto z = sel;
                sort(z.begin(), z.end());
                hits.push_back(std::move(z));
            }
            return;
        }
        if (ssize(sel) == k || all.r > k || all.r > basis.r + ssize(left)) {
            return;
        }
        Ids next;
        for (int h = 0; h < ssize(left); h++) {
            int i = left[h];
            Sys projected = all;
            if (all.r == k && all.reduce(d.t[i]).fst() != 27) {
                continue;
            }
            if (all.r != k) {
                projected.add(d.t[i]);
            }
            Sys b = basis;
            if (!b.add(d.t[i])) {
                continue;
            }
            if (projected.r > b.r) {
                next.clear();
                for (int j = h + 1; j < ssize(left); j++) {
                    if (a[i][left[j]]) {
                        next.push_back(left[j]);
                    }
                }
                if (ssize(next) + b.r < projected.r) {
                    continue;
                }
            } else {
                next.clear();
            }
            sel.push_back(i);
            dfs(sel, next, b, projected);
            sel.pop_back();
        }
    }
};
using Point = Row<3>;
// Map the quotient by the target into an affine three-space.
// Every solution has coincident, collinear or coplanar images.
struct Groups {
    const Graph &graph;
    const Target &w;
    const D3 &d;
    Search st;
    Sys v;
    vector<Point> p;
    vector<pair<int, int>> mins;
    int order[rays3]{};
    Groups(const Graph &graph, const Target &w, const D3 &d)
        : graph(graph), w(w), d(d), st(d, graph, w, 6), v(w), p(rays3) {
        assert(v.r == 3);
    }
    void project(const Rset &alive) {
        for (int a = alive.next(-1); a < rays3; a = alive.next(a)) {
            mins.emplace_back(graph[a].count(), a);
        }
        sort(mins.begin(), mins.end());
        for (int h = 0; h < ssize(mins); h++) {
            order[mins[h].second] = h;
        }
        for (int seed = 1;; seed++) {
            assert(seed < 200);
            u32 z = seed;
            auto val = [&]() {
                z ^= z << 13;
                z ^= z >> 17;
                z ^= z << 5;
                return F::red(z & F::p);
            };
            Row<4> c[27];
            for (auto &u : c) {
                for (auto &f : u) {
                    f = val();
                }
            }
            bool ok = true;
            for (auto [q, i] : mins) {
                auto x = v.reduce(d.t[i]);
                assert(x.fst() < 27);
                Row<4> a;
                for (int j = 0; j < 27; j++) {
                    a.saxpy(x[j], c[j]);
                }
                if (a.canon() != 0) {
                    ok = false;
                    break;
                }
                for (int j = 0; j < 3; j++) {
                    p[i][j] = a[j + 1];
                }
            }
            if (ok) {
                break;
            }
        }
    }
    void solve(int first, int second, Ids &pool, int k) {
        if (ssize(pool) + 1 + (second >= 0) < k) {
            return;
        }

        Ids start{first};
        if (second >= 0) {
            start.push_back(second);
        }
        Sys b, g = v;
        for (int i : start) {
            b.add(d.t[i]);
            g.add(d.t[i]);
        }
        if (g.r > k) {
            return;
        }
        Sys all = b;
        for (int j : pool) {
            all.add(d.t[j]);
            if (all.r == k) {
                break;
            }
        }
        if (all.r < k) {
            return;
        }
        if (ssize(pool) + ssize(start) == k && !st.supports(all)) {
            return;
        }
        st.k = k;
        auto n = ssize(st.hits);
        st.dfs(start, pool, b, g);
        // Filter smaller covers returned again after rank collapse.
        auto it = remove_if(st.hits.begin() + n, st.hits.end(),
                            [&](const Ids &x) { return ssize(x) < k; });
        st.hits.erase(it, st.hits.end());
    }
    void pivot(int i) {
        Ids left, zeros, pool;
        auto &row = graph[i];
        for (int j = row.next(-1); j < rays3; j = row.next(j)) {
            if (order[j] <= order[i]) {
                continue;
            }
            if (p[j] == p[i]) {
                zeros.push_back(j);
            } else {
                left.push_back(j);
            }
        }
        int n = ssize(left);
        // Include collapses of higher-dimensional configurations in this map.
        for (int k = 4; k <= 6; k++) {
            if (ssize(zeros) + 1 >= k) {
                solve(i, -1, zeros, k);
            }
        }
        if (n + ssize(zeros) < 4) {
            return;
        }
        sort(left.begin(), left.end(), [&](int a, int b) { return order[a] < order[b]; });
        // The slope of a point about the line through i and j identifies a plane.
        struct D {
            F x, y, pre;
            int idx, next;
        };
        vector<D> raw(n);
        vector<Point> f(n);
        for (int a = 0; a < n; a++) {
            auto v = p[left[a]];
            v.minus(1, p[i]);
            v.canon();
            f[a] = v;
        }
        u32 cap = bit_ceil(unsigned(n * 2 + 1));
        struct Hash {
            u32 slope;
            int head = -1, cnt = 0;
        };
        vector<Hash> hs(cap);
        vector<int> used;
        for (int a = 0; a < n; a++) {
            if (n - a - 1 + ssize(zeros) < 3) {
                break;
            }

            int j = left[a], l = f[a].fst(), r = (l + 1) % 3, t = (l + 2) % 3;
            auto &adj = graph[j];
            pool.clear();
            for (int z : zeros) {
                if (adj[z]) {
                    pool.push_back(z);
                }
            }
            int h = 0;
            F prod = 1;

            for (int b = a + 1; b < n; b++) {
                if (!adj[left[b]]) {
                    continue;
                }
                auto &g = f[b];
                F x = g[r] - g[l] * f[a][r], y = g[t] - g[l] * f[a][t];
                if (!x.a && !y.a) {
                    pool.push_back(left[b]);
                    continue;
                }
                raw[h] = {x, y, prod, left[b], -1};
                h++;
                if (x.a) {
                    prod = prod * x;
                }
            }

            if (ssize(pool) >= 3) {
                solve(i, j, pool, 5);
            }
            if (ssize(pool) >= 4) {
                solve(i, j, pool, 6);
            }
            if (h == 0 || h + ssize(pool) < 4) {
                continue;
            }
            prod = prod.inv();
            for (int b = h - 1; b >= 0; b--) {
                auto &v = raw[b];
                u32 z = F::p;
                if (v.x.a) {
                    z = (v.pre * v.y * prod).a;
                    prod = prod * v.x;
                }
                u32 q = (u32(z * 2654435761u) >> (32 - countr_zero(cap)));
                while (hs[q].cnt && hs[q].slope != z) {
                    q = (q + 1) & (cap - 1);
                }
                auto &s = hs[q];
                if (!s.cnt) {
                    used.push_back(q);
                    s.slope = z;
                }
                v.next = s.head;
                s.head = b;
                s.cnt++;
            }
            for (int q : used) {
                auto &g = hs[q];
                if (ssize(pool) + g.cnt >= 4) {
                    int n = ssize(pool);
                    for (int z = g.head; z >= 0; z = raw[z].next) {
                        pool.push_back(raw[z].idx);
                    }
                    solve(i, j, pool, 6);
                    pool.resize(n);
                }
                g.head = -1;
                g.cnt = 0;
            }
            used.clear();
        }
    }
    void run(const Rset &alive) {
        project(alive);
        for (auto [deg, i] : mins) {
            pivot(i);
        }
        sort(st.hits.begin(), st.hits.end());
        auto e = unique(st.hits.begin(), st.hits.end());
        st.hits.erase(e, st.hits.end());
    }
};
using Family = vector<Ids>;
struct Census {
    Two b;
    D3 d;
    Maps maps;
    Graph edges;
    Census() : maps(d, b), edges(rays3) {}
    Family covers(const Target &v) {
        const int k = 6;
        assert(Sys(v).r == 3);
        vector<Rset> partners(1092);
        int blocked = 0, tight = 0;
        for (int a = 0; a < 1092; a++) {
            auto w = v.project(maps.axes[a / 3], a % 3);
            Secants sec(b, w, k - 1);
            auto &match = partners[a];
            if (sec.cap < k - 1) {
                match.set();
                continue;
            }
            if (sec.cap > k - 1) {
                blocked++;
                continue;
            }
            tight++;
            for (int z = 0; z < rays3; z++) {
                int id = maps.out[a][z];
                if (id >= 0 && sec.allowed[id]) {
                    match.set(z);
                }
            }
        }
        // A surviving list can be padded to size six. Intersect the restrictions
        // from every outcome killing a possible member, in both directions.
        Rset current;
        for (int i = 0; i < rays3; i++) {
            auto &row = edges[i];
            row.set();
            row.reset(i);
            for (int a : maps.dark[i]) {
                row &= partners[a];
                if (row.none()) {
                    break;
                }
            }
            if (row.count() + 1 >= k) {
                current.set(i);
            }
        }
        bool changed = true;
        while (changed) {
            changed = false;
            for (int i = current.next(-1); i < rays3; i = current.next(i)) {
                auto &row = edges[i];
                row &= current;
                for (int z = row.next(-1); z < rays3; z = row.next(z)) {
                    if (!edges[z][i]) {
                        row.reset(z);
                    }
                }
                if (row.count() + 1 < k) {
                    current.reset(i);
                    changed = true;
                }
            }
        }
        Groups st(edges, v, d);
        st.run(current);
        cout << " blocked " << blocked << ", tight " << tight << ", vertices " << current.count();
        return std::move(st.st.hits);
    }
    void check_readouts() const;
};
// A second check acts directly on all amplitudes, including their relative phases.
void Census::check_readouts() const {
    long long tested = 0, pure = 0;
    for (int p : maps.axes) {
        for (int s = 0; s < 3; s++) {
            int j = 0, a = p % 27, h = p / 27;
            while (!dig(a ? a : h, j)) {
                j++;
            }
            int g = pw(j);
            int idx[9][3], phase[9][3];
            for (int i = 0; i < 9; i++) {
                int x = i % g + i / g * (3 * g);
                if (a) {
                    for (int t = 0; t < 3; t++) {
                        idx[i][t] = sum(x, a, t);
                        phase[i][t] = (t * (dot(h, sum(x, a, 2 * t)) + 3 - s)) % 3;
                    }
                } else {
                    idx[i][0] = x + ((s + 3 - dot(x, h)) * dig(h, j) % 3) * g;
                    phase[i][0] = 0;
                }
            }
            for (int id = 0; id < rays3; id++) {
                auto &v = d.vec[id];
                int m = maps.out[3 * maps.id[p] + s][id];
                E y[9]{}, first{};
                for (int i = 0; i < 9; i++) {
                    for (int t = 0; t < (a ? 3 : 1); t++) {
                        int z = v[idx[i][t]];
                        if (z >= 0) {
                            y[i] = y[i] + one.rot(3 + z - phase[i][t]);
                        }
                    }
                    if (!first.norm()) {
                        first = y[i];
                    }
                }
                if (m < 0) {
                    assert(!first.norm());
                    pure++;
                    continue;
                }
                assert(first.norm());
                auto &w = b.vec[m];
                int fp = 0;
                while (fp < 9 && w[fp] < 0) {
                    fp++;
                }
                assert(fp < 9);
                first = first.rot(3 - w[fp]);
                for (int i = 0; i < 9; i++) {
                    assert(y[i] == (w[i] < 0 ? E{} : first.rot(w[i])));
                }
                tested++;
            }
        }
    }
    cout << "readout " << tested << " zero " << pure << " total " << tested + pure << endl;
    assert(tested == 32235840 && pure == 786240);
}
} // namespace trit
