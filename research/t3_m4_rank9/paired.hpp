// Four sparse cells and their two remaining cells.
#pragma once
#include "twins.hpp"
namespace trit {
struct Edge {
    int id[2];
    int cell[2];
};
// The surviving atoms are supported in at most one cell per side.
struct Grid {
    int j, r;
    Slice a;
    const D3 &dict;
    int which[2][27];
    int support[2][3][9];
    int target[6], pivot[6];
    F lead[6];
    vector<Edge> edges;
    Row<9> atom[6];
    Grid(int j, const D3 &dict) : j(j), r(j == 4 ? 12 : 4), a(j), dict(dict) {
        for (int t = 0; t < 2; t++) {
            int cnt[3] = {};
            for (int x = 0; x < 27; x++) {
                int g = which[t][x] = dot(x, r);
                assert(cnt[g] < 9);
                support[t][g][cnt[g]++] = x;
            }
            for (int h = 0; h < 3; h++) {
                int l = h + 3 * t;
                assert(cnt[h] == 9);
                int n = 0;
                auto &y = t ? a.u.y : a.v.y;
                for (int u = 0; u < 3; u++) {
                    Row9 z{};
                    for (int i = 0; i < 9; i++) {
                        z[i] = mod(y[u][support[t][h][i]]);
                    }
                    if (int pivotIndex = z.fst(); pivotIndex < 9) {
                        target[l] = u;
                        pivot[l] = support[t][h][pivotIndex];
                        lead[l] = z[pivotIndex];
                        z.canon();
                        atom[l] = z;
                        n++;
                    }
                }
                assert(n == 1);
            }
        }
    }
    void filter(const int bad[][3]) {
        for (auto &x : dict.labels) {
            bool ok = true;
            for (int p : x.proj) {
                if (popcount(unsigned(bad[p][0])) >= 2 && popcount(unsigned(bad[p][1])) >= 2 &&
                    popcount(unsigned(bad[p][2])) >= 2) {
                    ok = false;
                    break;
                }
            }
            if (!ok) {
                continue;
            }
            for (int u = -1; u < 27; u++) {
                for (int w = -1; w < 27; w++) {
                    if (u == -1 && w == -1) {
                        continue;
                    }
                    bool allowed = true;
                    for (int p : x.proj) {
                        int s = u < 0 ? -1 : x.eigen(u, p), t = w < 0 ? -1 : x.eigen(w, p);
                        for (int g = 0; g < 3; g++) {
                            for (int h = 0; h < 3; h++) {
                                if ((bad[p][g] >> h) & 1) {
                                    if ((h + 3 - g) % 3 != s && (h + g) % 3 != t) {
                                        allowed = false;
                                    }
                                }
                            }
                        }
                        if (!allowed) {
                            break;
                        }
                    }
                    if (!allowed) {
                        continue;
                    }
                    Edge e{};
                    for (int t = 0; t < 2; t++) {
                        int v = t ? w : u;
                        if (v < 0) {
                            e.id[t] = e.cell[t] = -1;
                            continue;
                        }
                        int d = e.id[t] = x.id * 27 + v;
                        auto &x1 = dict.t[d];
                        assert(x1.fst() < 27);
                        int c = which[t][x1.fst()];
                        for (int i = 0; i < 27; i++) {
                            if (x1[i].a) {
                                assert(which[t][i] == c);
                            }
                        }
                        e.cell[t] = 3 * t + c;
                    }
                    edges.push_back(e);
                }
            }
        }
        for (int l = 0; l < 6; l++) {
            int x = 0, y = 0, z = 0;
            for (auto &e : edges) {
                if (e.cell[l / 3] == l && matches(e, l / 3)) {
                    if (e.cell[1 - l / 3] < 0) {
                        x++;
                    } else if (matches(e, 1 - l / 3)) {
                        z++;
                    } else {
                        y++;
                    }
                }
            }
            assert(x == 1 && y == 27);
            assert(!z);
        }
    }
    bool matches(const Edge &e, int t) const {
        int l = e.cell[t];
        if (l < 0) {
            return false;
        }
        Row9 z{};
        for (int i = 0; i < 9; i++) {
            z[i] = dict.t[e.id[t]][support[t][l % 3][i]];
        }
        z.canon();
        return z == atom[l];
    }
};
// Exclude a cell with two incident terms using signed intersections.
// An endpoint of -1 denotes a term absent from the opposite side.
struct Sparse {
    const Grid &g;
    const D3 &d;
    int exact[6];
    map<int, vector<int>> mates[6];
    int sign(int i, int p) const {
        auto &b = d.labels[i / 27];
        if (find(b.proj.begin(), b.proj.end(), p) == b.proj.end()) {
            return -1;
        }
        return b.eigen(i % 27, p);
    }
    bool common(int i, int j, int u, int v) const {
        for (int p : d.labels[i / 27].proj) {
            if (p % 27 == 0 || sign(i, p) != sign(j, p)) {
                continue;
            }
            if (u < 0 || v < 0) {
                return true;
            }
            int a = sign(u, p), b = sign(v, p);
            assert(a >= 0 && b >= 0);
            if (a == b) {
                return true;
            }
        }
        return false;
    }
    Sparse(const Grid &g) : g(g), d(g.dict) {
        fill(exact, exact + 6, -1);
        for (auto &e : g.edges) {
            for (int t = 0; t < 2; t++) {
                if (e.id[t] >= 0) {
                    int l = e.cell[t], i = e.id[t], j = e.id[1 - t];
                    if (g.matches(e, t)) {
                        assert(exact[l] < 0 || exact[l] == i);
                        exact[l] = i;
                    }
                    mates[l][i].push_back(j);
                }
            }
        }
        int distinct = 0, checked = 0;
        for (int l = 0; l < 6; l++) {
            int i = exact[l];
            assert(i >= 0);
            for (auto &[u, ys] : mates[l]) {
                for (auto &[v, zs] : mates[l]) {
                    if (u > v) {
                        continue;
                    }
                    // Two exact copies, or a genuine two-ray expression.
                    if (u != i || v != i) {
                        if (u == v || u == i || v == i) {
                            continue;
                        }
                        System<27, 3> s;
                        s.add(d.t[u]);
                        s.add(d.t[v]);
                        assert(s.r == 2);
                        if (s.reduce(d.t[i]).fst() < 27) {
                            continue;
                        }
                        distinct++;
                    }
                    for (int y : ys) {
                        for (int z : zs) {
                            assert(common(u, v, y, z));
                            checked++;
                        }
                    }
                }
            }
        }
        cout << "Genuine two-ray pairs " << distinct << ", signed intersection tests " << checked
             << endl;
    }
};
// Select two one-term cells on each side and subtract their forced contributions.
struct Cut {
    const Grid &g;
    int high[2];
    int slot[6]{};
    vector<int> low;
    vector<Twin> list[4];
    vector<Twin> remaining;
    Twin Y[3]{};
    Cut(const Grid &g, int a, int b) : g(g), high{a, b} {
        for (int i = 0; i < 6; i++) {
            if (i != high[i / 3]) {
                slot[i] = ssize(low);
                low.push_back(i);
            }
        }
        for (int t = 0; t < 2; t++) {
            int l = high[t];
            for (int i = 0; i < 9; i++) {
                Y[g.target[l]][9 * t + i] = g.atom[l][i] * g.lead[l];
            }
        }
        for (auto &e : g.edges) {
            int n = 0, x = -1;
            bool ok = true;
            for (int t = 0; t < 2; t++) {
                if (e.id[t] >= 0 && e.cell[t] != high[t]) {
                    x = e.cell[t];
                    n++;
                    ok &= g.matches(e, t);
                }
            }
            if (!ok) {
                continue;
            }
            assert(n <= 1);
            Twin w[2]{};
            for (int t = 0; t < 2; t++) {
                if (e.id[t] >= 0 && e.cell[t] == high[t]) {
                    for (int i = 0; i < 9; i++) {
                        w[t][9 * t + i] = g.dict.t[e.id[t]][g.support[t][high[t] % 3][i]];
                    }
                }
            }
            int phases = e.id[0] >= 0 && e.id[1] >= 0 ? 3 : 1;
            for (int k = 0; k < phases; k++) {
                if (n == 0) {
                    Twin u = w[0];
                    u.saxpy(rt(k), w[1]);
                    remaining.push_back(u);
                } else {
                    int t = x / 3;
                    F f = g.dict.t[e.id[t]][g.pivot[x]];
                    Twin u = w[1 - t];
                    u.times(rt(k) * g.lead[x] * f.inv());
                    list[slot[x]].push_back(u);
                }
            }
        }
        for (auto &v : list) {
            assert(ssize(v) == 28);
        }
    }
    i64 checked = 0;
    int selected[4]{};
    void reject(const Sub &v) const {
        if (v.r == 3) {
            return;
        }
        assert(v.r == 2);
        Sub h;
        auto admit = [&](const Twin &x) {
            if (v.reduce(x).fst() == 18) {
                h.add(x);
            }
        };
        for (const auto &x : remaining) {
            admit(x);
        }
        assert(h.r < 2);
    }
    void dfs(int i, const array<Twin, 3> &y) {
        if (i < 4) {
            int j = g.target[low[i]];
            for (int u = 0; u < ssize(list[i]); u++) {
                selected[i] = u;
                auto z = y;
                z[j].minus(1, list[i][u]);
                dfs(i + 1, z);
            }
            return;
        }
        bool any = false;
        for (int j = 0; j < 4; j++) {
            any |= list[j][selected[j]].fst() != 18;
        }
        if (!any) {
            return;
        }
        checked++;
        Sub v;
        for (auto &x : y) {
            v.add(x);
        }
        reject(v);
    }
    void run() {
        dfs(0, {Y[0], Y[1], Y[2]});
        assert(checked == 28 * 28 * 28 * 28 - 1);
    }
};
void paired(int j, const D3 &dict) {
    Pairs d;
    TwinCheck c(d);
    Canonical m(j);
    Slice a(j);
    cout << "Paired sectors at " << j << ", measurement orbits " << ssize(m.groups) << endl;
    int bad[729][3] = {};
    int blocked = 0, count = 0;
    for (auto &ls : m.groups) {
        int v = ls[0], p = v / 9, g = v / 3 % 3, b = v % 3;
        int s = (b + 3 - g) % 3, t = (b + g) % 3;
        auto sub = a.make(p, s, t);
        int cap = c.rank1(sub);
        if (cap == 6) {
            cap = c.lines();
        }
        if (cap == 6) {
            for (int e : ls) {
                bad[e / 9][e / 3 % 3] |= 1 << (e % 3);
                blocked++;
            }
        }
        if (++count % 20 == 0) {
            cout << "Processed " << count << " orbits." << endl;
        }
    }
    cout << "Blocked measurements " << blocked << endl;
    Grid g(j, dict);
    g.filter(bad);
    Sparse sparse(g);
    cout << "Surviving endpoint pairs and singletons " << ssize(g.edges) << endl;
    i64 n = 0;
    for (int a = 0; a < 3; a++) {
        for (int b = 3; b < 6; b++) {
            Cut c(g, a, b);
            c.run();
            n += c.checked;
        }
    }
    cout << "Choices with a two-sided pivot rejected " << n << endl;
}
} // namespace trit
