// Enumerate inclusion-minimal covers of each three-site target.
#pragma once
#include "lines.hpp"
namespace trit {
using Graph = vector<Rset>;
using Ids = vector<int>;
using Sys = System<27, 10>;
// Independent sets of columns must be cliques in the compatibility graph.
struct Search {
    const D3 &d;
    const Graph &a;
    const Target &w;
    int k;
    vector<Ids> hits;
    array<long long, 7> paths{};
    vector<pair<int, int>> mins;
    int order[rays3];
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
        paths[ssize(sel)]++;
        if (all.r == basis.r) {
            if (minimal(sel)) {
                auto z = sel;
                sort(z.begin(), z.end());
                hits.push_back(move(z));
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
    void run(const Rset &alive) {
        for (int z = alive.next(-1); z < rays3; z = alive.next(z)) {
            mins.emplace_back(a[z].count(), z);
        }
        sort(mins.begin(), mins.end());
        for (int i = 0; i < ssize(mins); i++) {
            order[mins[i].second] = i;
        }
        Sys g(w);
        Ids sel, left;
        for (int h = 0; h < ssize(mins); h++) {
            int z = mins[h].second;
            Sys projected = g, basis;
            basis.add(d.t[z]);
            projected.add(d.t[z]);
            sel = {z};
            left.clear();
            for (int i = a[z].next(-1); i < rays3; i = a[z].next(i)) {
                if (order[i] > h) {
                    left.push_back(i);
                }
            }
            if (ssize(left) >= 256) {
                sort(left.begin(), left.end(), [&](int a, int b) { return order[a] < order[b]; });
            }
            dfs(sel, left, basis, projected);
        }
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
        const int k = 5;
        assert(Sys(v).r == 2);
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
        // A surviving list can be padded to size five. Intersect the restrictions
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
        Search st(d, edges, v, k);
        st.run(current);
        cout << " blocked " << blocked << ", tight " << tight << ", vertices " << current.count();
        return move(st.hits);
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
