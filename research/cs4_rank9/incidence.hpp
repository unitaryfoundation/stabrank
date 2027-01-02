// Eliminate quartets with pair intersections of dimension at most two.
#pragma once
#include "planes.hpp"

namespace lifts {

struct SixToFour {
    Context &C;
    int q;
    Factor Q;
    vector<ListI> checks0;
    Channel &source;
    map<int, int> moved;
    SixToFour(Context &c, int v)
        : C(c), q(v), Q(128, C.R.down(q)), source(c.get(c.reverse.at(C.R.down(q)))) {
        assert(c.act.at(c.reverse.at(C.R.down(q))).src == q);
        for (auto &v : source.columns) {
            V w = Q.project(v);
            simplify(w);
            checks0.push_back(checks(expectations(w)));
            assert(checks0.back().size() == 63);
        }
        for (auto &[g, t] : C.permits) {
            moved[g] = c.act.at(c.reverse.at(g)).src;
        }
    }
    pair<int, int> lifts(int y) const {
        int a = Q.up(y);
        return {a, pmul(a, Q.s.p, 128)};
    }
    int proj(int t, const set<int> &live, bool require_short) const {
        auto it = C.permits.find(t);
        if (it == C.permits.end()) {
            return 0;
        }
        if (shortcase(it->second)) {
            return 1;
        }
        if (require_short) {
            return 0;
        }
        return live.count(moved.at(t));
    }
    bool possible(const Indices &r, const set<int> &live, bool local, int &maxh) const {
        maxh = 0;
        for (int j = 0; j < 4; j++) {
            for (int k = 0; k < j; k++) {
                auto g = common(checks0[r[j]], checks0[r[k]]);
                int m = lg(1 + g.size());
                maxh = max(m, maxh);
                if (m < 2) {
                    continue;
                }
                bool need = local || m >= 3;
                auto test = [&](int t) {
                    auto [a, b] = lifts(t);
                    return proj(a, live, need) + 2 * proj(b, live, need);
                };
                if (!permits_pair(g, 64, test)) {
                    return false;
                }
            }
        }
        assert(maxh >= 1);
        return true;
    }
};
} // namespace lifts

namespace lifts {
using Mask64 = uint64_t;
struct Link {
    int k, j;
    ListI g;
    vector<int> left, right;
    vector<pair<int, int>> labels;
};
// Lift simultaneously on the spans of the pair intersections.
struct Candidates {
    SixToFour &H;
    vector<Link> links;
    ListI all[4], bases[4];
    int m[4] = {};
    int maximum = 0;
    int total = 0;
    int base;
    Candidates(SixToFour &H, const Indices &t) : H(H) {
        for (int j = 0; j < 4; j++) {
            for (int k = 0; k < j; k++) {
                auto g = common(H.checks0[t[j]], H.checks0[t[k]]);
                int r = lg(1 + g.size());
                maximum = max(maximum, r);
                if (r > 2) {
                    return;
                }
                if (!r) {
                    continue;
                }
                for (int a : {j, k}) {
                    all[a].insert(all[a].end(), g.begin(), g.end());
                }
                Link L;
                L.k = k;
                L.j = j;
                L.g = g;
                for (int y : g) {
                    L.labels.push_back(H.lifts(-y));
                }
                links.push_back(std::move(L));
            }
        }
        assert(maximum >= 1);
        for (int j = 0; j < 4; j++) {
            auto &b = bases[j];
            b.push_back(0);
            for (int u : all[j]) {
                if (find(b.begin(), b.end(), u) == b.end()) {
                    int l = b.size();
                    for (int i = 0; i < l; i++) {
                        b.push_back(pmul(b[i], u, 64));
                    }
                }
            }
            m[j] = b.size();
            assert(m[j] <= 64);
        }
        for (auto &L : links) {
            for (int u : L.g) {
                L.left.push_back(find(bases[L.k].begin(), bases[L.k].end(), u) -
                                 bases[L.k].begin());
                L.right.push_back(find(bases[L.j].begin(), bases[L.j].end(), u) -
                                  bases[L.j].begin());
            }
        }
    }
    template <class Can, class Chosen>
    bool solve(Can &can, Chosen &chosen, bool allow_triple, int j = 0) {
        if (j == 4) {
            total++;
            return chosen(used);
        }
        bool have = false;
        for (int x = 0; x < m[j]; x++) {
            bool ok = true;
            int t = used.size();
            for (auto &L : links) {
                if (L.j == j) {
                    int hits = 0;
                    for (int i = 0; i < int(L.g.size()); i++) {
                        int b = par(L.left[i] & pick[L.k]);
                        if (b != par(L.right[i] & x)) {
                            continue;
                        }
                        int r = b ? L.labels[i].second : L.labels[i].first;
                        bool repeated = false;
                        for (auto &z : used) {
                            if (z[0] == r) {
                                repeated = true;
                            }
                        }
                        if (++hits > 1 || (repeated && (!allow_triple || !shortcase_type(r))) ||
                            !can(r, L.k, j)) {
                            ok = false;
                            break;
                        }
                        used.push_back({r, L.k, j});
                    }
                    if (!ok) {
                        break;
                    }
                }
            }
            if (ok) {
                pick[j] = x;
                have = solve(can, chosen, allow_triple, j + 1);
            }
            used.resize(t);
            if (have) {
                return true;
            }
        }
        return false;
    }
    int pick[4];
    vector<array<int, 3>> used;
    bool shortcase_type(int r) const {
        auto it = H.C.permits.find(r);
        return it != H.C.permits.end() && shortcase(it->second);
    }
};
// Repeatedly discard a measurement if no quartet has a valid lift.
struct Coarse {
    Context &C;
    int p;
    set<int> live;
    map<int, unique_ptr<SixToFour>> inc;
    map<int, vector<int>> kept;
    Coarse(Context &c, const vector<int> &qs) : C(c), p(c.R.p) {
        set<int> all;
        for (int q : qs) {
            int id = C.permits.at(C.R.down(q));
            if (shortcase(id)) {
                continue;
            }
            all.insert(q);
            if (six_bits.count(id)) {
                live.insert(q);
            }
        }
        for (int q : live) {
            inc[q] = make_unique<SixToFour>(C, q);
            auto &h = *inc[q];
            int j = 0;
            for (auto &r : *h.source.rows) {
                int m = 0;
                if (h.possible(r, live, false, m) && m <= 2) {
                    kept[q].push_back(j);
                }
                j++;
            }
        }
    }
    bool update(bool verbose = true) {
        bool changed = false;
        for (auto &[q, ptr] : inc) {
            if (live.count(q)) {
                SixToFour &H = *ptr;
                int id = C.permits.at(C.R.down(q));
                int start = kept[q].size();
                map<int, int> partners;
                auto can = [&](int r, int, int) {
                    auto it = C.permits.find(r);
                    if (it == C.permits.end()) {
                        return false;
                    }
                    return bool(live.count(H.moved.at(r)));
                };
                auto choose = [&](auto &list) {
                    for (auto &z : list) {
                        partners[H.moved.at(z[0])]++;
                    }
                    return true;
                };
                erase_if(kept[q], [&](int j) {
                    auto &r = (*H.source.rows)[j];
                    Candidates A(H, r);
                    return !A.solve(can, choose, false);
                });
                if (kept[q].empty()) {
                    live.erase(q);
                    changed = true;
                }
                if (verbose) {
                    cout << p << " " << q << " " << id << " " << start << " " << kept[q].size()
                         << " |";
                    for (auto &[key, c] : partners) {
                        cout << " " << key << ":" << c;
                    }
                    cout << endl;
                }
            }
        }
        return changed;
    }
};
map<int, vector<int>> roots4() {
    map<int, vector<int>> h;
    int p, q, id, count;
    ifstream in(".permit");
    while (in >> p >> q >> id >> count) {
        if (!shortcase(id)) {
            h[p].push_back(q);
        }
    }
    return h;
}
} // namespace lifts
namespace arms {
using namespace slices;
using G = pair<Z, ListI>;
using Two = array<int, 2>;
struct Keys {
    map<G, int> labels;
    vector<ListI> fixed;
    map<int, int> index;
    int id(int t) { return index.at(t); }
    int get(Pool &p, int t) {
        auto [it, ok] = index.try_emplace(t);
        if (!ok) {
            return it->second;
        }
        assert(t > 0);
        V a = p.data[t];
        Z value;
        for (auto &z : a) {
            if (z) {
                value = z.canonical();
                break;
            }
        }
        simplify(a);
        auto g = checks(expectations(a));
        assert(g.size() == 31);
        if (fixed.size() <= size_t(t)) {
            fixed.resize(t + 1);
        }
        fixed[t] = g;
        for (int &x : g) {
            x = abs(x);
        }
        auto [pos, _] = labels.try_emplace({value, g}, labels.size() + 1);
        return it->second = pos->second;
    }
};
// Pair equal weighted unsigned groups on the other two nonempty sectors.
struct Rows {
    vector<Indices> options;
    map<Two, vector<int>> by;
    void prepare(Keys &keys, Pool &p, const vector<Edge> &edges) {
        for (auto &e : edges) {
            assert(e[0] == Indices{});
            auto a = e[1];
            bool ok = true;
            for (int j = 0; j < 4; j++) {
                keys.get(p, a[j]);
                for (int k = 0; k < j; k++) {
                    if (common(keys.fixed[a[j]], keys.fixed[a[k]]).size() > 1) {
                        ok = false;
                    }
                }
            }
            if (ok) {
                options.push_back(a);
            }
        }
        setup(keys);
    }
    void setup(Keys &k) {
        by.clear();
        for (int i = 0; i < int(options.size()); i++) {
            for (int a = 0; a < 4; a++) {
                for (int b = a + 1; b < 4; b++) {
                    auto &r = options[i];
                    int x = k.id(r[a]), y = k.id(r[b]);
                    if (x > y) {
                        swap(x, y);
                    }
                    by[{x, y}].push_back(i);
                }
            }
        }
    }
    bool prune(Keys &k, const Rows &u, const Rows &v) {
        auto count = options.size();
        erase_if(options, [&](Indices a) {
            for (int &x : a) {
                x = k.id(x);
            }
            sort(a.begin(), a.end());
            for (int b = 1; b < 4; b++) {
                int c = 1 + (b % 3), d = 1 + (c % 3);
                if (c > d) {
                    swap(c, d);
                }
                Two x = {a[0], a[b]}, y = {a[c], a[d]};
                if ((u.by.count(x) && v.by.count(y)) || (u.by.count(y) && v.by.count(x))) {
                    return false;
                }
            }
            return true;
        });
        if (options.size() == count) {
            return false;
        }
        setup(k);
        return true;
    }
};
void run(Library &L) {
    int cases = 0;
    map<int, vector<int>> h;
    int p, q, id, count;
    ifstream in(".permit");
    while (in >> p >> q >> id >> count) {
        if (five_bits.count(id)) {

            h[p].push_back(q);
        }
    }
    for (auto &[p, qs] : h) {
        Context c(p, L);
        for (int raw : qs) {
            int q = c.reverse.at(c.R.down(raw));

            Split s(128, c.R.down(q));
            V w = s.halves(c.R.f).first;
            auto g = checks(expectations(w));
            assert(g.size() == 1);
            Factor Q(128, c.R.down(q));
            int z = Q.up(-g[0]), b = pmul(z, Q.s.p, 128);
            int r = c.reverse.at(z), t = c.reverse.at(b);
            assert(five_bits.count(c.act.at(r).id) && five_bits.count(c.act.at(t).id));
            cases++;
            Slice x(c, q, r);
            assert(!norm(x.goal[0]));
            Keys K;
            Rows rows[3];
            int i = 0;
            for (int a : {q, r, t}) {
                auto f = x.load(a, 0, i + 1);
                rows[i].prepare(K, x.pool, f);
                ++i;
            }
            for (;;) {
                bool changed = false;
                for (int i = 0; i < 3; i++) {
                    changed |= rows[i].prune(K, rows[(i + 1) % 3], rows[(i + 2) % 3]);
                }
                if (!changed) {
                    break;
                }
            }
            for (auto &a : rows) {
                assert(a.options.empty());
            }
        }
    }
    assert(cases == 14);
    cout << "Five-bit cases excluded: " << cases << endl;
}
} // namespace arms

namespace lifts {
void exceptional(Library &L) {
    Context C(21760, L);
    int q = 43520;
    auto &H = C.get(q);
    Factor Q(128, C.R.down(q));
    assert(Q.s.p == 85 * 128);
    vector<int> mass;
    vector<ListI> G;
    for (auto &v : H.columns) {
        auto x = Q.project(v);
        G.push_back(checks(expectations(x)));
        assert(norm(x) == 16 * 1024 || norm(x) == 32 * 1024);
        for (Z a : x) {
            assert((a.r | a.i) % 32 == 0);
        }
        mass.push_back(norm(x) / 1024);
    }
    int counts[5] = {};
    for (auto &t : *H.rows) {
        bool forced[4] = {};
        bool diagonal = false;
        for (int j = 0; j < 4; j++) {
            for (int k = 0; k < j; k++) {
                for (int u : common(G[t[j]], G[t[k]])) {
                    int r = Q.up(-u), s = pmul(r, Q.s.p, 128);
                    auto can = [&](int a) {
                        auto it = C.permits.find(a);
                        return it != C.permits.end() && it->second == 108;
                    };
                    if (!can(r) && !can(s)) {
                        forced[j] = forced[k] = true;
                        if (!(abs(r) % 128) && !par((abs(r) / 128) & 85)) {
                            diagonal = true;
                        }
                    }
                }
            }
        }
        assert(diagonal);
        int n = 0;
        for (int j = 0; j < 4; j++) {
            if (mass[t[j]] == 16) {
                assert(forced[j]);
                n++;
            }
        }
        counts[n]++;
    }
    assert(counts[1] == 384 && counts[4] == 3 && H.rows->size() == 387);
    cout << "Four-block outcomes checked: " << H.rows->size() << endl;
}
} // namespace lifts

namespace lifts {
void thin_quartets(Library &L) {
    arms::run(L);
    auto h = roots4();
    int count = 0;
    for (auto &[p, qs] : h) {
        Context C(p, L);
        Coarse S(C, qs);
        count += S.live.size();
        while (S.update(false)) {
        }
        if (p == 21760) {
            assert(S.live == set<int>{43520});
            assert(S.kept.at(43520).size() == 387);
        } else {
            assert(S.live.empty());
        }
    }
    assert(count == 7);
    exceptional(L);
}
} // namespace lifts
