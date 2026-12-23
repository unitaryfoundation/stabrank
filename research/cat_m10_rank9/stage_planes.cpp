// Stage 3: local check group assignments (rank-3 planes) and six-term plane lift exclusions.
#include "extension.hpp"
#include <atomic>
#include <bitset>
#include <sstream>
#include <thread>

namespace local_mod {
using namespace geom;
using Bits = bitset<128>;

int bit(int r) {
    assert(r && abs(r) < 64);
    return r > 0 ? r : 64 - r;
}
int shrink(int t) { return (t < 0 ? -1 : 1) * ((abs(t) & 15) + ((abs(t) >> 10) * 16)); }

struct Local {
    Bits g, permit;
    Local(const L& x) {
        for (int y : x)
            if (y) g.set(bit(y));
    }
};

void gen(vector<Local>& v, L g = {0}, int start = 1) {
    if (g.size() >= 4) v.emplace_back(g);
    if (g.size() == 8) return;
    for (int i = start; i < 64; i++) {
        bool ok = true;
        for (int j : g)
            if (!commute(i, j, 8) || (i ^ abs(j)) < i) ok = false;
        if (!ok) continue;
        for (int k : {i, -i}) {
            L h = g;
            for (int j : g) h.push_back(pmul(j, k, 8));
            gen(v, h, 1 << (32 - __builtin_clz(i)));
        }
    }
}

struct Test {
    int p;
    Split P;
    vector<Local> data;
    map<int, Bits> low;
    Bits allowed;
    array<int, 6> id;
    long long considered;
    array<int, 7> histogram;

    Test(int p) : p(p), P(16, shrink(p)) {
        gen(data);
        assert(data.size() == 2340);
        assert(count_if(data.begin(), data.end(), [](auto& a) { return a.g.count() == 3; }) == 1260);
        V target[2];
        for (int i : {0, 1}) {
            V c(16);
            for (int j = 0; j < 16; j++)
                if (par(j) == i) c[j] = Z{1}.rot(wt(j) / 2);
            target[i] = P.halves(c).first;
        }
        Root r(p);
        for (auto [x, q] : r.orig)
            if (r.A[x] == 5) {
                if (abs(q) & ~(15 + 15 * 1024)) q = pmul(q, D, 1024);
                assert(!(abs(q) & ~(15 + 15 * 1024)));
                int y = P.restrict_p(shrink(q));
                V u = add(target[0], apply_p(y, target[0])), v = add(target[1], apply_p(y, target[1]));
                assert(bool(norm(u)) != bool(norm(v)));
                auto w = norm(u) ? u : v;
                assert(ray(w));
                Bits m;
                for (int j : checks(expectations(w))) m[bit(j)] = true;
                assert(m.count() == 7 && m[bit(y)]);
                low[-y] = m;
                allowed.set(bit(-y));
            }
        for (auto& g : data)
            for (auto& [a, m] : low) {
                auto z = g.g & m;
                if (g.g[bit(a)] || z.count() == 7 || (z.count() == 3 && !z[bit(-a)]))
                    g.permit[bit(a)] = true;
            }
    }

    bool extend(int k, int x, Bits& used) const {
        if ((used & ~data[x].permit).any()) return false;
        Bits a;
        for (int j = 0; j < k; j++) {
            auto common = data[x].g & data[id[j]].g;
            if (common.count() == 7)
                for (int m = 0; m < j; m++)
                    if ((data[id[m]].g & common).count() == 7) return false;
            if ((common & ~allowed).any()) return false;
            a |= common;
        }
        if ((a & ~data[x].permit).any()) return false;
        for (int j = 0; j < k; j++)
            if ((a & ~data[id[j]].permit).any()) return false;
        for (auto& [t, g] : low)
            if (a[bit(t)]) {
                int z = 1;
                for (int j = 0; j < k; j++) z += data[id[j]].g[bit(t)];
                if (z >= 4) return false;
            }
        used |= a;
        return true;
    }

    void verify() {
        Bits shared;
        for (int i = 0; i < 6; i++)
            for (int j = 0; j < i; j++) shared |= data[id[i]].g & data[id[j]].g;
        assert(shared.count() == 4);
        int n = 0;
        for (int i = 0; i < 6; i++) {
            auto t = data[id[i]].g & shared;
            assert(t.count() == 2);
            for (int j = 0; j < i; j++) assert((data[id[j]].g & shared) != t);
            n += data[id[i]].g.count() == 3;
        }
        ++histogram[n];
    }

    long long run_one(int w) {
        int t = -P.restrict_p(shrink(w));
        assert(low.count(t));
        L kill, survive;
        for (int i = 0; i < (int)data.size(); i++) {
            auto& x = data[i];
            if (x.g[bit(t)]) kill.push_back(i);
            else if (x.permit[bit(t)]) survive.push_back(i);
        }
        assert(kill.size() == 90 && survive.size() == 21);
        considered = 0;
        histogram = {};
        for (int fixed : {2, 3}) {
            auto rec = [&](auto&& rec, int k, int j0, Bits used) -> void {
                if (k == 6) {
                    verify();
                    return;
                }
                if (k == 6 - fixed) j0 = 0;
                auto& pool = k < 6 - fixed ? survive : kill;
                for (int j = j0; j < (int)pool.size(); j++) {
                    Bits n = used;
                    int x = pool[j];
                    ++considered;
                    if (!extend(k, x, n)) continue;
                    id[k] = x;
                    rec(rec, k + 1, j, n);
                }
            };
            Bits u;
            u.set(bit(t));
            rec(rec, 0, 0, u);
        }
        const array<int, 7> zero_hist = {0, 0, 0, 0, 0, 0, 0};
        const array<int, 7> full_hist = {4096, 6144, 3840, 1280, 240, 24, 1};
        assert(histogram == zero_hist || histogram == full_hist);
        long long total = accumulate(histogram.begin(), histogram.end(), 0LL);
        printf("%d %d %lu %lld %lld", p, w, low.size(), considered, total);
        for (int x : histogram) printf(" %d", x);
        puts("");
        fflush(stdout);
        return total;
    }
};

void run() {
    int p, q, n, o, a, b;
    map<int, unique_ptr<Test>> T;
    int n_reps = 0;
    long long grand_total = 0;
    while (scanf("%d%d%d%d%d%d", &p, &q, &n, &o, &a, &b) == 6) {
        if (n != 5) continue;
        if (!T[p]) T[p] = make_unique<Test>(p);
        grand_total += T[p]->run_one(q);
        ++n_reps;
    }
    assert(n_reps == 14 && grand_total == 109375);
}
}  // namespace local_mod

namespace six_mod {
using namespace glue;

struct Panel {
    int idx, p, q, r, s, n;
};

void run(int jobs) {
    // Initialize static parity_map() before spawning threads.
    (void)parity_map();
    vector<Panel> panels;
    int p, q, r, s, n, c, a, b, d;
    int idx = 0;
    while (cin >> p >> q >> r >> s >> n >> c >> a >> b >> d) {
        idx++;
        if (n == 555) continue;
        panels.push_back({idx, p, q, r, s, n});
    }
    assert(panels.size() == 133);
    // Preload Root and Action maps per distinct p.
    map<int, map<int, Action>> Amap;
    map<int, unique_ptr<Root>> Rmap;
    for (auto& pan : panels) {
        if (!Rmap.count(pan.p)) {
            Amap[pan.p] = read_actions(pan.p);
            Rmap[pan.p] = make_unique<Root>(pan.p);
        }
    }
    vector<string> out(panels.size());
    atomic<size_t> next{0};
    vector<thread> workers;
    for (int t = 0; t < jobs; ++t) {
        workers.emplace_back([&]() {
            while (true) {
                size_t k = next.fetch_add(1);
                if (k >= panels.size()) break;
                auto pan = panels[k];
                Root& R = *Rmap.at(pan.p);
                const auto& A = Amap.at(pan.p);
                int qq = pan.q, rr = pan.r, ss = pan.s;
                if (R.A.at(R.down(qq)) == 5) swap(qq, ss);
                if (R.A.at(R.down(rr)) == 5) swap(rr, ss);
                bool tri = pan.n > 600;
                assert(pan.n == 567 || pan.n == 577 || pan.n == 666 ||
                       pan.n == 667 || pan.n == 677 || pan.n == 777);
                Plane H(R, qq, rr, ss);
                auto X = H.load(A.at(qq), 0, 1), Y = H.load(A.at(rr), 0, 2);
                auto Zv = tri ? H.load(A.at(ss), 1, 2) : vector<Key>{};
                Triangles T(H);
                long long hist[4] = {};
                map<array<int, 15>, int> profiles;
                LiftTest check{R, {}, {}};
                T.run(X, Y, Zv, tri, [&](const Answer& a6) {
                    array<int, 15> prof;
                    int stage = check.classify(a6, prof);
                    assert(stage < 3);
                    hist[stage]++;
                    if (stage == 2) profiles[prof]++;
                });
                assert(hist[3] == 0);
                auto& st = T.stat;
                ostringstream os;
                os << pan.idx << " " << pan.p << " " << qq << " " << rr << " " << ss << " "
                   << pan.n << " " << st.matches << " " << st.closures << " " << st.triangles
                   << " " << st.poss << " " << st.candidates << " " << st.pairs << " "
                   << st.solutions << " " << hist[0] << " " << hist[1] << " " << hist[2]
                   << " " << hist[3];
                for (auto& [tp, m] : profiles) {
                    os << " ";
                    for (int x : tp) os << x;
                    os << ":" << m;
                }
                os << "\n";
                out[k] = os.str();
            }
        });
    }
    for (auto& w : workers) w.join();
    for (auto& s : out) {
        assert(!s.empty());
        fputs(s.c_str(), stdout);
    }
}
}  // namespace six_mod

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    string mode = argv[1];
    int jobs = argc > 2 ? max(1, atoi(argv[2])) : max(1u, thread::hardware_concurrency());
    if (mode == "local") local_mod::run();
    else if (mode == "six") six_mod::run(jobs);
    else return 2;
    return 0;
}
