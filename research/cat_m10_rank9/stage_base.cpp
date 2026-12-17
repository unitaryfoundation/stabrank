// Stage 1: eight-qubit base, real Gram exclusion, joint pair census, and unshared-check exclusion.
#include "four.hpp"
#include "tri.hpp"
#include <atomic>
#include <iostream>
#include <mutex>
#include <sstream>
#include <thread>

namespace base8_mod {
using namespace lift4;

Decomp triples(const V& v, long long& matched) {
    Decomp out;
    int d = v.size();
    assert(checks(expectations(v)).empty());
    matched = 0;
    for (int p = 1; p < 2 * d; p++)
        for (int s : {p, -p}) {
            Split S(d, s);
            auto [a, b] = S.halves(v);
            assert(norm(a) && !ray(a));
            for (auto& [x, y] : pairs(a)) {
                ++matched;
                auto X = shifts(x), Y = shifts(y);
                V t = scale(b, 2);
                for (auto& r : X)
                    for (auto& w : Y) {
                        V h = add(add(t, r, -1), w, -1);
                        if (!ray(h)) continue;
                        List C = {S.join(x, r), S.join(y, w), S.join(V(d / 2), h)};
                        for (auto& z : C) assert(ray(z));
                        assert(add(add(C[0], C[1]), C[2]) == scale(v, 4));
                        sort(C.begin(), C.end());
                        out.insert(C);
                    }
            }
        }
    return out;
}

struct Count {
    long long total = 0, pass = 0, exact = 0;
};

void opposite(const V& v, const List& cols, Count& ct) {
    array<List, 3> shifts3;
    for (int i = 0; i < 3; ++i) {
        shifts3[i] = shifts(cols[i]);
        assert(shifts3[i].size() == 257);
    }
    vector<Gate3> filter;
    for (int s : {148, 203, 55, 9076, 88, 31, 496, 217, 3566, 8095, 431})
        filter.emplace_back(v, shifts3, s);
    for (int i = 0; i < 257; i++)
        for (int j = 0; j < 257; j++)
            for (int k = 0; k < 257; k++) {
                ++ct.total;
                if (!filter[0].pass(i, j, k)) continue;
                ++ct.pass;
                bool ok = true;
                for (int t = 1; t < (int)filter.size(); ++t)
                    if (!filter[t].pass(i, j, k)) {
                        ok = false;
                        break;
                    }
                if (!ok) continue;
                ++ct.exact;
                auto h = add(add(add(v, shifts3[0][i], -1), shifts3[1][j], -1), shifts3[2][k], -1);
                simplify(h);
                assert(norm(h) && !ray(h));
                assert(pairs(h, true).empty());
            }
}

void run(int jobs) {
    vector<int> ps;
    for (int k = 0; k <= 8; k += 2)
        for (int l = 0; l <= (8 - k) / 2; l++)
            if (k || l)
                for (int y : {0, 1})
                    if (k == 8 || !y)
                        for (int s : {1, -1})
                            if (!l || s == 1)
                                ps.push_back(s * ((1 << k) - 1 + 256 * (y + (((1 << l) - 1) << k))));
    vector<string> out(ps.size());
    atomic<size_t> next{0};
    vector<thread> workers;
    for (int t = 0; t < jobs; ++t) {
        workers.emplace_back([&]() {
            while (true) {
                size_t idx = next.fetch_add(1);
                if (idx >= ps.size()) break;
                int p = ps[idx];
                Split D8(256, 255 << 8);
                auto c = D8.halves(catket(8)).first;
                Split S(128, D8.restrict_p(p));
                auto [a, b] = S.halves(c);
                vector<Split> steps;
                auto h = compress(a, steps);
                int f = simplify(h);
                assert(steps.size() <= 1);
                long long m;
                auto tr = triples(h, m);
                Count ct;
                for (auto x : tr) {
                    for (auto& z : x) {
                        z = scale(z, f);
                        if (steps.empty()) z = scale(z, 2);
                        else z = steps[0].join(z, V(32));
                    }
                    assert(add(add(x[0], x[1]), x[2]) == scale(a, 8));
                    opposite(scale(b, 8), x, ct);
                }
                ostringstream os;
                os << p << " " << lg(h.size()) << " " << m << " " << tr.size() << " "
                   << ct.total << " " << ct.pass << " " << ct.exact << "\n";
                out[idx] = os.str();
            }
        });
    }
    for (auto& w : workers) w.join();
    for (auto& s : out) fputs(s.c_str(), stdout);
}
}  // namespace base8_mod

namespace realgram_mod {
using T = long long;
using M = array<array<T, 4>, 4>;
constexpr int gp[6][2] = {{0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}};

T minor3(const M& a, int col) {
    int p = col == 0 ? 1 : 0, q = col <= 1 ? 2 : 1, r = col == 3 ? 2 : 3;
    return a[0][p] * (a[1][q] * a[2][r] - a[1][r] * a[2][q]) +
           a[0][q] * (a[1][r] * a[2][p] - a[1][p] * a[2][r]) +
           a[0][r] * (a[1][p] * a[2][q] - a[1][q] * a[2][p]);
}

void run() {
    for (int b = 0; b <= 2; b++) {
        M W = {};
        auto e = [b](int j) { return j < b ? 2 : 1; };
        map<array<T, 6>, int> rec;
        T z = 0;
        for (int d = 0; d < 81; d++) {
            int u = d;
            for (int i = 0; i < 4; i++) {
                W[i][i] = (8 + 4 * (u % 3)) * e(i);
                u /= 3;
            }
            auto search = [&](auto&& self, int k) -> void {
                if (k < 6) {
                    auto [i, j] = gp[k];
                    int m = e(i) == e(j) ? 3 : 2, h = e(i) == e(j) ? e(i) : 2;
                    for (int t = -m; t <= m; ++t) {
                        W[i][j] = W[j][i] = t * h;
                        self(self, k + 1);
                    }
                    return;
                }
                ++z;
                array<T, 4> x;
                T g = 0, s = 0;
                for (int j = 0; j < 4; j++) {
                    x[j] = (j % 2 ? 1 : -1) * minor3(W, j);
                    if (x[j] <= 0) return;
                    g = gcd(g, x[j]);
                    s += x[j] * W[3][j];
                }
                if (s) return;
                for (auto& r : x) r /= g;
                T q = 0;
                for (int j = 0; j < 4; j++) q += 8 * e(j) * x[j] * x[j];
                for (int t = 0; t < 64; t++) {
                    T h = q;
                    for (int i = 0; i < 6; i++) {
                        auto [a, c] = gp[i];
                        int p = (t >> i & 1) ? 1 : -1;
                        if (e(a) != e(c)) {
                            if (p > 0) {
                                h = -1;
                                break;
                            }
                            continue;
                        }
                        if (abs(W[a][c] / e(a) - p) > 2) {
                            h = -1;
                            break;
                        }
                        h += 2 * x[a] * x[c] * p * e(a);
                    }
                    if (h < 0) continue;
                    assert(h);
                    T f = h;
                    while (!(f % 2)) f /= 2;
                    for (T j = 3; j * j <= f; j += 2)
                        while (f % (j * j) == 0) f /= j * j;
                    auto y = x;
                    sort(y.begin(), y.begin() + b);
                    sort(y.begin() + b, y.end());
                    rec[{f, h, y[0], y[1], y[2], y[3]}]++;
                }
            };
            search(search, 0);
        }
        printf("class %d total %lld survivors %lu\n", b, z, rec.size());
        for (auto [k, c] : rec) {
            printf(" %d", c);
            for (auto x : k) printf(" %lld", x);
            puts("");
        }
    }
}
}  // namespace realgram_mod

namespace census_mod {
void run(int jobs) {
    vector<pair<int, int>> items;
    int a, b;
    while (scanf("%d%d", &a, &b) == 2) items.emplace_back(a, b);
    for (int i = 1; i <= 256; i++) spectra[i].init(i);
    vector<string> out(items.size());
    atomic<size_t> next{0};
    vector<thread> workers;
    for (int t = 0; t < jobs; ++t) {
        workers.emplace_back([&]() {
            vector<int> v(16384);
            while (true) {
                size_t idx = next.fetch_add(1);
                if (idx >= items.size()) break;
                auto [ia, ib] = items[idx];
                build(ia, ib, v.data());
                int m = 0;
                for (int x : v) m += abs(x) == v[0];
                int w = (m == 1 ? scan(v.data()) : 0);
                ostringstream os;
                os << ia << " " << ib << " " << v[0] << " " << m << " " << w << "\n";
                out[idx] = os.str();
            }
        });
    }
    for (auto& w : workers) w.join();
    for (auto& s : out) fputs(s.c_str(), stdout);
}
}  // namespace census_mod

namespace unshared_mod {
using namespace amp;

V from(const vector<int>& g) {
    int d = g.size() + 1;
    V v(d);
    for (int j = 0; j < d; j++) {
        bool ok = true;
        for (int a : g)
            if (abs(a) % d == 0 && par(j & (abs(a) / d)) != (a < 0)) {
                ok = false;
                break;
            }
        if (!ok) continue;
        for (int a : g) v[j ^ (abs(a) % d)] = Z{1, 0}.rot(exponent(a, d) + 2 * par(j & (abs(a) / d)));
        v[j] = {1};
        break;
    }
    assert(ray(v));
    return v;
}

void run(int jobs) {
    B6.init();
    B5.init();
    vector<pair<int, int>> items;
    int a, b;
    while (scanf("%d%d", &a, &b) == 2) items.emplace_back(a, b);
    vector<string> out(items.size());
    atomic<size_t> next{0};
    vector<thread> workers;
    for (int t = 0; t < jobs; ++t) {
        workers.emplace_back([&]() {
            while (true) {
                size_t idx = next.fetch_add(1);
                if (idx >= items.size()) break;
                auto [ia, ib] = items[idx];
                vector<Split> steps;
                auto h = compress(project10(ia, ib), steps);
                simplify(h);
                auto w = primitive(h);
                assert(h.size() == 64 && checks(w).empty());
                Groups<6> G;
                int nc = 0;
                for (int p = 1; p < 4096; p++)
                    for (int s : {1, -1}) {
                        int e[1024];
                        B6.probes[p].apply(w.data(), e, s);
                        int k;
                        if (three_test(e, B5, 1, k)) {
                            ++nc;
                            G.A[p] |= s > 0 ? 2 : 1;
                        }
                    }
                vector<vector<int>> groups;
                G.keep = &groups;
                int n = G.count(numeric_limits<int>::max());
                assert(n >= 0 && size_t(n) == groups.size());
                int anchors = 0;
                for (auto& g : groups) {
                    V v = from(g);
                    if (32LL * dot(v, h).norm() >= 5LL * norm(h) * norm(v)) ++anchors;
                }
                assert(!anchors);
                ostringstream os;
                os << ia << " " << ib << " " << nc << " " << n << " " << anchors << "\n";
                out[idx] = os.str();
            }
        });
    }
    for (auto& w : workers) w.join();
    for (auto& s : out) fputs(s.c_str(), stdout);
}
}  // namespace unshared_mod

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    string mode = argv[1];
    int jobs = argc > 2 ? max(1, atoi(argv[2])) : max(1u, thread::hardware_concurrency());
    if (mode == "base8") base8_mod::run(jobs);
    else if (mode == "realgram") realgram_mod::run();
    else if (mode == "census") census_mod::run(jobs);
    else if (mode == "unshared") unshared_mod::run(jobs);
    else return 2;
    return 0;
}
