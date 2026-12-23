#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

using namespace std;
using U = __uint128_t;
using Row = array<int, 128>;

namespace {
inline int ucount(U a) { return popcount((uint64_t)a) + popcount((uint64_t)(a >> 64)); }
inline int ufirst(U a) {
    return (uint64_t)a ? countr_zero((uint64_t)a) : 64 + countr_zero((uint64_t)(a >> 64));
}
inline int vbit(U a, int i) { return 1 - 2 * int((a >> i) & 1); }

bool stabilizer(U supp, U neg) {
    if (!supp) return true;
    int c = ucount(supp);
    if (c & (c - 1)) return false;
    int base = ufirst(supp);
    int basis[7], k = 0;
    int support[128] = {0};
    int s = 1;
    for (int d = 0; d < 128; d++)
        if ((supp >> (base ^ d)) & 1) {
            if (d == 0) continue;
            int bit = bit_floor((unsigned)d);
            if (k && bit_floor((unsigned)basis[k - 1]) == bit) continue;
            basis[k++] = d;
            for (int a = 0; a < s; a++) {
                support[a + s] = d ^ support[a];
                if (!((supp >> (base ^ support[a + s])) & 1)) return false;
            }
            s *= 2;
        }
    if (s != c) return false;
    int h[128];
    for (int j = 0; j < s; j++) h[j] = (neg >> (base ^ support[j])) & 1;
    for (int y = 1; y < s; y *= 2)
        for (int j = 0; j < s; j++)
            if (j & y) h[j] ^= h[j ^ y];
    for (int j = 0; j < s; j++)
        if (popcount((unsigned)j) > 2 && h[j]) return false;
    return true;
}

array<U, 256> make_lin() {
    array<U, 256> lin{};
    for (int j = 0; j < 256; j++)
        for (int k = 0; k < 128; k++)
            if ((popcount(unsigned(j & k)) + (j >> 7)) & 1) lin[j] |= U(1) << k;
    return lin;
}
}  // namespace

namespace ext28_mod {
Row in[4], target[4];
array<U, 256> lin;
U vals[5];
long long checked = 0, ok = 0;
map<pair<int, int>, long long> stats;
int picks[4];
int mask = 0, branch = 0;

void found(int m, U support, U minus, int delta, int sign) {
    if (!stabilizer(support, minus)) return;
    ok++;
    stats[{delta < 0 ? 0 : 1, ucount(support)}]++;
    if (ok <= 12) {
        cout << "branch " << branch << " active " << mask << " picks";
        for (int a : picks) cout << " " << a;
        cout << " add " << m << " weight " << ucount(support) << " point " << delta << " sign " << sign
             << endl;
    }
}

void candidate(int m, U a, U b, U c, U d) {
    checked++;
    int bad = -1;
    Row w;
    U supp = 0, neg = 0;
    for (int j = 0; j < 128; j++) {
        int h = target[branch][j] - vbit(d, j);
        if (mask & 1) h -= vbit(a, j);
        if (mask & 2) h -= vbit(b, j);
        if (mask & 4) h -= vbit(c, j);
        w[j] = h;
        if (h && abs(h) != m) {
            if (bad >= 0) return;
            bad = j;
        }
        if (h) supp |= U(1) << j;
        if (h < 0) neg |= U(1) << j;
    }
    if (bad < 0) found(m, supp, neg, -1, 0);
    for (int j = bad < 0 ? 0 : bad; j < (bad < 0 ? 128 : bad + 1); j++)
        for (int z : {-8, 8}) {
            int h = w[j] + z;
            if (h && abs(h) != m) continue;
            U e = U(1) << j;
            found(m, (supp & ~e) | (h ? e : 0), (neg & ~e) | (h < 0 ? e : 0), j, -z);
        }
}

void triple(U a, U b, U c, U offset) {
    U sum[4];
    sum[3] = a & b & c;
    sum[0] = ~(a | b | c);
    sum[2] = ((a & b) | (a & c) | (b & c)) & ~sum[3];
    sum[1] = ~(sum[0] | sum[2] | sum[3]);
    U eq[8] = {};
    for (int i = 0; i < 5; i++)
        for (int k = 0; k < 4; k++) eq[i + k] |= vals[i] & sum[k];
    int n = popcount((unsigned)mask) - 1;
    for (int m = (n & 1) ? 2 : 1; m <= 8; m += 2) {
        U allow[2] = {};
        for (int k = 0; k < 8; k++) {
            int h = -4 - n + 2 * k;
            if (h == 1 || abs(h - 1) == m) allow[0] |= eq[k];
            if (h == -1 || abs(h + 1) == m) allow[1] |= eq[k];
        }
        U forbidden = ~(allow[0] | allow[1]);
        if (forbidden & (forbidden - 1)) continue;
        U required = ~(allow[0] & allow[1]);
        U value = allow[1] ^ offset;
        for (int j = 0; j < 256; j++) {
            U error = ((lin[j] ^ value) & required) | forbidden;
            if (error & (error - 1)) continue;
            picks[3] = j;
            candidate(m, a, b, c, offset ^ lin[j]);
        }
    }
}

void run(int br) {
    for (auto& a : in)
        for (int& val : a) cin >> val;
    for (auto& a : target)
        for (int& val : a) cin >> val;
    assert(cin);
    lin = make_lin();
    branch = br;
    fill_n(vals, 5, U(0));
    checked = ok = 0;
    stats.clear();
    for (int j = 0; j < 128; j++) vals[(4 + target[branch][j]) / 2] |= U(1) << j;
    int n2 = 0, n4 = 0;
    for (int h : target[branch]) {
        n2 += abs(h) == 2;
        n4 += abs(h) == 4;
    }
    assert(n2 >= 2 && n4 >= 2);
    for (int orig = 1; orig <= 15; orig++) {
        mask = orig;
        int last = (mask & 8) ? 3 : countr_zero(unsigned(mask));
        if (last != 3) {
            mask ^= (1 << last) | 8;
            swap(in[last], in[3]);
        }
        U a[4] = {};
        for (int i = 0; i < 4; i++)
            if ((mask >> i) & 1)
                for (int j = 0; j < 128; j++)
                    if (in[i][j] < 0) a[i] |= U(1) << j;
        for (int i = 0; i < ((mask & 1) ? 256 : 1); i++)
            for (int j = 0; j < ((mask & 2) ? 256 : 1); j++)
                for (int k = 0; k < ((mask & 4) ? 256 : 1); k++) {
                    picks[0] = i;
                    picks[1] = j;
                    picks[2] = k;
                    triple(a[0] ^ lin[i], a[1] ^ lin[j], a[2] ^ lin[k], a[3]);
                }
        if (last != 3) swap(in[last], in[3]);
        cout << "mask " << orig << " candidate checks " << checked << " matches " << ok << endl;
    }
    if (branch < 2) assert(ok == 0);
    if (branch == 3) assert(ok > 0);
    for (auto [k, n] : stats)
        cout << "extra point " << k.first << " support " << k.second << " count " << n << endl;
}
}  // namespace ext28_mod

namespace check5_mod {
Row sub[2][4][64], full[2][257], target[4];
U support[2][4];
long long success = 0;

void record(U s, U neg) {
    if (stabilizer(s, neg)) success++;
}

void test(int d, int m, const Row& x, const Row& y, int r, int z) {
    Row a{};
    for (int j = 0; j < 128; j++) a[j] = target[d][j] - x[j] - y[j];
    for (int p = -1; p < 64; p++) {
        Row b = a;
        if (p >= 0)
            for (int j = 0; j < 128; j++) b[j] -= 2 * sub[0][r][p][j];
        for (int q = -1; q < 64; q++) {
            int bad = -1;
            U s = 0, neg = 0;
            Row w;
            for (int j = 0; j < 128; j++) {
                int val = w[j] = b[j] - (q < 0 ? 0 : 2 * sub[1][z][q][j]);
                if (!val) continue;
                if (abs(val) != m) {
                    if (bad != -1) {
                        bad = -2;
                        break;
                    }
                    bad = j;
                }
                s |= U(1) << j;
                if (val < 0) neg |= U(1) << j;
            }
            if (bad == -2) continue;
            if (bad == -1) record(s, neg);
            for (int j = bad == -1 ? 0 : bad; j < (bad == -1 ? 128 : bad + 1); j++)
                for (int c : {8, -8}) {
                    int b0 = w[j] + c;
                    if (b0 && abs(b0) != m) continue;
                    U bit = U(1) << j;
                    record((s & ~bit) | (b0 ? bit : 0), (neg & ~bit) | (b0 < 0 ? bit : 0));
                }
        }
    }
}

void run() {
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 4; j++) {
            for (auto& x : sub[i][j])
                for (auto& y : x) cin >> y;
            support[i][j] = 0;
            for (int k = 0; k < 128; k++)
                if (sub[i][j][0][k]) support[i][j] |= U(1) << k;
        }
    for (auto& a : full)
        for (int j = 1; j <= 256; j++)
            for (auto& y : a[j]) cin >> y;
    for (auto& a : target)
        for (auto& y : a) cin >> y;
    assert(cin);
    for (int d = 0; d < 4; d++) {
        success = 0;
        long long may = 0, nul = 0;
        for (auto& a : full[0])
            for (auto& b : full[1]) {
                U eq[7] = {};
                for (int j = 0; j < 128; j++) eq[abs(target[d][j] - a[j] - b[j])] |= U(1) << j;
                for (int r = 0; r < 4; r++)
                    for (int s = 0; s < 4; s++) {
                        U free_mask = ~(support[0][r] | support[1][s]);
                        if (ucount(free_mask & ~eq[0]) <= 1) {
                            nul++;
                            continue;
                        }
                        for (int m = 1; m <= 6; m++)
                            if (ucount(free_mask & ~(eq[0] | eq[m])) <= 1) {
                                may++;
                                test(d, m, a, b, r, s);
                            }
                    }
            }
        if (d == 0 || d == 1 || d == 2) assert(success == 0);
        if (d == 1 || d == 2) assert(!nul);
        if (d == 3) assert(success > 0);
        cout << d << " empty " << nul << " passed " << may << " matches " << success << endl;
    }
}
}  // namespace check5_mod

namespace dense_mod {
struct CosetVariants {
    U support;
    vector<Row> row;
};

vector<CosetVariants> translates(const Row& x) {
    map<U, vector<Row>> pool;
    for (int h = 0; h < 128; h++) {
        U s = 0;
        for (int i = 0; i < 128; i++)
            if (x[i ^ h]) s |= U(1) << i;
        if (pool.count(s)) continue;
        set<Row> choices;
        choices.insert(Row{});
        for (int z = 0; z < 128; z++)
            for (int r : {1, -1}) {
                Row a;
                for (int i = 0; i < 128; i++)
                    a[i] = r * x[i ^ h] * (1 - 2 * int(popcount(unsigned(z & i)) & 1));
                choices.insert(a);
            }
        pool[s] = {choices.begin(), choices.end()};
        assert(choices.size() == 1 + 2 * size_t(ucount(s)));
    }
    vector<CosetVariants> v;
    for (auto& [s, r] : pool) v.push_back({s, r});
    assert(v.size() * ucount(v[0].support) == 128);
    return v;
}

struct Dense {
    int idx, d;
    long long passed = 0, free_cnt = 0, hits = 0;
    Row w;
    void search(int m, const Row& base, const CosetVariants& a, const CosetVariants& b) {
        for (auto& x : a.row) {
            Row part;
            for (int j = 0; j < 128; j++) part[j] = base[j] - x[j];
            for (auto& y : b.row) {
                U sup = 0, neg = 0;
                int bad = -1;
                Row vals;
                for (int j = 0; j < 128; j++) {
                    int val = vals[j] = part[j] - y[j];
                    if (!val) continue;
                    if (abs(val) != m) {
                        if (bad >= 0) {
                            bad = -2;
                            break;
                        }
                        bad = j;
                    }
                    sup |= U(1) << j;
                    if (val < 0) neg |= U(1) << j;
                }
                if (bad == -2) continue;
                if (bad == -1 && stabilizer(sup, neg)) {
                    hits++;
                    return;
                }
                for (int j = bad == -1 ? 0 : bad; j < (bad == -1 ? 128 : bad + 1); j++)
                    for (int c : {8, -8}) {
                        int h = vals[j] + c;
                        if (h && abs(h) != m) continue;
                        U q = U(1) << j;
                        if (stabilizer((sup & ~q) | (h ? q : 0), (neg & ~q) | (h < 0 ? q : 0))) {
                            hits++;
                            return;
                        }
                    }
            }
        }
    }
    void solve(const Row (&cols)[5]) {
        auto a = translates(cols[0]), b = translates(cols[1]), r = translates(cols[2]), s = translates(cols[3]);
        assert(a.size() == 1 && b.size() == 1 && r.size() == 4 && s.size() == 4);
        for (int k = 0; k < 5; k++)
            for (int val : cols[k])
                if (val) assert(abs(val) == (k < 2 ? 1 : k < 4 ? 2 : 8));
        assert(count_if(cols[4].begin(), cols[4].end(), [](int x) { return x != 0; }) == 1);
        for (auto& x : a[0].row)
            for (auto& y : b[0].row) {
                Row base;
                U eq[7] = {};
                for (int j = 0; j < 128; j++) {
                    int val = base[j] = w[j] - x[j] - y[j];
                    assert(abs(val) <= 6);
                    eq[abs(val)] |= U(1) << j;
                }
                for (auto& u : r)
                    for (auto& v0 : s) {
                        U outer = ~(u.support | v0.support);
                        if (ucount(outer & ~eq[0]) < 2) {
                            free_cnt++;
                            continue;
                        }
                        for (int m = 1; m <= 6; m++)
                            if (ucount(outer & ~(eq[0] | eq[m])) <= 1) {
                                ++passed;
                                if (!hits) search(m, base, u, v0);
                            }
                    }
            }
        cout << "orbit " << idx << " branch " << d << " free " << free_cnt << " candidates " << passed
             << " hits " << hits << endl;
    }
};

void run(int only_orbit) {
    Row target[4];
    int n;
    cin >> n;
    for (auto& r : target)
        for (auto& x : r) cin >> x;
    for (int i = 0; i < n; i++) {
        int id;
        Row a[5];
        cin >> id;
        assert(id == i);
        for (auto& r : a)
            for (int& x : r) cin >> x;
        assert(cin);
        if (count_if(a[0].begin(), a[0].end(), [](int x) { return bool(x); }) != 128) continue;
        if (only_orbit >= 0 && i != only_orbit) continue;
        for (int d : {1, 2, 3, 0}) {
            Dense b{};
            b.w = target[d];
            b.idx = i;
            b.d = d;
            b.solve(a);
        }
    }
}
}  // namespace dense_mod

namespace sparse_mod {
struct Signed {
    U sup = 0, neg = 0;
    bool operator<(Signed b) const { return make_pair(sup, neg) < make_pair(b.sup, b.neg); }
};
struct Coset {
    U sup = 0;
    vector<U> neg;
    U qr = 0;
};
int basisdim(U supp, int* d) {
    int t = ufirst(supp);
    int m = 1;
    d[0] = t;
    for (int i = 1; i < 128; i++)
        if ((supp >> (t ^ i)) & 1) {
            if (m > 1 && bit_floor(unsigned(i)) <= bit_floor(unsigned(d[m - 1] ^ t))) continue;
            for (int j = 0; j < m; j++) {
                d[m + j] = d[j] ^ i;
                if (!((supp >> d[m + j]) & 1)) return 0;
            }
            m *= 2;
        }
    return m == ucount(supp) ? m : 0;
}
vector<Coset> translates(const Row& r, const array<U, 256>& lin) {
    map<U, set<U>> data;
    for (int x = 0; x < 128; x++) {
        U supp = 0, neg = 0;
        for (int j = 0; j < 128; j++)
            if (r[j ^ x]) {
                supp |= U(1) << j;
                if (r[j ^ x] < 0) neg |= U(1) << j;
            }
        if (data.count(supp)) continue;
        for (U c : lin) data[supp].insert((neg ^ c) & supp);
    }
    vector<Coset> v{{0, {0}}};
    int n = 0;
    for (auto& [k, cs] : data) {
        v.push_back({k, {cs.begin(), cs.end()}});
        n += cs.size();
    }
    assert(n == 256);
    return v;
}
struct Check {
    U piv[128]{};
    void add(U x) {
        while (x) {
            int k = ufirst(x);
            if (!piv[k]) {
                piv[k] = x;
                break;
            }
            x ^= piv[k];
        }
    }
    Check(U support, const array<U, 256>& lin) {
        add(support);
        for (int j = 0; j < 7; j++)
            for (int k = 0; k <= j; k++) add(support & lin[1 << j] & lin[1 << k]);
    }
    U reduce(U x) const {
        for (int j = 0; j < 128; j++)
            if ((x >> j) & 1) x ^= piv[j];
        return x;
    }
};
struct Pattern {
    U sup, signs;
    vector<Signed> dense;
};
struct Run {
    int id, branch;
    Row* cols;
    Row w;
    const array<U, 256>* lin;
    vector<Coset> group[5];
    vector<Pattern> patterns;
    bool point = false;
    long long tests = 0, passed = 0, candidates = 0, hits = 0;
    int forced = 129;
    bool detail = false;

    void build() {
        for (int j = 0; j < 5; j++) group[j] = translates(cols[j], *lin);
        int budget = 0;
        for (int j = 0; j < 5; j++) {
            int s = 0, a = 0;
            for (int t : cols[j])
                if (t) {
                    s++;
                    a = abs(t);
                }
            if (!j) {
                assert(s == 64 && a == 2);
                continue;
            }
            if (s == 1) {
                assert(j == 4 && a == 8);
                point = true;
            } else {
                assert(a == 4 && (s == 8 || s == 4));
            }
            budget += s;
        }
        assert(budget <= 25);
        map<pair<U, U>, vector<Signed>> types;
        for (auto& a : group[0])
            for (auto b : a.neg) {
                U odd = 0, signs = 0;
                int n = 0, units = 0, doubles = 0;
                for (int i = 0; i < 128; i++) {
                    int c = w[i] - (((a.sup >> i) & 1) ? vbit(b, i) : 0);
                    if (c & 1) odd |= U(1) << i;
                    if ((c & 2) != 0) signs |= U(1) << i;
                    n += c != 0;
                    units += abs(c) == 1;
                    doubles += abs(c) == 2;
                }
                if (branch) assert(odd ? units > budget : (doubles == n && n > budget));
                forced = min(forced, n);
                types[{odd, signs}].push_back({a.sup, b});
            }
        if (branch) assert(forced > budget);
        for (auto& [key, dense] : types) patterns.push_back({key.first, key.second, dense});
        if (point) group[4] = {{0, {0}}};
    }

    bool matchOdd(const Pattern& p, U s) const { return !(s & ~p.sup) && stabilizer(p.sup, s); }

    void record(Signed dense, Signed a, Signed b, Signed c, Signed d, int m, U sup, U signs, int pos,
                int delta) {
        ++hits;
        if (!detail) return;
        cout << "hit " << id << " " << branch;
        for (auto x : {dense, a, b, c, d}) {
            cout << " ";
            for (int j = 0; j < 128; j++) cout << (!((x.sup >> j) & 1) ? '.' : ((x.neg >> j) & 1) ? '-' : '+');
        }
        cout << " " << m << " ";
        for (int j = 0; j < 128; j++) cout << (!((sup >> j) & 1) ? '.' : ((signs >> j) & 1) ? '-' : '+');
        cout << " " << pos << " " << delta << endl;
    }

    void use(const Pattern& p, U support, const Coset& a, const Coset& b, const Coset& c, const Coset& d) {
        passed++;
        int m = p.sup ? 1 : 2;
        for (auto dense : p.dense) {
            Row res;
            for (int i = 0; i < 128; i++) res[i] = w[i] - (((dense.sup >> i) & 1) ? vbit(dense.neg, i) : 0);
            for (auto a0 : a.neg)
                for (auto b0 : b.neg)
                    for (auto c0 : c.neg)
                        for (auto d0 : d.neg) {
                            candidates++;
                            U minus = 0;
                            int bad = -1, delta = 0;
                            int j = 0;
                            for (; j < 128; j++) {
                                int t = res[j];
                                if ((a.sup >> j) & 1) t -= 2 * vbit(a0, j);
                                if ((b.sup >> j) & 1) t -= 2 * vbit(b0, j);
                                if ((c.sup >> j) & 1) t -= 2 * vbit(c0, j);
                                if ((d.sup >> j) & 1) t -= 2 * vbit(d0, j);
                                int mag = ((support >> j) & 1) ? m : 0;
                                if (abs(t) != mag) {
                                    if (!point || bad != -1) break;
                                    if (abs(t - 4) == mag) {
                                        t -= 4;
                                        delta = 4;
                                    } else if (abs(t + 4) == mag) {
                                        t += 4;
                                        delta = -4;
                                    } else {
                                        break;
                                    }
                                    bad = j;
                                }
                                if (t < 0) minus |= U(1) << j;
                            }
                            if (j != 128) continue;
                            auto output = [&](U negs, int k, int z) {
                                record(dense, {a.sup, a0}, {b.sup, b0}, {c.sup, c0}, {d.sup, d0}, m, support,
                                       negs, k, z);
                            };
                            if (stabilizer(support, minus)) {
                                output(minus, bad, delta);
                                if (!detail) return;
                            }
                            if (point && bad < 0 && m == 2)
                                for (int k = 0; k < 128; k++)
                                    if (((support >> k) & 1) && stabilizer(support, minus ^ (U(1) << k))) {
                                        output(minus ^ (U(1) << k), k, vbit(minus, k) * 4);
                                        if (!detail) return;
                                    }
                        }
        }
    }

    void solve() {
        build();
        for (auto& p : patterns) {
            Check code(p.sup, *lin);
            U pc = code.reduce(p.signs);
            for (int j = 1; j <= 4; j++)
                for (auto& a : group[j]) a.qr = code.reduce(a.sup);
            for (auto& a : group[1])
                for (auto& b : group[2])
                    for (auto& c : group[3]) {
                        if (hits && !detail) break;
                        U x = pc ^ a.qr ^ b.qr ^ c.qr;
                        for (auto& d : group[4]) {
                            U s = x ^ d.qr;
                            tests++;
                            if (!p.sup) {
                                int n = ucount(s);
                                if (!n || (n & (n - 1))) continue;
                                int basis[128];
                                if (!basisdim(s, basis)) continue;
                                use(p, s, a, b, c, d);
                            } else if (!s) {
                                U z = p.signs ^ a.sup ^ b.sup ^ c.sup ^ d.sup;
                                assert(matchOdd(p, z));
                                use(p, p.sup, a, b, c, d);
                            }
                        }
                    }
        }
        cout << "orbit " << id << " branch " << branch << " forced " << forced << " tests " << tests
             << " passed " << passed << " candidates " << candidates << " hit " << hits << endl;
    }
};

void run(int only_orbit) {
    Row target[4];
    int n;
    cin >> n;
    auto lin = make_lin();
    for (auto& r : target)
        for (auto& x : r) cin >> x;
    for (int i = 0; i < n; i++) {
        int id;
        Row a[5];
        cin >> id;
        assert(id == i);
        for (auto& r : a)
            for (int& x : r) cin >> x;
        assert(cin);
        if (count_if(a[0].begin(), a[0].end(), [](int x) { return bool(x); }) != 64) continue;
        if (only_orbit >= 0 && i != only_orbit) continue;
        for (int d : {1, 2, 3}) {
            Run r{};
            r.id = i;
            r.branch = d;
            r.cols = a;
            r.lin = &lin;
            r.detail = (only_orbit >= 0);
            for (int j = 0; j < 128; j++) {
                assert(target[d][j] % 2 == 0);
                r.w[j] = target[d][j] / 2;
            }
            r.solve();
        }
    }
}
}  // namespace sparse_mod

namespace sieve_mod {
using Vec8 = array<int8_t, 128>;
using Table = array<Vec8, 128>;
using Choice = array<int, 5>;
using Outcome = array<vector<int>, 5>;
Row target[4];
vector<Table> columns;

inline int project(int section, int branch) {
    return ((branch & 1) ? (section & 127) : 0) ^ ((branch & 2) ? (section >> 7) : 0);
}
inline bool aff(U x) { return stabilizer(x, 0); }

bool valid(const Vec8& v) {
    int a = 0, b = 0;
    U s = 0, y = 0, z = 0;
    for (int j = 0; j < 128; j++)
        if (v[j]) {
            int t = abs(int(v[j]));
            if (!a) a = t;
            if (a != t) {
                if (!b) b = t;
                if (b != t) return false;
                y |= U(1) << j;
            }
            s |= U(1) << j;
            if (v[j] < 0) z |= U(1) << j;
        }
    if (!s) return true;
    int n = ucount(s);
    if (n & (n - 1)) return false;
    if (b && (2 * ucount(y) != n || !aff(y))) return false;
    return stabilizer(s, z);
}

struct RowChoice {
    int index;
    Vec8 x;
};

struct Run {
    int id, j, a, b;
    Choice rays;
    Outcome lists;
    vector<Choice> matches;
    long long calls = 0;
    bool stopped = false;
    static constexpr int maxmatches = 20000;
    vector<RowChoice> opts[5];
    int ord[5];
    Choice pick;

    long long prepare(int branch, const Outcome& active) {
        long long m = 1;
        for (int i = 0; i < 5; i++) {
            ord[i] = i;
            bool done[128] = {};
            opts[i].clear();
            opts[i].push_back({0, {}});
            for (int c : active[i]) {
                int h = project(c, branch);
                if (done[h]) continue;
                done[h] = true;
                for (int sign : {1, -1}) {
                    RowChoice z;
                    z.index = sign * (1 + h);
                    for (int k = 0; k < 128; k++) z.x[k] = sign * columns[rays[i]][h][k];
                    opts[i].push_back(z);
                }
            }
            m *= opts[i].size();
        }
        sort(ord, ord + 5, [&](int i, int k) { return make_pair(opts[i].size(), i) < make_pair(opts[k].size(), k); });
        return m;
    }

    void walk(int d, const Vec8& t) {
        if (stopped) return;
        int i = ord[d];
        for (auto& cand : opts[i]) {
            Vec8 res;
            for (int k = 0; k < 128; k++) res[k] = t[k] - cand.x[k];
            pick[i] = cand.index;
            if (d < 4)
                walk(d + 1, res);
            else {
                calls++;
                if (valid(res)) {
                    if (matches.size() >= maxmatches) {
                        stopped = true;
                        return;
                    }
                    matches.push_back(pick);
                }
            }
            if (stopped) return;
        }
    }

    void search(int branch) {
        matches.clear();
        calls = 0;
        stopped = false;
        Vec8 w;
        for (int k = 0; k < 128; k++) w[k] = target[branch][k];
        walk(0, w);
    }

    void test() {
        vector<pair<long long, int>> order;
        for (int val : {1, 2, 3})
            if ((popcount(unsigned(a & val)) ^ popcount(unsigned(b & val))) & 1)
                order.emplace_back(prepare(val, lists), val);
        assert(order.size() == 2);
        sort(order.begin(), order.end());
        auto [cost, one] = order[0];
        int two = order[1].second;
        prepare(one, lists);
        search(one);
        assert(!stopped);
        cout << "test " << j << " " << a << " " << b << " first " << one << " cost " << calls
             << " hits " << matches.size();
        if (!matches.empty()) {
            auto first = matches;
            Outcome can;
            for (int i = 0; i < 5; i++) {
                for (int c : lists[i])
                    if (any_of(first.begin(), first.end(),
                               [&](auto& p) { return !p[i] || abs(p[i]) - 1 == project(c, one); }))
                        can[i].push_back(c);
            }
            prepare(two, can);
            search(two);
            assert(!stopped);
            cout << " second " << two << " cost " << calls << " hits " << matches.size();
            int cnt = 0;
            for (auto& x : first)
                for (auto& y : matches) {
                    bool ok = true;
                    for (int i = 0; i < 5; i++) {
                        if (!x[i] || !y[i]) continue;
                        if (!any_of(lists[i].begin(), lists[i].end(), [&](int c) {
                                return project(c, one) == abs(x[i]) - 1 && project(c, two) == abs(y[i]) - 1;
                            })) {
                            ok = false;
                            break;
                        }
                    }
                    if (ok) cnt++;
                }
            cout << " joint " << cnt;
            assert(cnt == 0);
        }
        cout << endl;
    }
};

void run(int only_orbit) {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    int id, n, k;
    cin >> id >> n >> k;
    for (auto& t : target)
        for (auto& x : t) cin >> x;
    columns.assign(k, Table{});
    for (int j = 0; j < k; j++) {
        int idx;
        cin >> idx;
        assert(idx == j);
        for (auto& u : columns[j])
            for (auto& x : u) {
                int val;
                cin >> val;
                assert(abs(val) <= 8);
                x = val;
            }
    }
    for (int i = 0; i < n; i++) {
        Run r{};
        r.id = id;
        cin >> r.j;
        assert(i == r.j);
        for (auto& x : r.rays) {
            cin >> x;
            assert(0 <= x && x < k);
        }
        for (int h = 0; h < 3; h++) {
            cin >> r.a >> r.b;
            bool ok = true;
            for (auto& a : r.lists) {
                int m;
                cin >> m;
                if (!m) ok = false;
                a.resize(m);
                for (int& c : a) cin >> c;
            }
            assert(cin);
            if (!ok || (only_orbit >= 0 && only_orbit != i)) continue;
            r.test();
        }
    }
}
}  // namespace sieve_mod

int main(int argc, char** argv) {
    assert(argc >= 2);
    string mode = argv[1];
    if (mode == "check5") {
        check5_mod::run();
    } else if (mode == "extension28") {
        assert(argc == 3);
        ext28_mod::run(stoi(argv[2]));
    } else if (mode == "densebranch") {
        dense_mod::run(argc >= 3 ? stoi(argv[2]) : -1);
    } else if (mode == "sparsebranch") {
        sparse_mod::run(argc >= 3 ? stoi(argv[2]) : -1);
    } else if (mode == "sieve") {
        sieve_mod::run(argc >= 3 ? stoi(argv[2]) : -1);
    } else {
        abort();
    }
    return 0;
}
