#pragma once
#include "core.hpp"

using R4 = array<int8_t, 16>;

namespace real {
constexpr int len3 = 43046721;
inline uint64_t pass3[(len3 + 63) / 64];
constexpr int bits5 = 27, mask5 = (1u << bits5) - 1;
inline uint64_t pass5[(1u << bits5) / 64];
inline unsigned char syn[65536], cosets[65536][32];
inline bool prepared = false;
inline bool inv_ready = false;

template <int n>
const vector<int> labels = [] {
    constexpr int M = 1 << (2 * n), N = 1 << n;
    vector<int> list;
    for (int i = 1; i < M; i++)
        if (!parity((i >> n) & i & (N - 1))) {
            list.push_back(i);
            list.push_back(i + M);
        }
    return list;
}();

template <int n>
using Real = array<int8_t, 1 << n>;

template <int n>
Real<n - 1> project(const Real<n>& a, int p) {
    Real<n - 1> v;
    auto& q = ops<n>[p];
    if (q.x)
        for (int i = 0; i < (1 << (n - 1)); i++) v[i] = a[q.left[i]] + (1 - q.ph[i]) * a[q.right[i]];
    else
        for (int i = 0; i < (1 << (n - 1)); i++) v[i] = a[q.left[i]];
    return v;
}

template <int n>
Real<n> column(const vector<int>& g) {
    Real<n> a{};
    constexpr int N = 1 << n;
    for (int t = 0; t < N; t++) {
        bool valid = true;
        for (int p : g) {
            auto& q = ops<n>[p];
            if (!q.x && parity(t & q.z) != q.sign) {
                valid = false;
                break;
            }
        }
        if (!valid) continue;
        for (int p : g) {
            auto& q = ops<n>[p];
            assert(!(q.phase & 1));
            a[t ^ q.x] = 1 - 2 * (q.sign ^ parity(q.z & t));
        }
        return a;
    }
    abort();
}

inline int code3(const R4& w) {
    int a = 0;
    for (int j = 0; j < 16; j++) a = a * 3 + ((w[j] + 132) % 3);
    return a;
}

inline int code5(const R4& w) {
    unsigned s = 0, e = 0, c = 0;
    for (int j = 0; j < 16; j++) {
        int d = (w[j] + 130) % 5;
        s |= unsigned(d != 0) << j;
        e |= unsigned(d >= 3) << j;
        c = c * 3 + min(d, 5 - d);
    }
    unsigned k = c * 32 + cosets[s][syn[e]];
    return (k * 2654435769u) >> (32 - bits5);
}

inline bool filter(const R4& w) {
    unsigned a = code3(w);
    if (!((pass3[a >> 6] >> (a & 63)) & 1)) return false;
    unsigned b = code5(w);
    return (pass5[b >> 6] >> (b & 63)) & 1;
}

template <int n>
struct Order {
    vector<int> lev[n + 1];
    Order() {
        constexpr int M = 1 << (2 * n), N = 1 << n;
        array<int, M> p{};
        mt19937 gen(n + 33);
        int j = 1;
        while (j < M) {
            int t = gen() % (M - 1) + 1;
            if (find(p.begin(), p.begin() + j, t) != p.begin() + j) continue;
            for (int i = 0; i < j; i++) p[i + j] = p[i] ^ t;
            j *= 2;
        }
        for (int k = 1; k <= n; k++)
            for (int idx = k == 1 ? 1 : N << (k - 1); idx < (N << k); idx++) {
                int a = p[idx];
                if (!parity((a >> n) & a & (N - 1))) {
                    lev[k].push_back(a);
                    lev[k].push_back(a + M);
                }
            }
    }
};

template <int n>
const Order<n> order;

inline void prepare() {
    (void)ops<4>;
    (void)ops<5>;
    (void)ops<6>;
    (void)ops<7>;
    (void)labels<4>;
    (void)labels<5>;
    (void)labels<6>;
    (void)labels<7>;
    (void)order<5>;
    (void)order<6>;
    if (prepared) return;
    Groups<4> g;
    for (int i : labels<4>) g.good[i] = 1;
    g.contains(5000);
    assert(g.found.size() == 4320);
    vector<R4> rays, inds;
    for (auto& s : g.found) {
        auto a = column<4>(s);
        rays.push_back(a);
        if (*min_element(a.begin(), a.end()) >= 0) inds.push_back(a);
    }
    assert(inds.size() == 307);
    for (int i = 0; i < 65536; i++) {
        syn[i] = 0;
        for (int b = 0; b < 5; b++) {
            int m = b == 4 ? 15 : (15 ^ (1 << b));
            int x = 0;
            for (int j = 0; j < 16; j++)
                if ((m & j) == j) x ^= (i >> j) & 1;
            syn[i] |= x << b;
        }
    }
    for (int i = 65535; i >= 0; i--) {
        for (int b = 0; b < 32; b++) {
            if (i == 65535)
                cosets[i][b] = b;
            else {
                int j = (~i) & -(~i);
                cosets[i][b] = min(cosets[i | j][b], cosets[i | j][b ^ syn[j]]);
            }
        }
    }
    for (auto& a : rays)
        for (auto& b : rays) {
            for (int s : {1, -1}) {
                R4 w{};
                for (int i = 0; i < 16; i++) w[i] = a[i] + s * b[i];
                int x = code3(w);
                pass3[x >> 6] |= 1ULL << (x & 63);
                if (x) {
                    int y = 0;
                    for (int i = 0; i < 16; i++) y = y * 3 + ((132 - w[i]) % 3);
                    pass3[y >> 6] |= 1ULL << (y & 63);
                }
            }
        }
    for (auto& a : inds)
        for (auto& b : rays)
            for (int u : {1, 2})
                for (int v : {0, 1, -1, 2, -2}) {
                    R4 w{};
                    for (int i = 0; i < 16; i++) w[i] = u * a[i] + v * b[i];
                    int x = code5(w);
                    pass5[x >> 6] |= 1ULL << (x & 63);
                }
    for (auto& a : rays) assert(filter(a));
    prepared = true;
}

constexpr int field = 65537;
inline int reciprocal[field];
inline int mult(int x, int y) { return unsigned((uint64_t)x * y % field); }
inline int subm(int x, int y) { return x < y ? x + field - y : x - y; }

inline void initinv() {
    if (inv_ready) return;
    reciprocal[1] = 1;
    for (int a = 2; a < field; a++) reciprocal[a] = field - mult(field / a, reciprocal[field % a]);
    for (int a = 1; a < field; a++) assert(mult(a, reciprocal[a]) == 1);
    inv_ready = true;
}

template <int n>
using MR = array<int, 1 << n>;

template <int n>
MR<n> convert(const Real<n>& a) {
    MR<n> r;
    for (int i = 0; i < (1 << n); i++) r[i] = (field + a[i]) % field;
    return r;
}

template <int n>
MR<n> clearrow(MR<n> a, const MR<n>& b, int k) {
    if (a[k]) {
        int s = mult(a[k], reciprocal[b[k]]);
        for (int j = 0; j < (1 << n); j++) a[j] = subm(a[j], mult(b[j], s));
    }
    return a;
}

template <int n>
bool span(const MR<n>& w, const vector<MR<n>>& cols, int r, int& work) {
    int m = cols.size();
    if ((work -= m + 1) < 0) return true;
    int k = -1, best = m + 1;
    for (int j = 0; j < (1 << n); j++)
        if (w[j]) {
            int count = 0;
            for (auto& a : cols)
                if (a[j] && ++count >= best) break;
            if (count < best) {
                k = j;
                best = count;
                if (!count) return false;
            }
            if (r == 2) break;
        }
    if (k < 0) return true;
    if (r == 2) {
        vector<pair<uint64_t, int>> keys;
        keys.reserve(m);
        for (auto& a : cols) {
            auto b = clearrow<n>(a, w, k);
            int z = 0;
            uint64_t key = 0;
            for (int j = 0; j < (1 << n); j++)
                if (b[j]) {
                    if (!z) z = reciprocal[b[j]];
                    key = key * 0x100000001b3ULL + uint64_t(j) * field + mult(z, b[j]);
                }
            if (!z) {
                if (a[k]) return true;
                continue;
            }
            keys.emplace_back(key, mult(z, a[k]));
        }
        sort(keys.begin(), keys.end());
        for (int j = 1; j < (int)keys.size(); j++)
            if (keys[j].first == keys[j - 1].first && keys[j].second != keys[j - 1].second) return true;
        return false;
    }
    vector<MR<n>> next;
    next.reserve(m);
    for (int i = 0; i < m; i++)
        if (cols[i][k]) {
            auto t = clearrow<n>(w, cols[i], k);
            next.clear();
            for (int j = 0; j < m; j++)
                if (j > i || !cols[j][k]) next.push_back(clearrow<n>(cols[j], cols[i], k));
            if (span<n>(t, next, r - 1, work)) return true;
        }
    return false;
}

template <int n>
bool testspan(Groups<n>& g, const Real<n>& w, int limit, int budget) {
    g.contains(limit);
    if ((int)g.found.size() >= limit) return true;
    vector<MR<n>> cols;
    for (auto& s : g.found) cols.push_back(convert<n>(column<n>(s)));
    return span<n>(convert<n>(w), cols, n - 2, budget);
}

inline constexpr unsigned int count3cap = 500;
inline constexpr int count6cap = 1800;
inline constexpr int count5groups = 100, count6groups = 500;
inline constexpr int max3 = 30000, max4 = 200000;

template <int n>
struct Record {
    Real<n> a;
    int valid = 0;
};

template <int n>
bool checkreal(const Real<n>& w);

template <int n>
bool computereal(const Real<n>& w) {
    constexpr int M = 1 << (2 * n);
    Partial<n> g;
    vector<int> pool;
    for (int k = 1; k <= n; k++) {
        for (int i : order<n>.lev[k]) {
            if (checkreal<n - 1>(project<n>(w, i))) {
                g.pass[i] = 1;
                pool.push_back(i);
                if constexpr (n == 6) {
                    if ((int)pool.size() > count6cap) return true;
                }
                if constexpr (n == 5) {
                    if (pool.size() > count3cap) return true;
                }
            }
        }
        sort(pool.begin(), pool.end(), [](int a, int b) { return (a & (M - 1)) < (b & (M - 1)); });
        if (!g.extend(pool, 0, k)) return false;
        if (g.budget < 0) return true;
    }
    Groups<n> full;
    full.good = g.pass;
    return testspan<n>(full, w, n == 5 ? count5groups : count6groups, n == 5 ? max3 : max4);
}

template <int n>
bool checkreal(const Real<n>& w) {
    if constexpr (n == 4)
        return filter(w);
    else {
        unsigned h = 712;
        for (int x : w) h = (h * 1217 + x) ^ rotl(h, 11);
        static thread_local vector<Record<n>> tab(1 << 18);
        auto& a = tab[(h * 2654435769u) >> 14];
        if (a.valid && a.a == w) return a.valid == 1;
        bool ok = computereal<n>(w);
        a.a = w;
        a.valid = ok ? 1 : -1;
        return ok;
    }
}
}  // namespace real
