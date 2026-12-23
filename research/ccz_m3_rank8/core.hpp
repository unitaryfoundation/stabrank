#pragma once
#undef NDEBUG
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

using namespace std;

struct C {
    int a = 0, b = 0;
    C operator+(C w) const { return {a + w.a, b + w.b}; }
    C operator*(C w) const { return {a * w.a - b * w.b, a * w.b + b * w.a}; }
    C rot(int t) const {
        switch (t & 3) {
            case 0: return *this;
            case 1: return {-b, a};
            case 2: return {-a, -b};
            default: return {b, -a};
        }
    }
    bool operator==(const C&) const = default;
    int norm() const { return a * a + b * b; }
};

constexpr int parity(unsigned x) { return popcount(x) & 1; }

template <int n>
using Vec = array<C, (1 << n)>;

template <int n>
struct Pauli {
    static constexpr int N = 1 << n, M = N * N;
    int x, z, sign, phase;
    array<int, N / 2> left, right, ph;
    Pauli(int v) {
        x = v & (N - 1);
        z = (v >> n) & (N - 1);
        sign = v >> (2 * n);
        phase = parity(x & z) + 2 * sign;
        int pivot = x ? (x & -x) : (z & -z);
        int j = 0;
        if (!v || v == M) return;
        for (int i = 0; i < N; ++i)
            if (x ? !(i & pivot) : parity(i & z) != sign) {
                left[j] = i;
                right[j] = i ^ x;
                ph[j] = (phase + 2 * parity(z & right[j]) + 2) & 3;
                ++j;
            }
        assert(j == N / 2);
    }
    Vec<n - 1> reduce(const Vec<n>& a) const {
        Vec<n - 1> b;
        for (int j = 0; j < N / 2; ++j)
            b[j] = x ? a[left[j]] + a[right[j]].rot(ph[j]) : a[left[j]];
        return b;
    }
    int prod(const Pauli& q) const {
        int v = x ^ q.x, w = z ^ q.z;
        int r = (phase + q.phase + 2 * parity(z & q.x) - parity(v & w)) & 3;
        return (r & 1) ? -1 : v + w * N + (r / 2) * M;
    }
};

template <int n>
const vector<Pauli<n>> ops = [] {
    vector<Pauli<n>> p;
    p.reserve(2 << (2 * n));
    for (int v = 0; v < (2 << (2 * n)); ++v) p.emplace_back(v);
    return p;
}();

inline bool stabilizer2(const Vec<2>& a) {
    int s = 0, h = 0;
    for (C x : a)
        if (x != C{}) {
            if (!s) h = x.norm();
            if (x.norm() != h) return false;
            ++s;
        }
    if (s == 3) return false;
    if (s <= 1) return true;
    C y{};
    for (C x : a)
        if (x != C{}) {
            if (y == C{})
                y = x;
            else if (x != y && x != y.rot(1) && x != y.rot(2) && x != y.rot(3))
                return false;
        }
    if (s == 2) return true;
    C u = a[0] * a[3], v = a[1] * a[2];
    return u == v || u == v.rot(2);
}

template <int n>
struct Groups {
    static constexpr int M = 1 << (2 * n);
    array<unsigned char, 2 * M> good{};
    vector<int> el = {0};
    vector<int> candidates;
    vector<vector<int>> found;
    int limit = 1;
    bool search(const vector<int>& pool, int dim) {
        if (dim == n) {
            found.push_back(el);
            return (int)found.size() >= limit;
        }
        int left = (1 << (n - dim)) - 1;
        if (int(pool.size()) < left) return false;
        for (size_t i = 0; i + left <= pool.size(); ++i) {
            int p = pool[i], s = el.size();
            if ((p & (M - 1)) >= (1 << (n + dim + 1))) break;
            for (int j = 0; j < s; ++j) el.push_back(ops<n>[p].prod(ops<n>[el[j]]));
            vector<int> next;
            if (dim + 1 < n) {
                for (size_t j = i + 1; j < pool.size(); ++j) {
                    int q = pool[j];
                    if ((p & (M - 1)) == (q & (M - 1))) continue;
                    bool ok = true;
                    for (int t = s; t < 2 * s; ++t) {
                        int r = ops<n>[q].prod(ops<n>[el[t]]);
                        if (r < 0 || !good[r] || (r & (M - 1)) <= (q & (M - 1))) {
                            ok = false;
                            break;
                        }
                    }
                    if (ok) next.push_back(q);
                }
            }
            if (search(next, dim + 1)) return true;
            el.resize(s);
        }
        return false;
    }
    bool contains(int stop = 1) {
        limit = stop;
        candidates.clear();
        found.clear();
        el = {0};
        for (int i = 1; i < M; ++i)
            for (int p : {i, i + M})
                if (good[p]) candidates.push_back(p);
        search(candidates, 0);
        return !found.empty();
    }
};

inline bool two(const Vec<3>& a) {
    Groups<3> groups;
    for (int i = 1; i < 64; ++i)
        for (int p : {i, i + 64}) groups.good[p] = stabilizer2(ops<3>[p].reduce(a));
    return groups.contains();
}

struct Slot {
    Vec<3> key;
    bool pass = true;
};

inline bool cached2(const Vec<3>& a) {
    static thread_local vector<Slot> cache(1 << 19);
    unsigned h = 321;
    for (C z : a) h = (h * 113 + (z.a + 257 * z.b)) ^ rotl(h, 13);
    Slot& s = cache[(h * 2654435769u) >> 13];
    if (s.key != a) {
        s.key = a;
        s.pass = two(a);
    }
    return s.pass;
}

template <int n>
bool possible(const Vec<n>& a) {
    if constexpr (n == 3)
        return cached2(a);
    else {
        constexpr int M = 1 << (2 * n);
        Groups<n> groups;
        for (int i = 1; i < M; ++i)
            for (int p : {i, i + M}) groups.good[p] = possible<n - 1>(ops<n>[p].reduce(a));
        return groups.contains();
    }
}

inline Vec<6> aux_target(const string& s) {
    Vec<6> v;
    for (int i = 0; i < 64; ++i) {
        v[i] = {1, 0};
        for (int j = 0; j < 3; ++j)
            if (!((i >> (2 * j)) & 3)) v[i] = s[j] == 'C' ? v[i].rot(1) : C{};
    }
    return v;
}

// --- Span checking modulo 1000033 (from base/local/span.h) ---
constexpr int prime = 1000033;
inline int mul(int a, int b) { return int((long long)a * b % prime); }
inline int minusm(int a, int b) { return a >= b ? a - b : a - b + prime; }
inline int inverse(int a) {
    int b = 1;
    for (int e = prime - 2; e; e >>= 1, a = mul(a, a))
        if (e & 1) b = mul(a, b);
    return b;
}
inline int value(C x) {
    static const int root_i = []() {
        for (int r = 1; r < prime; r++)
            if (mul(r, r) == prime - 1) return r;
        abort();
    }();
    return ((long long)x.a + (long long)x.b * root_i + prime * 1024LL) % prime;
}

using Row = array<int, 32>;

template <int n>
Row reconstruct(const vector<int>& g) {
    constexpr int N = 1 << n;
    Row col{};
    for (int t = 0; t < N; ++t) {
        bool ok = true;
        for (int p : g) {
            auto& q = ops<n>[p];
            if (!q.x && parity(t & q.z) != q.sign) {
                ok = false;
                break;
            }
        }
        if (!ok) continue;
        for (int p : g) {
            auto& q = ops<n>[p];
            int v = value(C{1, 0}.rot(q.phase + 2 * parity(t & q.z)));
            assert(!col[t ^ q.x] || col[t ^ q.x] == v);
            col[t ^ q.x] = v;
        }
        for (int p : g) {
            auto& q = ops<n>[p];
            for (int j = 0; j < N; ++j) {
                int u = value(C{1, 0}.rot(q.phase + 2 * parity(j & q.z)));
                assert(mul(u, col[j]) == col[j ^ q.x]);
            }
        }
        return col;
    }
    abort();
}

inline bool sparse(int N, const Row& t, const vector<Row>& pool, int depth) {
    int best = pool.size() + 1, pos = -1;
    for (int j = 0; j < N; ++j)
        if (t[j]) {
            int cnt = 0;
            for (auto& c : pool)
                if (c[j] && ++cnt >= best) break;
            if (cnt < best) {
                best = cnt;
                pos = j;
                if (!best) return false;
            }
        }
    if (pos < 0) return true;
    if (depth == 0) return false;
    for (int i = 0; i < int(pool.size()); ++i) {
        if (!pool[i][pos]) continue;
        auto base = pool[i];
        int iv = inverse(base[pos]);
        for (int j = 0; j < N; ++j) base[j] = mul(base[j], iv);
        auto reduce = [&](Row v) {
            int scale = v[pos];
            if (scale)
                for (int j = 0; j < N; ++j) v[j] = minusm(v[j], mul(scale, base[j]));
            return v;
        };
        auto a = reduce(t);
        if (depth == 1) {
            if (all_of(a.begin(), a.begin() + N, [](int z) { return !z; })) return true;
            continue;
        }
        vector<Row> sub;
        sub.reserve(pool.size());
        for (int k = 0; k < int(pool.size()); ++k)
            if (k > i || !pool[k][pos]) sub.push_back(reduce(pool[k]));
        if (sparse(N, a, sub, depth - 1)) return true;
    }
    return false;
}

template <int n>
bool checkspan(const Vec<n>& a, const Groups<n>& g) {
    vector<Row> pool;
    Row t{};
    for (int j = 0; j < (1 << n); ++j) t[j] = value(a[j]);
    for (auto& s : g.found) pool.push_back(reconstruct<n>(s));
    return sparse(1 << n, t, pool, n - 1);
}

// --- F_9 and F_13 necessary conditions for 2-term 3-qubit spans ---
inline constexpr int pow9[9] = {1, 9, 81, 729, 6561, 59049, 531441, 4782969, 43046721};
inline constexpr int n13 = 67977560;
inline uint64_t table[(43046721 + 63) / 64];
inline uint64_t table13[(n13 + 63) / 64 + 16];
inline bool tables_ready = false;
inline bool table13_ready = false;

inline int mod9(C v) { return (v.a + 180) % 3 + 3 * ((v.b + 180) % 3); }
inline int mod13(C z) { return (z.a + 5 * z.b + 13 * 100) % 13; }

inline int project13(const int* a) {
    static constexpr int inv[] = {0, 1, 7, 9, 10, 8, 11, 2, 5, 3, 4, 6, 12};
    int k = 0;
    while (k < 8 && !a[k]) ++k;
    if (k == 8) return 0;
    int j = inv[a[k]], v = 0, m = 1;
    for (int i = k + 1; i < 8; i++) v = v * 13 + (a[i] * j) % 13;
    for (int i = 7; i > k; i--) m = m * 13 + 1;
    return v + 1 + (m - 1) / 13;
}

inline void make13(const vector<array<C, 8>>& rays) {
    if (table13_ready) return;
    vector<array<int, 8>> res;
    res.reserve(rays.size());
    for (const auto& r : rays) {
        array<int, 8> a;
        for (int j = 0; j < 8; j++) a[j] = mod13(r[j]);
        res.push_back(a);
    }
    table13[0] |= 1;
    for (int i = 0; i < 1080; i++)
        for (int j = 0; j <= i; j++)
            for (int z = 0; z < 13; z++) {
                int a[8];
                for (int k = 0; k < 8; k++) a[k] = (res[i][k] + z * res[j][k]) % 13;
                int m = project13(a);
                assert(m >= 0 && m <= n13);
                table13[m >> 6] |= 1ULL << (m & 63);
            }
    int count = 0;
    for (auto w : table13) count += popcount(w);
    assert(count > 0);
    table13_ready = true;
}

inline bool check13(const Vec<4>& w) {
    for (int bit : {8, 1, 4})
        for (int phase : {0, 1, 2, 3, 4, 5}) {
            int a[8];
            for (int i = 0; i < 8; i++) {
                int j = i + (i & -bit);
                C s = phase == 4 ? w[j] : phase == 5 ? w[j + bit] : w[j] + w[j + bit].rot(phase);
                a[i] = mod13(s);
            }
            int v = project13(a);
            if (!((table13[v >> 6] >> (v & 63)) & 1)) return false;
        }
    return true;
}

template <int n>
const array<int, (1 << (2 * n))> test_order = [] {
    constexpr int M = 1 << (2 * n);
    array<int, M> p{};
    mt19937 gen(n + 33);
    int j = 1;
    while (j < M) {
        int t = gen() % (M - 1) + 1;
        if (find(p.begin(), p.begin() + j, t) != p.begin() + j) continue;
        for (int i = 0; i < j; i++) p[i + j] = p[i] ^ t;
        j *= 2;
    }
    return p;
}();

inline const array<int, 4096> canbethree_order = [] {
    array<int, 4096> a{};
    mt19937 g(283);
    for (int m = 1; m < 4096;) {
        int v = g() % 4095 + 1;
        if (find(a.begin(), a.begin() + m, v) != a.begin() + m) continue;
        for (int j = 0; j < m; j++) a[j + m] = a[j] ^ v;
        m *= 2;
    }
    return a;
}();

inline void make(bool with13 = true) {
    (void)ops<3>;
    (void)ops<4>;
    (void)ops<5>;
    (void)ops<6>;
    (void)ops<7>;
    (void)test_order<5>;
    (void)test_order<6>;
    (void)canbethree_order;
    (void)value(C{1, 0});
    if (tables_ready && (!with13 || table13_ready)) return;
    Groups<3> g;
    g.good.fill(1);
    g.contains(2000);
    vector<array<C, 8>> rays;
    rays.reserve(1080);
    for (auto& e : g.found) {
        auto u = reconstruct<3>(e);
        array<C, 8> r{};
        for (int i = 0; i < 8; i++)
            if (u[i])
                for (int j = 0; j < 4; j++)
                    if (value(C{1}.rot(j)) == u[i]) r[i] = C{1}.rot(j);
        rays.push_back(r);
    }
    assert(rays.size() == 1080);
    if (with13) make13(rays);
    if (!tables_ready) {
        for (int i = 0; i < 1080; i++)
            for (int j = 0; j <= i; j++)
                for (int x = 1; x < 9; x++)
                    for (int y = 1; y < 9; y++) {
                        int v = 0;
                        for (int k = 0; k < 8; k++)
                            v += pow9[k] * mod9(rays[i][k] * C{x % 3, x / 3} + rays[j][k] * C{y % 3, y / 3});
                        table[v >> 6] |= 1ULL << (v & 63);
                    }
        int n = 0;
        for (auto m : table) n += popcount(m);
        assert(n == 14088001);
        tables_ready = true;
    }
}

template <int P>
bool fast4(const Vec<4>& w) {
    auto ok = [](int v) { return (table[v >> 6] >> (v & 63)) & 1; };
    for (int bit : {8, 1, 4})
        for (int phase : {0, 1, 2, 3, 4, 5}) {
            int v = 0;
            for (int i = 0; i < 8; i++) {
                int j = i + (i & -bit);
                C s = phase == 4 ? w[j] : phase == 5 ? w[j + bit] : w[j] + w[j + bit].rot(phase);
                v += mod9(s) * pow9[i];
            }
            if (!ok(v)) return false;
        }
    if constexpr (P == 2)
        return check13(w);
    else
        return true;
}

template <int n>
struct CacheEntry {
    Vec<n> v;
    int valid = 0;
};

template <int n>
struct Partial {
    static constexpr int M = 1 << (2 * n), N = 1 << n;
    array<unsigned char, 2 * M> pass{};
    int el[N] = {0};
    int budget = 30000;
    bool extend(const vector<int>& pool, int d, int k) {
        if (!k) return true;
        if (--budget < 0) return true;
        int left = (1 << k) - 1;
        for (int i = 0; i + left <= int(pool.size()); ++i) {
            if (k == 1) return true;
            int a = pool[i];
            int m = 1 << d;
            for (int j = 0; j < m; j++) el[j + m] = ops<n>[a].prod(ops<n>[el[j]]);
            vector<int> sub;
            for (int j = i + 1; j < int(pool.size()); ++j) {
                int b = pool[j];
                bool valid = true;
                for (int l = m; l < 2 * m; l++) {
                    int c = ops<n>[b].prod(ops<n>[el[l]]);
                    if (c < 0 || !pass[c] || (c & (M - 1)) <= (b & (M - 1))) {
                        valid = false;
                        break;
                    }
                }
                if (valid) sub.push_back(b);
            }
            if (extend(sub, d + 1, k - 1)) return true;
        }
        return false;
    }
};

template <int n, int P>
bool test_rank(const Vec<n>& w);

template <int n, int P>
bool check(const Vec<n>& w) {
    if constexpr (n == 4)
        return fast4<P>(w);
    else {
        unsigned hash = 123;
        for (auto z : w) hash = (hash * 1217 + z.a + 257 * z.b) ^ rotl(hash, 11);
        static constexpr int bits = (n == 4 ? 20 : n == 5 ? 19 : 16);
        static thread_local vector<CacheEntry<n>> tab(1 << bits);
        auto& e = tab[(hash * 2654435769u) >> (32 - bits)];
        if (e.valid && e.v == w) return e.valid == 1;
        bool ok = test_rank<n, P>(w);
        e.v = w;
        e.valid = ok ? 1 : -1;
        return ok;
    }
}

template <int n, int P>
bool test_rank(const Vec<n>& w) {
    constexpr int N = 1 << n, M = N * N;
    Partial<n> g;
    vector<int> pool;
    const auto& ord = test_order<n>;
    for (int k = 1; k <= n; k++) {
        for (int j = (k == 1 ? 1 : N << (k - 1)); j < (N << k); j++)
            for (int i : {ord[j], ord[j] + M}) {
                if (check<n - 1, P>(ops<n>[i].reduce(w))) {
                    g.pass[i] = 1;
                    pool.push_back(i);
                    if constexpr (n == 6) {
                        if (pool.size() > (P == 0 ? 150u : P == 1 ? 240u : 500u)) return true;
                    }
                    if constexpr (n == 5) {
                        if (pool.size() > (P == 0 ? 26u : P == 1 ? 700u : 300u)) return true;
                    }
                }
            }
        sort(pool.begin(), pool.end(), [](int a, int b) { return (a & (M - 1)) < (b & (M - 1)); });
        if (!g.extend(pool, 0, k)) return false;
        if (g.budget < 0 || pool.size() > 3000) return true;
    }
    return true;
}

inline bool check6_profile(const Vec<6>& w, int prof) {
    if (prof == 0) return check<6, 0>(w);
    if (prof == 1) return check<6, 1>(w);
    assert(prof == 2);
    return check<6, 2>(w);
}

inline bool atmosttwo(const Vec<5>& t) {
    for (int p : {1, 1025, 32, 1056, 33, 1057, 2, 1026})
        if (!fast4<2>(ops<5>[p].reduce(t))) return false;
    return true;
}

inline bool canbethree(const Vec<6>& t) {
    Partial<6> group;
    vector<int> pool;
    for (int k = 1; k <= 6; k++) {
        for (int l = k == 1 ? 1 : 64 << (k - 1); l < (64 << k); l++)
            for (int i : {canbethree_order[l], canbethree_order[l] + 4096}) {
                if (atmosttwo(ops<6>[i].reduce(t))) {
                    group.pass[i] = 1;
                    pool.push_back(i);
                    if (pool.size() > 500) return true;
                }
            }
        sort(pool.begin(), pool.end(), [](int a, int b) { return (a & 4095) < (b & 4095); });
        if (!group.extend(pool, 0, k)) return false;
    }
    return true;
}

template <int n>
Vec<n - 1> measure(const Vec<n>& w, int x, int z, int sign) {
    return Pauli<n>(x + (z << n) + (sign << (2 * n))).reduce(w);
}

inline Vec<9> cube() {
    Vec<9> f;
    for (int i = 0; i < 512; i++) f[i] = {((!(i & 7)) ^ (!(i & 56)) ^ (!(i & 448))) ? -1 : 1, 0};
    return f;
}

// --- Target symmetries & orbit flattening (from action.h) ---
struct Orbit {
    unsigned char h[3], m[3][64];
};
inline int roots[32768];
inline vector<Orbit> maps;

inline int uf_root(int i) { return i == roots[i] ? i : (roots[i] = uf_root(roots[i])); }
inline int orbit_root(int i) { return roots[i]; }

inline int signedlabel(int x, int z, int s) {
    int i = 0;
    for (int j : {0, 3, 6}) i += parity(((x & z) >> j) & 7);
    return (s ^ (i >> 1));
}

inline int transform(int t, const Orbit& g, int u, int v) {
    int x = (t & 127) << 2, z = ((t >> 7) & 127) << 2;
    z += parity((x & u) ^ (z & 73)) + 2 * parity((x & v) ^ (z & 146));
    int p[3];
    for (int j = 0; j < 3; j++) p[j] = ((x >> (3 * j)) & 7) + 8 * ((z >> (3 * j)) & 7);
    int a = 0, b = 0, s = signedlabel(x, z, t >> 14);
    for (int j = 0; j < 3; j++) {
        int y = g.m[j][p[g.h[j]]];
        a |= (y & 7) << (3 * j);
        b |= ((y >> 3) & 7) << (3 * j);
        s ^= y >> 6;
    }
    s = signedlabel(a, b, s);
    auto fix = [&](int r, int d) {
        int m = d & 511;
        int k = parity(a & b) + parity(r & m) + 2 * parity(b & r) - parity((a ^ r) & (b ^ m));
        assert(!(k & 1));
        s ^= ((d >> 9) ^ 1 ^ ((k & 3) >> 1));
        a ^= r;
        b ^= m;
    };
    if (a & 1) fix(73, u);
    if (a & 2) fix(146, v);
    assert(!(a & 3));
    return (a >> 2) + ((b >> 2) << 7) + (s << 14);
}

inline void verify_symmetry_maps(int u, int v) {
    constexpr int D = 128, M = 16384;
    auto cubic = [](int t) { return (!(t & 7)) ^ (!(t & 56)) ^ (!(t & 448)); };
    int flip[2] = {73, 146};
    int co[2] = {u, v};
    auto result = measure<8>(measure<9>(cube(), 73, u & 511, u >> 9), 73, (v & 511) >> 1, v >> 9);
    int decoded[512], rel[512];
    array<C, D> direct{};
    for (int j = 0; j < D; j++)
        for (int b = 0; b < 4; b++) {
            int t = j * 4, ph = 0;
            for (int d = 0; d < 2; d++)
                if ((b >> d) & 1) {
                    ph += parity(flip[d] & co[d]) + 2 * ((co[d] >> 9) ^ 1 ^ parity(t & co[d]));
                    t ^= flip[d];
                }
            assert((t & 3) == b);
            decoded[t] = j;
            rel[t] = ph & 3;
            direct[j] = direct[j] + C{1, 0}.rot(2 * cubic(t) - ph);
        }
    assert(direct == result);

    for (const auto& g : maps) {
        int perm[3][8];
        assert((1 << g.h[0]) + (1 << g.h[1]) + (1 << g.h[2]) == 7);
        for (int k = 0; k < 3; k++) {
            fill_n(perm[k], 8, -1);
            for (int y = 0; y < 8; y++) {
                int x = 0;
                for (int d = 0; d < 3; d++) {
                    int q = g.m[k][8 << d];
                    assert(!(q & 7));
                    x |= ((q >> 6) ^ parity(y & (q >> 3))) << d;
                }
                assert(perm[k][x] == -1);
                perm[k][x] = y;
            }
            for (int p = 0; p < 64; p++) {
                int q = g.m[k][p];
                for (int x = 0; x < 8; x++) {
                    int y = perm[k][x], a = x ^ (p & 7), b = y ^ (q & 7);
                    assert(perm[k][a] == b);
                    int phase1 = parity(p & (p >> 3) & 7) + 2 * (parity(x & (p >> 3)) ^ (!a) ^ (!b));
                    int phase2 = parity(q & (q >> 3) & 7) + 2 * (parity(y & (q >> 3)) ^ (!x) ^ (!y) ^ (q >> 6));
                    assert(phase1 == phase2);
                }
            }
        }
        int to[D], pow[D];
        bool used[D]{};
        for (int r = 0; r < 4; r++)
            for (int x = r; x < 512; x += 4) {
                int y = 0;
                for (int k = 0; k < 3; k++) y |= perm[k][(x >> (3 * g.h[k])) & 7] << (3 * k);
                int j = decoded[x], p = (rel[x] + 2 * (cubic(x) ^ cubic(y)) - rel[y]) & 3;
                if (!(x & 3)) {
                    to[j] = decoded[y];
                    pow[j] = p;
                    assert(!used[to[j]]);
                    used[to[j]] = true;
                } else {
                    assert(to[j] == decoded[y] && pow[j] == p);
                }
            }
        // Verify the induced decoded unitary fixes the target vector w.
        for (int j = 0; j < D; j++) assert(result[j].rot(pow[j]) == result[to[j]]);
        int basis[14];
        for (int r = 0; r < 14; r++) {
            int p = 1 << r;
            int q = basis[r] = transform(p, g, u, v);
            assert(q >= 0 && q < 2 * M);
            for (int x = 0; x < D; x++) {
                int y = to[x], a = x ^ (p & 127), b = y ^ (q & 127);
                assert(to[a] == b);
                int phase1 = pow[a] + 2 * parity(x & (p >> 7));
                int phase2 = pow[x] + parity(q & (q >> 7) & 127) + 2 * (parity(y & (q >> 7)) ^ (q >> 14));
                assert(((phase1 - phase2) & 3) == 0);
            }
        }
        int lab[M]{}, exp[M]{};
        for (int t = 1; t < M; t++) {
            int k = bit_width(unsigned(t)) - 1;
            int p = t ^ (1 << k), b = basis[k];
            lab[t] = lab[p] ^ (b & (M - 1));
            exp[t] = (exp[p] + parity(b & (b >> 7) & 127) + 2 * ((b >> 14) ^ parity((lab[p] >> 7) & b))) & 3;
            int val = (exp[t] + parity((t >> 7) & t) - parity((lab[t] >> 7) & lab[t])) & 3;
            assert(!(val & 1));
            int q = lab[t] + (val >> 1) * M;
            assert(transform(t, g, u, v) == q);
            assert(transform(t + M, g, u, v) == (q ^ M));
        }
    }
}

inline void makeorbits(int u, int v, bool verify = true) {
    iota(roots, roots + 32768, 0);
    maps.clear();
    ifstream in("sym_" + to_string(u) + "_" + to_string(v) + ".bin", ios::binary);
    assert(in);
    Orbit o;
    while (in.read((char*)&o, sizeof(o))) maps.push_back(o);
    assert(!maps.empty() && in.eof());
    if (verify) verify_symmetry_maps(u, v);
    for (int t = 1; t < 32768; t++) {
        if (!(t % 16384) || uf_root(t) != t) continue;
        for (const auto& g : maps) {
            int out = transform(t, g, u, v);
            assert(out % 16384 && out >= t);
            roots[uf_root(out)] = t;
        }
    }
    for (int t = 0; t < 32768; t++) roots[t] = uf_root(t);
}

// --- Five-term sparse span check mod 65537 (from match.h + allsets.h) ---
namespace findspan {
constexpr int p = 65537;
inline int inv[p];
inline bool inv_ready = false;
using V = array<int, 128>;
inline int sub(int x, int y) { return x < y ? x + p - y : x - y; }
inline int prod(int x, int y) { return int((uint64_t)x * y % p); }
inline int unit(int t) { return array<int, 4>{1, 256, p - 1, p - 256}[t & 3]; }

inline void init_inv() {
    if (inv_ready) return;
    inv[1] = 1;
    for (int i = 2; i < p; i++) inv[i] = p - prod(p / i, inv[p % i]);
    for (int i = 1; i < p; i++) assert(prod(i, inv[i]) == 1);
    inv_ready = true;
}

inline V ray(const vector<int>& g) {
    V a{};
    for (int i = 0; i < 128; i++) {
        bool ok = true;
        for (auto s : g) {
            auto& q = ops<7>[s];
            if (!q.x && q.sign != parity(q.z & i)) {
                ok = false;
                break;
            }
        }
        if (!ok) continue;
        for (auto s : g) {
            auto& q = ops<7>[s];
            a[i ^ q.x] = unit(q.phase + 2 * parity(q.z & i));
        }
        for (auto s : g) {
            auto& q = ops<7>[s];
            for (int j = 0; j < 128; j++)
                assert(a[j ^ q.x] == prod(a[j], unit(q.phase + 2 * parity(q.z & j))));
        }
        return a;
    }
    abort();
}

inline void normalize(V& a, int k) {
    int m = inv[a[k]];
    for (int& v : a) v = prod(v, m);
}
inline void eliminate(V& a, const V& basis, int k) {
    int c = a[k];
    if (c)
        for (int i = 0; i < 128; i++) a[i] = sub(a[i], prod(c, basis[i]));
}

constexpr int length = 16;
using Block = array<int, length>;
inline void normblock(Block& a, int k) {
    int m = inv[a[k]];
    for (int& v : a) v = prod(v, m);
}
inline void clearblock(Block& a, const Block& basis, int k) {
    int c = a[k];
    if (c)
        for (int i = 0; i < length; i++) a[i] = sub(a[i], prod(c, basis[i]));
}

inline uint64_t visits[6] = {};
inline int ids[6][5000], pick[6];
inline vector<array<int, 5>> matches;
inline vector<vector<unsigned char>> clash;

inline void reset() {
    fill_n(visits, 6, 0);
    matches.clear();
    clash.clear();
}

inline bool incompatible(int a, int b) { return !clash.empty() && clash[a][b]; }

inline void pairtest(const Groups<7>& g, int id) {
    ifstream src("lower" + to_string(id) + ".bits");
    string s;
    src >> s;
    assert(s.size() == 32768);
    int n = g.found.size();
    clash.assign(n, vector<unsigned char>(n, 0));
    vector<vector<int>> seen(32768);
    for (int i = 0; i < n; i++)
        for (int label : g.found[i])
            if (label && s[label] == '0') {
                for (int j : seen[label])
                    if (!clash[i][j]) clash[i][j] = clash[j][i] = 1;
                seen[label].push_back(i);
            }
}

inline bool search(Block t, const vector<Block>& pool, int remaining) {
    visits[remaining]++;
    int pos = -1, best = int(pool.size()) + 1;
    for (int i = 0; i < length; i++)
        if (t[i]) {
            int c = 0;
            for (auto& v : pool)
                if (v[i] && ++c >= best) break;
            if (c < best) {
                pos = i;
                best = c;
            }
            if (!c) return false;
            if (remaining == 2) break;
        }
    assert(pos >= 0);
    if (remaining == 2) {
        normblock(t, pos);
        vector<tuple<uint64_t, int, int>> keys;
        int ix = -1;
        keys.reserve(pool.size());
        for (auto& w : pool) {
            ix++;
            uint64_t key = 0;
            int z = 0;
            for (int j = 0; j < length; j++) {
                int h = sub(w[j], prod(w[pos], t[j]));
                if (h && !z) z = inv[h];
                if (h) key = key * 0x100000001b3ULL + uint64_t(j) * p + prod(z, h);
            }
            if (!z) {
                assert(!w[pos]);
                continue;
            }
            keys.emplace_back(key, prod(z, w[pos]), ids[2][ix]);
        }
        sort(keys.begin(), keys.end());
        for (size_t j = 1; j < keys.size(); j++)
            for (int i = int(j) - 1; i >= 0 && get<0>(keys[i]) == get<0>(keys[j]); i--)
                if (get<1>(keys[i]) != get<1>(keys[j])) {
                    array<int, 5> key = {pick[5], pick[4], pick[3], get<2>(keys[i]), get<2>(keys[j])};
                    sort(key.begin(), key.end());
                    matches.push_back(key);
                }
        return false;
    }
    vector<Block> next;
    next.reserve(pool.size());
    for (int i = 0; i < int(pool.size()); i++) {
        if (!pool[i][pos]) continue;
        pick[remaining] = ids[remaining][i];
        Block a = pool[i];
        normblock(a, pos);
        Block b = t;
        clearblock(b, a, pos);
        next.clear();
        for (int j = 0; j < int(pool.size()); j++)
            if ((j > i || !pool[j][pos]) && !incompatible(ids[remaining][i], ids[remaining][j])) {
                ids[remaining - 1][next.size()] = ids[remaining][j];
                next.push_back(pool[j]);
                clearblock(next.back(), a, pos);
            }
        if (search(b, next, remaining - 1)) return true;
    }
    return false;
}

inline int size_of(const V& v) {
    return count_if(v.begin(), v.end(), [](int a) { return a != 0; });
}

inline bool smallspan(const Vec<7>& w, const Groups<7>& g, int u, int v, ostream& out) {
    init_inv();
    fill_n(visits, 6, 0);
    matches.clear();
    V t{};
    for (int j = 0; j < 128; j++) t[j] = (p + w[j].a + 256 * w[j].b) % p;
    vector<V> rays;
    map<vector<int>, int> codes;
    vector<int> sizes;
    for (auto s : g.found) {
        sort(s.begin(), s.end());
        codes[s] = rays.size();
        rays.push_back(ray(s));
        sizes.push_back(size_of(rays.back()));
    }
    vector<bool> seen(rays.size());
    for (int j = 0; j < (int)rays.size(); j++) {
        if (seen[j] || sizes[j] * 5 < size_of(t)) continue;
        for (auto& sym : maps) {
            auto key = g.found[j];
            for (int& x : key) x = transform(x, sym, u, v);
            sort(key.begin(), key.end());
            assert(codes.count(key));
            int r = codes.at(key);
            assert(sizes[r] == sizes[j]);
            seen[r] = true;
        }
        auto s = rays[j];
        int pivot = 0;
        while (!s[pivot]) pivot++;
        normalize(s, pivot);
        V a = t;
        eliminate(a, s, pivot);
        vector<V> b;
        for (int i = 0; i < (int)rays.size(); i++)
            if (i != j && sizes[i] <= sizes[j] && !incompatible(i, j)) {
                ids[4][b.size()] = i;
                b.push_back(rays[i]);
                eliminate(b.back(), s, pivot);
            }
        array<V, length> proj{};
        vector<pair<int, int>> pos;
        for (int k = 0; k < 128; k++)
            if (a[k]) {
                int cnt = 0;
                for (auto& z : b) cnt += (z[k] != 0);
                pos.push_back({cnt, k});
            }
        sort(pos.begin(), pos.end());
        mt19937 rnd(912 + j);
        int num = min(6, int(pos.size()));
        for (int i = 0; i < num; i++) proj[i][pos[i].second] = 1;
        for (int i = num; i < length; i++)
            for (int& z : proj[i]) z = rnd() % p;
        auto project = [&](const V& vec) {
            Block x{};
            for (int i = 0; i < length; i++) {
                uint64_t val = 0;
                for (int k = 0; k < 128; k++) val += uint64_t(vec[k]) * proj[i][k];
                x[i] = val % p;
            }
            return x;
        };
        vector<Block> pool;
        pool.reserve(b.size());
        for (auto& r : b) pool.push_back(project(r));
        pick[5] = j;
        search(project(a), pool, 4);
    }
    set<array<int, 5>> classes, all;
    for (auto m : matches) {
        auto least = m;
        for (auto& sym : maps) {
            array<int, 5> key;
            for (int z = 0; z < 5; z++) {
                auto q = g.found[m[z]];
                for (int& x : q) x = transform(x, sym, u, v);
                sort(q.begin(), q.end());
                key[z] = codes.at(q);
            }
            sort(key.begin(), key.end());
            all.insert(key);
            least = min(least, key);
        }
        classes.insert(least);
    }
    out << "Matches " << matches.size() << " sets " << all.size() << " orbits " << classes.size() << "\n";
    for (auto m : classes) {
        out << "Representative\n";
        for (int i : m) {
            out << "index " << i << " ray ";
            for (auto h : rays[i]) out << (h == 1 ? '+' : h == 0 ? '.' : h == p - 1 ? '-' : '?');
            out << "\n";
        }
    }
    return !matches.empty();
}
}  // namespace findspan
