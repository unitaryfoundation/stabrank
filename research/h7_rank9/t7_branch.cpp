// Exact quotient and lift kernels. The caller supplies int64 arrays in C order.
// Return a count, or a negative status. Never silently truncate output.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <set>
#include <vector>
using namespace std;
using Z = int64_t;
constexpr Z p = 998244353;
using V = array<Z, 8>;

Z inv(Z a) {
    Z b = 1;
    for (int i = p - 2; i; i >>= 1, a = a * a % p)
        if (i & 1)
            b = b * a % p;
    return b;
}

int lead(const V &a) {
    for (int i = 0; i < 8; i++)
        if (a[i])
            return i;
    return 8;
}

V reduce_by(V a, const V &b, int j) {
    Z x = a[j];
    if (x)
        for (int i = j; i < 8; i++)
            a[i] = (a[i] + (p - x) * b[i]) % p;
    return a;
}

V norm(V a) {
    int j = lead(a);
    if (j < 8) {
        Z x = inv(a[j]);
        for (auto &e : a)
            e = e * x % p;
    }
    return a;
}

struct Space {
    array<V, 8> rows{};
    bool add(V a) {
        for (int j = 0; j < 8; j++)
            if (a[j]) {
                if (!rows[j][j]) {
                    rows[j] = norm(a);
                    return true;
                }
                a = reduce_by(a, rows[j], j);
            }
        return false;
    }
    V proj(V a) const {
        for (int j = 0; j < 8; j++)
            if (rows[j][j])
                a = reduce_by(a, rows[j], j);
        return a;
    }
};

constexpr int N = 1080;
using Ids = array<Z, 4>;
// Return -1 for a degenerate target, -2/-3 if fewer than four rays
// already suffice, -4 if the caller needs to enlarge the output buffer.
extern "C" int bases(const V *d, const V *t, Ids *output, int cap) {
    Space w;
    if (!w.add(t[0]) || !w.add(t[1]))
        return -1;
    vector<V> q(N);
    vector<int> zero;
    vector<int> order(N);
    iota(order.begin(), order.end(), 0);
    for (int i = 0; i < N; i++) {
        q[i] = norm(w.proj(d[i]));
        if (lead(q[i]) == 8)
            zero.push_back(i);
    }
    sort(order.begin(), order.end(), [&](int a, int b) { return q[a] < q[b]; });
    for (int i = 0; i < N;) {
        int j = i + 1;
        while (j < N && q[order[i]] == q[order[j]])
            j++;
        Space a;
        int r = 0;
        for (int x : zero)
            r += a.add(d[x]);
        if (r >= 2)
            return -2;
        for (int k = i; k < j; k++)
            r += a.add(d[order[k]]);
        if (r >= 3)
            return -3;
        i = j;
    }
    // Anchor on the least index with nonzero quotient image. Normalize
    // all nonzero residuals by one inversion and prefix/suffix products.
    int count = 0;
    vector<V> r(N);
    vector<Z> scales(N);
    for (int a = 0; a < N; a++) {
        int j = lead(q[a]);
        if (j == 8)
            continue;
        vector<int> common = zero;
        order.clear();
        Z acc = 1;
        for (int b = 0; b < N; b++)
            if (lead(q[b]) < 8) {
                r[b] = reduce_by(q[b], q[a], j);
                int k = lead(r[b]);
                if (k == 8) {
                    if (b >= a)
                        common.push_back(b);
                } else if (b > a) {
                    order.push_back(b);
                    scales[b] = acc;
                    acc = acc * r[b][k] % p;
                }
            }
        Z suffix = inv(acc);
        for (auto it = order.rbegin(); it != order.rend(); it++) {
            int b = *it;
            Z m = scales[b] * suffix % p;
            suffix = suffix * r[b][lead(r[b])] % p;
            for (auto &e : r[b])
                e = e * m % p;
        }
        sort(order.begin(), order.end(), [&](int i, int k) { return r[i] < r[k]; });
        for (int i = 0; i < int(order.size());) {
            int k = i + 1;
            while (k < int(order.size()) && r[order[k]] == r[order[i]])
                k++;
            if (k - i + int(common.size()) >= 4) {
                vector<int> g = common;
                g.insert(g.end(), order.begin() + i, order.begin() + k);
                g.erase(find(g.begin(), g.end(), a));
                for (int l = 0; l < int(g.size()); l++)
                    for (int m = 0; m < l; m++)
                        for (int n = 0; n < m; n++) {
                            Ids s = {a, g[l], g[m], g[n]};
                            Space u;
                            if (!all_of(s.begin(), s.end(), [&](int x) { return u.add(d[x]); }))
                                continue;
                            if (count == cap)
                                return -4;
                            sort(s.begin(), s.end());
                            output[count++] = s;
                        }
            }
            i = k;
        }
    }
    return count;
}

using Ray = array<Z, 16>;
using Five = array<Z, 5>;
struct Basis {
    array<Ray, 16> table{};
    Ray project(Ray v) const {
        for (int j = 0; j < 16; j++)
            if (v[j] && table[j][j]) {
                Z x = p - v[j];
                for (int k = j; k < 16; k++)
                    v[k] = (v[k] + x * table[j][k]) % p;
            }
        return v;
    }
    bool add(Ray v) {
        v = project(v);
        for (int j = 0; j < 16; j++)
            if (v[j]) {
                Z u = inv(v[j]);
                for (int k = j; k < 16; k++)
                    v[k] = v[k] * u % p;
                table[j] = v;
                return true;
            }
        return false;
    }
};

// Two independent images modulo the target determine a four-space.
// Remaining images must be zero or lie on one common projective point.
extern "C" int direct(const Ray *d, const Ray *t, int n, const Z *anchors, int na, Five *out,
                      int cap, Z *trials) {
    Basis u;
    if (!u.add(t[0]) || !u.add(t[1]))
        return -1;
    int count = 0;
    vector<Ray> q(n);
    vector<Z> group;
    for (int it = 0; it < na; it++)
        for (int b = 0; b < n; b++) {
            int a = anchors[it];
            auto w = u;
            if (!w.add(d[a]) || !w.add(d[b]))
                continue;
            (*trials)++;
            vector<int> order;
            vector<Z> common;
            Basis first;
            first.add(d[a]);
            first.add(d[b]);
            for (int j = 0; j < n; j++) {
                auto v = w.project(d[j]);
                int k = 0;
                while (k < 16 && !v[k])
                    k++;
                if (k == 16) {
                    if (first.project(d[j]) != Ray{})
                        common.push_back(j);
                } else {
                    Z z = inv(v[k]);
                    for (auto &x : v)
                        x = x * z % p;
                    q[j] = v;
                    order.push_back(j);
                }
            }
            sort(order.begin(), order.end(), [&](int i, int j) { return q[i] < q[j]; });
            for (int i = 0; i < int(order.size());) {
                int j = i + 1;
                while (j < int(order.size()) && q[order[j]] == q[order[i]])
                    j++;
                if (j - i + int(common.size()) >= 3) {
                    group = common;
                    group.insert(group.end(), order.begin() + i, order.begin() + j);
                    for (int x = 0; x < int(group.size()); x++) {
                        auto s = first;
                        if (!s.add(d[group[x]]))
                            continue;
                        for (int y = x + 1; y < int(group.size()); y++) {
                            auto r = s;
                            if (!r.add(d[group[y]]))
                                continue;
                            for (int z = y + 1; z < int(group.size()); z++) {
                                if (r.project(d[group[z]]) == Ray{})
                                    continue;
                                if (count == cap)
                                    return -4;
                                Five ids = {a, b, group[x], group[y], group[z]};
                                sort(ids.begin(), ids.end());
                                out[count++] = ids;
                            }
                        }
                    }
                }
                i = j;
            }
        }
    return count;
}

// Lift five visible atoms through the remaining Pauli slice.
namespace lifting {
constexpr Z imag_unit = 911660635;
constexpr int choices = 65;
struct Pair {
    Z x, y;
};
using Row = array<Pair, 16>;
using Result = array<Z, 6>;
static_assert(sizeof(Row) == 32 * sizeof(Z) && sizeof(Result) == 6 * sizeof(Z));
static_assert(sizeof(V) == 8 * sizeof(Z) && sizeof(Ray) == 16 * sizeof(Z));
static_assert(sizeof(Ids) == 4 * sizeof(Z) && sizeof(Five) == 5 * sizeof(Z));
Pair plus2(Pair a, Pair b) { return {(a.x + b.x) % p, (a.y + b.y) % p}; }
Pair minus2(Pair a, Pair b) { return {(a.x + p - b.x) % p, (a.y + p - b.y) % p}; }
Pair rotate(Pair a) { return {a.x * imag_unit % p, a.y * imag_unit % p}; }
bool same(Pair a, Pair b) { return a.x == b.x && a.y == b.y; }
bool zero(Pair a) { return !(a.x | a.y); }
using Flags = array<Pair, 6>;
Flags flags(Pair a, Pair b) {
    Pair c = rotate(a);
    return {a, b, minus2(b, a), plus2(b, a), minus2(b, c), plus2(b, c)};
}
int bucket(Pair key) {
    uint64_t t =
        uint64_t(key.x) * 0x9e3779b97f4a7c15ULL + uint64_t(key.y) * 0xd6e8feb86659fd93ULL;
    return int(t >> 51);
}

struct Entry {
    Pair key;
    int next;
};
struct Table {
    array<int, 8192> head;
    array<Entry, choices * choices> entries;
    Table() { head.fill(-1); }
    void insert(Pair key, int i) {
        int &h = head[bucket(key)];
        entries[i] = {key, h};
        h = i;
    }
};

Z encode(const Row &left, const Row &right) {
    Pair u{}, v{};
    Z bits = 0;
    for (int j = 0; j < 16; j++) {
        Pair d = minus2(right[j], left[j]);
        if (zero(d))
            continue;
        if (zero(u)) {
            u = d;
            v = rotate(d);
        }
        Z code = 0;
        if (same(d, u))
            code = 1;
        else if (same(d, v))
            code = 2;
        else if (zero(plus2(d, u)))
            code = 3;
        else if (zero(plus2(d, v)))
            code = 4;
        else
            return 0;
        bits |= code << (3 * j);
    }
    return bits;
}

// Independent calibration join: both hidden residual components must
// have the same fourth-root ratio on sites 0,1 (allow a zero coordinate).
extern "C" int lift(const Row *parts, const Row *hidden, int size, Result *out, int cap,
                    Z *stats) {
    if (size < 1 || size > choices)
        return -1;
    vector<Table> maps(6);
    vector<Row> left(size * size);
    for (int i = 0; i < size * size; i++) {
        for (int j = 0; j < 16; j++)
            left[i][j] = plus2(parts[i / size][j], parts[size + i % size][j]);
        auto f = flags(left[i][0], left[i][1]);
        for (int k = 0; k < 6; k++)
            maps[k].insert(f[k], i);
    }
    int count = 0;
    for (int a = 0; a < size; a++)
        for (int b = 0; b < size; b++) {
            Row partial;
            for (int j = 0; j < 16; j++)
                partial[j] =
                    minus2((*hidden)[j], plus2(parts[2 * size + a][j], parts[3 * size + b][j]));
            for (int c = 0; c < size; c++) {
                Row right;
                for (int j = 0; j < 16; j++)
                    right[j] = minus2(partial[j], parts[4 * size + c][j]);
                auto f = flags(right[0], right[1]);
                for (int k = 0; k < 6; k++) {
                    auto &m = maps[k];
                    for (int i = m.head[bucket(f[k])]; i >= 0; i = m.entries[i].next) {
                        if (!same(m.entries[i].key, f[k]))
                            continue;
                        if (k && same(left[i][0], right[0]))
                            continue;
                        (*stats)++;
                        Z bits = encode(left[i], right);
                        if (!bits)
                            continue;
                        if (count == cap)
                            return -2;
                        out[count++] = {i / size, i % size, a, b, c, bits};
                    }
                }
            }
        }
    return count;
}
} // namespace lifting

namespace lifting {
using Key = array<unsigned char, 16>;
int hash_key(const Key &key) {
    uint64_t a, b;
    memcpy(&a, key.data(), 8);
    memcpy(&b, key.data() + 8, 8);
    return int((a * 0x9e3779b97f4a7c15ULL + b * 0xd6e8feb86659fd93ULL) >> 51);
}
Key addmod(Key a, const Key &b, int prime) {
    for (int i = 0; i < 16; i++) {
        int x = a[i] + b[i];
        a[i] = x >= prime ? x - prime : x;
    }
    return a;
}
Key submod(Key a, const Key &b, int prime) {
    for (int i = 0; i < 16; i++) {
        int x = a[i] - b[i];
        a[i] = x < 0 ? x + prime : x;
    }
    return a;
}
Key direction(const Row &src, int slope, int prime) {
    Key key;
    for (int j = 0; j < 16; j++) {
        const auto &r = src[j];
        key[j] = slope == prime ? r.y : (r.x + slope * r.y) % prime;
    }
    return key;
}

// A valid residual has rank <= 1 even in the small field. Join the
// first two choices to the last three on each annihilating direction.
// Verify all hits over F_p. Several directions may give the same hit.
extern "C" int sieve(const Row *parts, const Row *hidden, int size, Result *out, int cap,
                     Z *stats, const Row *small, const Row *sh, int prime) {
    if (size < 1 || size > choices || prime > 61 || prime < 5)
        return -1;
    set<Result> good;
    vector<Key> terms(5 * size), keys(size * size);
    vector<int> links(size * size);
    for (int slope = 0; slope <= prime; slope++) {
        array<int, 8192> heads;
        heads.fill(-1);
        for (int i = 0; i < 5 * size; i++)
            terms[i] = direction(small[i], slope, prime);
        Key target = direction(*sh, slope, prime);
        for (int i = 0; i < size * size; i++) {
            keys[i] = addmod(terms[i / size], terms[size + i % size], prime);
            auto &head = heads[hash_key(keys[i])];
            links[i] = head;
            head = i;
        }
        for (int a = 0; a < size; a++)
            for (int b = 0; b < size; b++) {
                auto pair = submod(submod(target, terms[2 * size + a], prime),
                                   terms[3 * size + b], prime);
                for (int c = 0; c < size; c++) {
                    Key key = submod(pair, terms[4 * size + c], prime);
                    for (int i = heads[hash_key(key)]; i >= 0; i = links[i]) {
                        if (keys[i] != key)
                            continue;
                        (*stats)++;
                        Row left, right;
                        for (int j = 0; j < 16; j++) {
                            left[j] = plus2(parts[i / size][j], parts[size + i % size][j]);
                            right[j] = minus2((*hidden)[j], plus2(plus2(parts[2 * size + a][j],
                                                                        parts[3 * size + b][j]),
                                                                  parts[4 * size + c][j]));
                        }
                        Z bits = encode(left, right);
                        if (bits)
                            good.insert({i / size, i % size, a, b, c, bits});
                        if (int(good.size()) > cap)
                            return -2;
                    }
                }
            }
    }
    copy(good.begin(), good.end(), out);
    return good.size();
}
} // namespace lifting

// Plane mass on a seven-site support through zero. The caller supplies
// the linear phase modulo 2, reduced by local C operations on the support.
namespace mass {
using Scores = array<int, 128>;
int weight(int x) { return __builtin_popcount(x); }
int parity(int x) { return weight(x) & 1; }

void walsh(Scores &a, int n) {
    for (int w = 1; w < n; w *= 2)
        for (int i = 0; i < n; i += 2 * w)
            for (int j = i; j < i + w; j++) {
                int t = a[j];
                a[j] += a[j + w];
                a[j + w] = t - a[j + w];
            }
}

void count_pairs(const Z *space, const Scores &phase, int h, int m, Z score, Z *bounds) {
    int edges = 0;
    int degree[7] = {};
    // A Pauli carrying x interchanges inputs t and t xor u on the chart.
    for (int u = 1; u < m; u++) {
        int x = space[u];
        if (weight(x) != 2)
            continue;
        for (int z = x;; z = (z - 1) & x) {
            bool ok = true;
            for (int t = 0; t < m; t++) {
                int e = phase[t] + weight(z) + 2 * parity(space[t] & z) - phase[t ^ u] -
                        2 * parity(h & u);
                if (e % 4) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                edges++;
                for (int i = 0; i < 7; i++)
                    degree[i] += (x >> i) & 1;
            }
            if (!z)
                break;
        }
    }
    if (!edges)
        bounds[1] = max(bounds[1], score);
    bounds[2] = max(bounds[2], 5 * score - 16 * 33 * edges);
    int peak = *max_element(degree, degree + 7);
    if (peak < 6)
        bounds[3] = max(bounds[3], score);
    if (peak < 3)
        bounds[4] = max(bounds[4], score);
}

extern "C" int scan(const Z *space, int k, int low, Z *bounds) {
    if (k < 0 || k > 7)
        return -1;
    const int m = 1 << k;
    const int qcount = 1 << (k * (k - 1) / 2);
    Scores quad{}, odd{}, shift{}, linear{}, phase{};
    for (int u = 0; u < m; u++) {
        int b = 0;
        for (int i = 0; i < k; i++)
            for (int j = 0; j < i; j++)
                quad[u] |= ((u >> i) & (u >> j) & 1) << b++;
        odd[u] = parity(space[u]);
        shift[u] = weight(space[u]) / 2;
        linear[u] = parity(low & u);
    }
    for (int q = 0; q < qcount; q++) {
        array<Scores, 4> sum{};
        for (int u = 0; u < m; u++) {
            phase[u] = linear[u] + 2 * parity(quad[u] & q);
            int e = (phase[u] + 4 - shift[u]) % 4;
            sum[2 * odd[u] + e % 2][u] = 1 - 2 * (e / 2);
        }
        for (auto &a : sum)
            walsh(a, m);
        for (int h = 0; h < m; h++) {
            int r = 0;
            for (auto &a : sum)
                r += a[h] * a[h];
            Z score = r * (128 / m); // mass times 8192
            bounds[0] = max(bounds[0], score);
            // The skipped range already satisfies every claimed inequality.
            if (score >= 640 || m <= 2)
                count_pairs(space, phase, h, m, score, bounds);
        }
    }
    return qcount * m;
}
} // namespace mass
