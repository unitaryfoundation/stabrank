// Field arithmetic, Pauli labels and coordinates on commuting outcomes.
#pragma once
#ifdef NDEBUG
#error This calculation requires assertions.
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace face {
using namespace std;

constexpr int prime = 998244353;
constexpr bool is_prime(int p) {
    for (int i = 2; i <= p / i; ++i)
        if (p % i == 0)
            return false;
    return p >= 2;
}
static_assert(is_prime(prime) && prime > (1 << 24));
static_assert(prime < numeric_limits<int>::max() / 2);
constexpr int add(int a, int b) {
    int c = a + b;
    return c >= prime ? c - prime : c;
}
constexpr int sub(int a, int b) {
    int c = a - b;
    return c < 0 ? c + prime : c;
}
constexpr int mul(int a, int b) {
    return int(int64_t(a) * b % prime);
}
constexpr int power(int a, int k) {
    int r = 1;
    for (; k; k >>= 1, a = mul(a, a))
        if (k & 1)
            r = mul(r, a);
    return r;
}
int inverse(int a) {
    assert(a);
    return power(a, prime - 2);
}
constexpr int imag_unit = power(3, (prime - 1) / 4);
static_assert(mul(imag_unit, imag_unit) == prime - 1);
constexpr array<int, 4> units{1, imag_unit, prime - 1, prime - imag_unit};

using Scalar = array<int, 2>; // A + B z
using Ket = vector<int>;
using Plane = array<Ket, 2>;
using Labels = vector<int>;

int bits(int m) {
    return popcount(unsigned(m));
}
int parity(int m) {
    return bits(m) & 1;
}
int low(int m) {
    return m & -m;
}
int log_size(int d) {
    assert(d > 0 && low(d) == d);
    return countr_zero(unsigned(d));
}
Scalar times(int a, Scalar v) {
    return {mul(a, v[0]), mul(a, v[1])};
}
Scalar minus_pair(Scalar a, Scalar b) {
    return {sub(a[0], b[0]), sub(a[1], b[1])};
}
Scalar phase_class(Scalar c) {
    auto best = c;
    for (int u : units)
        best = min(best, times(u, c));
    return best;
}
Scalar z_power(int k) {
    Scalar v{1, 0};
    for (int j = 0; j < k; j++)
        v = {mul(imag_unit, v[1]), sub(v[0], mul(1 + imag_unit, v[1]))};
    return v;
}
Plane blank(int d) {
    return {Ket(d), Ket(d)};
}
Scalar at(const Plane &t, int j) {
    return {t[0][j], t[1][j]};
}
void put(Plane &t, int j, Scalar c) {
    t[0][j] = c[0];
    t[1][j] = c[1];
}
Plane tensor(int d) {
    auto t = blank(d);
    for (int j = 0; j < d; j++)
        put(t, j, z_power(bits(j)));
    return t;
}
int first(const Ket &v) {
    int j = 0;
    while (j < int(v.size()) && !v[j])
        ++j;
    return j;
}
bool normalize(Ket &v) {
    int j = first(v);
    if (j == int(v.size()))
        return false;
    int a = inverse(v[j]);
    for (int &x : v)
        x = mul(a, x);
    return true;
}
void accumulate_scaled(Ket &a, int c, const Ket &b) {
    assert(a.size() == b.size());
    if (c)
        for (size_t j = 0; j < a.size(); j++)
            a[j] = add(a[j], mul(c, b[j]));
}
struct Basis {
    vector<Ket> rows;
    vector<int> columns;
    Basis() = default;
    explicit Basis(const Plane &t) {
        insert(t[0]);
        insert(t[1]);
    }
    void reduce(Ket &v) const {
        for (size_t j = 0; j < rows.size(); j++)
            accumulate_scaled(v, sub(0, v[columns[j]]), rows[j]);
    }
    bool insert(Ket v) {
        reduce(v);
        if (!normalize(v))
            return false;
        columns.push_back(first(v));
        rows.push_back(std::move(v));
        return true;
    }
    int rank() const { return int(rows.size()); }
};

// On d coordinates use p = x + d z + d^2 s, with s the negative sign bit.
int flip(int p, int d) {
    return p & (d - 1);
}
int mask_z(int p, int d) {
    return (p / d) & (d - 1);
}
int word(int p, int d) {
    return p & (d * d - 1);
}
int weight(int p, int d) {
    return bits(flip(p, d) | mask_z(p, d));
}
int y_count(int p, int d) {
    return bits(flip(p, d) & mask_z(p, d));
}
int exponent(int p, int j, int d) {
    return (y_count(p, d) + 2 * (p / (d * d) + parity(mask_z(p, d) & j))) & 3;
}
bool commute(int p, int q, int d) {
    return !parity((flip(p, d) & mask_z(q, d)) ^ (mask_z(p, d) & flip(q, d)));
}
int product(int p, int q, int d) {
    assert(commute(p, q, d));
    int e =
        y_count(p, d) + y_count(q, d) + 2 * parity(mask_z(p, d) & flip(q, d)) - y_count(p ^ q, d);
    assert(!(e & 1));
    return p ^ q ^ ((e & 2) ? d * d : 0);
}
Ket act(int p, const Ket &v) {
    int d = int(v.size());
    Ket r(d);
    for (int j = 0; j < d; j++)
        r[j ^ flip(p, d)] = mul(units[exponent(p, j, d)], v[j]);
    return r;
}
// All signed Paulis fixing v, including the identity. Test possible shifts
// first at one nonzero entry, then check every equation.
Labels checks(const Ket &v) {
    int d = int(v.size()), b = first(v);
    assert(b < d);
    Labels result;
    for (int x = 0; x < d; x++)
        if (v[x ^ b])
            for (int z = 0; z < d; z++) {
                int p = x + d * z;
                int a = mul(v[b], units[exponent(p, b, d)]);
                if (a != v[x ^ b]) {
                    if (add(a, v[x ^ b]))
                        continue;
                    p += d * d;
                }
                bool ok = true;
                for (int j = 0; j < d; j++)
                    if (v[j ^ x] != mul(v[j], units[exponent(p, j, d)])) {
                        ok = false;
                        break;
                    }
                if (ok)
                    result.push_back(p);
            }
    assert(result.front() == 0);
    return result;
}
Labels unsigned_group(const Ket &v) {
    int d = int(v.size());
    Labels g = checks(v);
    assert(int(g.size()) == d);
    for (int &p : g)
        p = word(p, d);
    sort(g.begin(), g.end());
    return g;
}

// Take coordinates on the +1 outcome of p. With a flip choose the point
// with pivot bit zero in each pair and read (I+p)v there.
Plane slice(const Plane &t, int p) {
    int d = int(t[0].size()), x = flip(p, d), b = low(x ? x : mask_z(p, d));
    assert(b);
    auto r = blank(d / 2);
    int h = 0;
    for (int j = 0; j < d; j++)
        if (!(j & b)) {
            for (int k = 0; k < 2; k++) {
                const Ket &v = t[k];
                if (x)
                    r[k][h] = add(v[j], mul(units[exponent(p, j ^ x, d)], v[j ^ x]));
                else
                    r[k][h] = v[j ^ (exponent(p, j, d) ? b : 0)];
            }
            ++h;
        }
    assert(2 * h == d);
    return r;
}

constexpr int D = 128, sign_bit = D * D;
int opposite(int p) {
    return p ^ sign_bit;
}
int prod(int p, int q) {
    return product(p, q, D);
}
int letter(int p, int j) {
    return ((p >> j) & 1) + 2 * ((p >> (7 + j)) & 1);
}
int zz(int k) {
    return ((1 << k) - 1) * D;
}
string show(int p) {
    string s = p >= sign_bit ? "-" : "+";
    for (int j = 0; j < 7; j++)
        s += "IXZY"[letter(p, j)];
    return s;
}
int representative(int p, int a) {
    int b = prod(p, a);
    return word(a, D) < word(b, D) ? a : b;
}
Labels generated(const Labels &generators) {
    Labels g = {0};
    for (int a : generators) {
        assert(find(g.begin(), g.end(), a) == g.end());
        assert(find(g.begin(), g.end(), opposite(a)) == g.end());
        int n = int(g.size());
        for (int j = 0; j < n; j++)
            g.push_back(prod(a, g[j]));
    }
    return g;
}

// Take an affine section of the allowed support modulo the shift subgroup.
Plane coordinates(const Plane &t, const Labels &g) {
    auto allowed = [&](int j) {
        for (int a : g)
            if (!flip(a, D) && exponent(a, j, D))
                return false;
        return true;
    };
    int origin = 0;
    while (origin < D && !allowed(origin))
        ++origin;
    assert(origin < D);
    set<int> span;
    for (int a : g)
        span.insert(flip(a, D));
    vector<int> chart{origin};
    for (int j = 0; j < D; j++)
        if (allowed(j) && !span.count(j ^ origin)) {
            int b = j ^ origin;
            vector<int> old(span.begin(), span.end());
            for (int a : old)
                span.insert(a ^ b);
            int k = int(chart.size());
            for (int i = 0; i < k; i++)
                chart.push_back(chart[i] ^ b);
        }
    assert(chart.size() * g.size() == D);
    Plane result;
    for (int j : chart)
        for (int k = 0; k < 2; k++)
            result[k].push_back(t[k][j]);
    return result;
}
} // namespace face
