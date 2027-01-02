// Linear algebra over the prime field of order 2147483647.
#pragma once
#include "rays.hpp"
namespace trit {
using u32 = uint32_t;
using u64 = uint64_t;
// The field and a primitive cube root. No division by a nonunit.
struct F {
    static constexpr u32 p = (1u << 31) - 1;
    u32 a = 0;
    constexpr F() = default;
    constexpr F(int x) : a(x < 0 ? x + (int)p : x) {}
    static constexpr F raw(u32 x) {
        F o;
        o.a = x;
        return o;
    }
    static constexpr F red(u32 x) { return raw(x >= p ? x - p : x); }
    constexpr F operator+(F o) const { return red(a + o.a); }
    constexpr F operator-(F o) const { return red(a + p - o.a); }
    constexpr F operator*(F o) const {
        u64 t = u64(a) * o.a;
        return red(u32(t >> 31) + (t & p));
    }
    constexpr F pow(u32 n) const {
        F g = 1, t = *this;
        while (n) {
            if (n % 2) {
                g = g * t;
            }
            t = t * t;
            n >>= 1;
        }
        return g;
    }
    constexpr F inv() const {
        assert(a);
        return pow(p - 2);
    }
    auto operator<=>(const F &) const = default;
};
constexpr F rho = F(5).pow((F::p - 1) / 3);
static_assert(rho * rho + rho + 1 == 0);
constexpr F mod(E x) {
    return F(x.a) + rho * F(x.b);
}
constexpr F rt(int i) {
    return i % 3 ? (i % 3 == 1 ? rho : rho * rho) : F(1);
}
template <int d> struct Row : array<F, d> {
    int fst() const {
        for (int j = 0; j < d; j++) {
            if ((*this)[j].a) {
                return j;
            }
        }
        return d;
    }
    Row &saxpy(F a, const Row &v) {
        if (a.a) {
            for (int j = 0; j < d; j++) {
                (*this)[j] = (*this)[j] + v[j] * a;
            }
        }
        return *this;
    }
    Row &minus(F a, const Row &v) {
        if (a.a) {
            for (int j = 0; j < d; j++) {
                (*this)[j] = (*this)[j] - v[j] * a;
            }
        }
        return *this;
    }
    Row &times(F a) {
        for (auto &f : *this) {
            f = f * a;
        }
        return *this;
    }
    int canon() {
        int j = fst();
        if (j < d) {
            times((*this)[j].inv());
        }
        return j;
    }
    u64 hash() const {
        u64 h = 0;
        for (auto a : *this) {
            h = (h + a.a) * 0x9e3779b97f4a7c15ull;
        }
        return h;
    }
};
template <int d> Row<d> modv(const Vec &v) {
    assert(ssize(v) == d);
    Row<d> x;
    for (int i = 0; i < d; i++) {
        x[i] = mod(v[i]);
    }
    return x;
}
template <int d, int m = d> struct System {
    int r = 0;
    int lead[m]{};
    Row<d> b[m];
    Row<d> reduce(Row<d> x) const {
        for (int i = 0; i < r; i++) {
            x.minus(x[lead[i]], b[i]);
        }
        return x;
    }
    bool add(Row<d> x) {
        x = reduce(x);
        int j = x.canon();
        if (j == d) {
            return false;
        }
        assert(r < m);
        lead[r] = j;
        b[r++] = x;
        return true;
    }
    System() = default;
    explicit System(const Target &v) {
        for (auto &x : v.y) {
            add(modv<d>(x));
        }
    }
};
template <int n> struct Dict {
    static constexpr int d = pw(n), l = (d - 1) / 2;
    vector<Row<d>> t;
    vector<Base<n>> labels;
    vector<array<signed char, d>> vec;
    Dict() {
        Base<n>::each([&](auto &B) {
            assert(B.id == ssize(labels));
            labels.push_back(B);
            B.rays([&](int i, const int *x, const int *ph) {
                assert(ssize(t) == B.id * d + i);
                Row<d> v{};
                array<signed char, d> a;
                a.fill(-1);
                for (int j = 0; j < B.h; j++) {
                    v[x[j]] = rt(ph[j]);
                    a[x[j]] = ph[j];
                }
                vec.push_back(a);
                t.push_back(v);
            });
        });
    }
};
} // namespace trit
