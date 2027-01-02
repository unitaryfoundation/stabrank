// Signed Weyl measurements.
#pragma once
#include "field.hpp"
namespace trit {
constexpr int rays3 = 30240;
struct Rset {
    static constexpr int size = (rays3 + 63) / 64;
    array<uint64_t, size> w{};
    void set() {
        w.fill(~uint64_t(0));
        w.back() >>= (64 * size - rays3);
    }
    void set(int i) { w[i / 64] |= uint64_t(1) << (i % 64); }
    void reset(int i) { w[i / 64] &= ~(uint64_t(1) << (i % 64)); }
    bool operator[](int i) const { return w[i / 64] >> (i % 64) & 1; }
    int count() const {
        int s = 0;
        for (auto u : w) {
            s += popcount(u);
        }
        return s;
    }
    bool none() const {
        for (auto u : w) {
            if (u) {
                return false;
            }
        }
        return true;
    }
    void operator&=(const Rset &o) {
        for (int i = 0; i < size; i++) {
            w[i] &= o.w[i];
        }
    }
    int next(int i) const {
        int j = (i + 1) / 64;
        if (j == size) {
            return rays3;
        }
        auto v = w[j] & (~uint64_t(0) << ((i + 1) % 64));
        while (v == 0) {
            if (++j == size) {
                return rays3;
            }
            v = w[j];
        }
        return j * 64 + countr_zero(v);
    }
};
using Two = Dict<2>;

using D3 = Dict<3>;
struct Chart {
    int q = 0, j = 0, c = 0;
    bool flip = false;
    Chart() = default;
    Chart(int p) : q(p) {
        flip = q % 27 == 0;
        while (!dig(flip ? p / 27 : p % 27, j)) {
            j++;
        }
        c = dig(flip ? p / 27 : p % 27, j);
    }
    pair<int, int> map(int p) const {
        int a = p % 27, b = p / 27;
        if (dot(a, q / 27) != dot(b, q % 27)) {
            return {-1, -1};
        }
        int t = (dig(flip ? b : a, j) * c) % 3;
        int u = sum(p, q, 3 - t);
        auto cut = [&](int x) { return x % pw(j) + x / pw(j + 1) * pw(j); };
        return {cut(u % 27) + 9 * cut(u / 27), t};
    }
};
// Projection of every signed three-site ray to each two-site sector.
struct Maps {
    int id[729]{};
    vector<int> axes;
    array<array<short, 26>, rays3> dark;
    vector<array<short, rays3>> out;
    Maps(const D3 &dict, const Two &b) {
        static short pairid[243][243];
        memset(pairid, 0xff, sizeof(pairid));
        for (auto &B : b.labels) {
            for (int a : B.label) {
                for (int c : B.label) {
                    if (a && c && line(a) != line(c)) {
                        for (int j = 0; j < 9; j++) {
                            int i = 3 * a + B.eigen(j, a), h = 3 * c + B.eigen(j, c);
                            assert(pairid[i][h] < 0);
                            pairid[i][h] = B.id * 9 + j;
                        }
                    }
                }
            }
        }
        for (int q = 1; q < 729; q++) {
            if (q < neg(q)) {
                id[q] = ssize(axes);
                axes.push_back(q);
            }
        }
        assert(ssize(axes) == 364);
        out.resize(1092);
        for (auto &B : dict.labels) {
            int l = 0;
            for (int q : B.proj) {
                for (int j = 0; j < 27; j++) {
                    int s = B.eigen(j, q);
                    for (int a = 0; a < 2; a++) {
                        dark[B.id * 27 + j][l + a] = 3 * id[q] + (s + 1 + a) % 3;
                    }
                }
                l += 2;
            }
            assert(l == 26);
        }
        for (int q : axes) {
            Chart C(q);
            int m[729], t[729];
            for (int a = 0; a < 729; a++) {
                tie(m[a], t[a]) = C.map(a);
            }
            for (auto &B : dict.labels) {
                bool pure = false;
                int p = 0, r = 0;
                for (int a : B.proj) {
                    pure |= a == q;
                    if (m[a] <= 0) {
                        continue;
                    }
                    if (!p) {
                        p = a;
                    } else if (line(m[p]) != line(m[a])) {
                        r = a;
                    }
                }
                assert(p && r);
                for (int j = 0; j < 27; j++) {
                    int z = B.id * 27 + j, e = B.eigen(j, p), g = B.eigen(j, r),
                        h = pure ? B.eigen(j, q) : -1;
                    for (int u = 0; u < 3; u++) {
                        int i = 3 * m[p] + (e + 6 - u * t[p]) % 3;
                        int k = 3 * m[r] + (g + 6 - u * t[r]) % 3;
                        int v = pairid[i][k];
                        assert(v >= 0);
                        out[3 * id[q] + u][z] = (pure && u != h) ? -1 : v;
                    }
                }
            }
        }
        for (int z = 0; z < rays3; z++) {
            for (int h : dark[z]) {
                assert(out[h][z] == -1);
            }
        }
    }
};
} // namespace trit
