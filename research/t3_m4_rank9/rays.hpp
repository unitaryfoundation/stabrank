// Exact qutrit geometry. Ternary digits are least significant first.
#pragma once
#ifdef NDEBUG
#error Enable assertions to run this certificate.
#endif
#include <algorithm>
#include <array>
#include <bit>
#include <bitset>
#include <cassert>
#include <cstdint>
#include <compare>
#include <cstring>
#include <cstdlib>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>
namespace trit {
using namespace std;

using i64 = long long;
constexpr int pw(int k) {
    int t = 1;
    while (k-- > 0) {
        t *= 3;
    }
    return t;
}
constexpr int dig(int t, int i) {
    return t / pw(i) % 3;
}
constexpr int sum(int x, int y, int c = 1) {
    int a = 1, u = 0;
    while (x || y) {
        u += ((x + y % 3 * c) % 3) * a;
        a *= 3;
        x /= 3;
        y /= 3;
    }
    return u;
}
constexpr int dot(int x, int y) {
    int s = 0;
    while (x && y) {
        s += x % 3 * (y % 3);
        x /= 3;
        y /= 3;
    }
    return s % 3;
}
constexpr int neg(int x) {
    return sum(0, x, 2);
}
constexpr int line(int p) {
    return min(p, neg(p));
}
struct E {
    int a = 0, b = 0;
    constexpr E operator+(E x) const { return {a + x.a, b + x.b}; }
    constexpr E operator-(E x) const { return {a - x.a, b - x.b}; }
    constexpr E operator*(E x) const { return {a * x.a - b * x.b, a * x.b + b * x.a - b * x.b}; }
    constexpr E operator*(int x) const { return {a * x, b * x}; }
    constexpr E conj() const { return {a - b, -b}; }
    constexpr E rot(int x) const {
        return x % 3 == 0 ? *this : x % 3 == 1 ? E{-b, a - b} : E{b - a, -a};
    }
    constexpr int norm() const { return a * a - a * b + b * b; }
    auto operator<=>(const E &) const = default;
};
constexpr E one{1, 0};
// One row-reduced support and one symmetric phase matrix give one unsigned basis.
template <int n> struct Base {
    static constexpr int d = pw(n), l = (d - 1) / 2;
    int k, h, id = 0;
    array<int, d> x{}, index{};
    array<int, d> b{}, qt{};
    array<int, d> label{};
    array<int, l> proj{};
    void basis() {
        for (int i = 0; i < d; i++) {
            index[x[i]] = i;
        }
        for (int z = 0; z < d; z++) {
            int y = 0;
            for (int j = 0; j < n; j++) {
                y += pw(j) * dot(z, x[pw(j)]);
            }
            b[y] = z;
        }
    }
    int phase(int j, int r) const {
        int t = j % h;
        return (qt[t] + dot(t, r % h)) % 3;
    }
    int at(int r, int i) const { return x[r / h * h + i]; }
    template <class F> void rays(F f) const {
        int p[d][d] = {};
        for (int a = 0; a < h; a++) {
            for (int t = 0; t < h; t++) {
                p[a][t] = (qt[t] + dot(a, t)) % 3;
            }
        }
        for (int o = 0; o < d; o += h) {
            for (int a = 0; a < h; a++) {
                f(o + a, &x[o], p[a]);
            }
        }
    }
    int eigen(int r, int g) const {
        int a = index[g % d], z = g / d, o = x[r / h * h];
        assert(a < h);
        return (dot(z, o) + 2 * dot(r % h, a)) % 3;
    }
    template <class F> static void each(F f) {
        Base B;
        int id = 0;
        for (int piv = 0; piv < (1 << n); piv++) {
            int k = B.k = popcount((unsigned)piv), h = B.h = pw(k);
            int slot[n] = {}, u = 0;
            vector<pair<int, int>> keys;
            for (int i = 0; i < n; i++) {
                if (piv >> i & 1) {
                    for (int j = i + 1; j < n; j++) {
                        if (!(piv >> j & 1)) {
                            keys.emplace_back(u, j);
                        }
                    }
                    slot[u++] = i;
                }
            }
            for (int i = 0; i < n; i++) {
                if (!(piv >> i & 1)) {
                    slot[u++] = i;
                }
            }
            for (int opt = 0; opt < pw(ssize(keys)); opt++) {
                int t = opt, U[n] = {};
                for (int i = 0; i < n; i++) {
                    U[i] = pw(slot[i]);
                }
                for (auto [i, j] : keys) {
                    U[i] += pw(j) * (t % 3);
                    t /= 3;
                }
                for (int i = 0; i < n; i++) {
                    int r = pw(i);
                    for (int a = 0; a < r; a++) {
                        B.x[a + r] = sum(B.x[a], U[i]);
                        B.x[a + 2 * r] = sum(B.x[a], U[i], 2);
                    }
                }
                B.basis();
                for (int g = 0; g < pw(k * (k + 1) / 2); g++) {
                    int w = g, G[n] = {}, gm[d] = {};
                    for (int i = 0; i < k; i++) {
                        for (int j = 0; j <= i; j++) {
                            G[i] += pw(j) * (w % 3);
                            if (i != j) {
                                G[j] += pw(i) * (w % 3);
                            }
                            w /= 3;
                        }
                    }
                    for (int i = 0; i < k; i++) {
                        for (int a = 0; a < pw(i); a++) {
                            gm[a + pw(i)] = sum(gm[a], G[i]);
                            gm[a + 2 * pw(i)] = sum(gm[a], G[i], 2);
                        }
                    }
                    for (int i = 0; i < h; i++) {
                        B.qt[i] = 2 * dot(i, gm[i]) % 3;
                    }

                    int p = 0;
                    for (int i = 0; i < d; i++) {
                        int z = B.b[gm[i % h] + (i / h) * h], x = B.x[i % h];
                        B.label[i] = x + d * z;
                        if (i && i < neg(i)) {
                            B.proj[p++] = line(B.label[i]);
                        }
                    }
                    assert(p == l);
                    B.id = id++;
                    f(B);
                }
            }
        }
        int count = 1;
        for (int i = 1; i <= n; i++) {
            count *= pw(i) + 1;
        }
        assert(count == id);
    }
};
using Vec = vector<E>;
struct Target {
    int n, d;
    static constexpr int r = 3;
    vector<Vec> y;
    Target(int n, vector<Vec> w) : n(n), d(pw(n)), y(move(w)) {
        assert(ssize(y) == 3);
        for (auto &v : y) {
            assert(ssize(v) == d);
        }
    }
    static Target orbit() {
        vector<Vec> w(3, Vec(81));
        for (int x = 0; x < 81; x++) {
            int z = 0;
            for (int j = 0; j < 4; j++) {
                z += dig(x, j);
            }
            w[z % 3][x] = one.rot(z / 3);
        }
        return Target(4, move(w));
    }
    // Clifford sector map with an outcome-independent normalization omitted.
    Target project(int q, int s) const {
        int a = q % d, b = q / d, j = 0;
        while (!dig(a ? a : b, j)) {
            j++;
        }
        int g = pw(j);
        vector<Vec> w(r, Vec(d / 3));
        for (int i = 0; i < d / 3; i++) {
            int x = i % g + i / g * (3 * g);
            if (a) {
                for (int t = 0; t < 3; t++) {
                    int u = sum(x, a, t);
                    int e = (t * (dot(b, sum(x, a, 2 * t)) + 3 - s)) % 3;
                    for (int k = 0; k < r; k++) {
                        w[k][i] = w[k][i] + y[k][u].rot(3 - e);
                    }
                }
            } else {
                x += ((s + 3 - dot(x, b)) * dig(b, j) % 3) * g;
                for (int k = 0; k < r; k++) {
                    w[k][i] = y[k][x];
                }
            }
        }
        return Target(n - 1, w);
    }
};
// Canonical representatives of labels with a specified repeated sign.
struct Orbit {
    string name;
    int q, s;
};
vector<Orbit> reps() {
    vector<Orbit> v;
    for (int y = 1; y < 6561; y++) {
        int x = y % 81, z = y / 81;
        string t;
        bool ok = true;
        for (int j = 0; j < 4; j++) {
            int a = dig(x, j), b = dig(z, j);
            if (a && b) {
                ok = false;
                break;
            }
            t += a ? "IAB"[a] : "ICD"[b];
        }
        if (!ok || !is_sorted(t.begin(), t.end())) {
            continue;
        }
        string u = t;
        for (char &c : u) {
            if (c != 'I') {
                c += (c == 'B' || c == 'D') ? -1 : 1;
            }
        }
        sort(u.begin(), u.end());
        if (t > u) {
            continue;
        }
        if (t == "CCCC" || t == "CCII" || t == "CCDD") {
            v.push_back({t, t == "CCDD" ? 52 * 81 : y, 0});
            continue;
        }
        v.push_back({t, y, 2});
        if (!z && dot(x, 40) == 0) {
            v.push_back({t, y, 1});
            v.push_back({t, y, 0});
        }
    }
    return v;
}
constexpr int nv = 6561;
struct Action {
    array<int, nv * 3> v;
    Action(int k) {
        for (int a = 0; a < 81; a++) {
            for (int b = 0; b < 81; b++) {
                for (int s = 0; s < 3; s++) {
                    int x = 0, z = 0, u = s;
                    for (int j = 0; j < 4; j++) {
                        int r = dig(a, j), w = dig(b, j);
                        if (k == j) {
                            u += w;
                            w = (w + 2 * r) % 3;
                        }
                        if (k == 4) {
                            u += 3 - r;
                        }
                        int g = k < 5 ? j : k == j + 5 ? j + 1 : k == j + 4 ? j - 1 : j;
                        x += r * pw(g);
                        z += w * pw(g);
                    }
                    int p = a + 81 * b, t = x + 81 * z;
                    if (t > neg(t)) {
                        t = neg(t);
                        u = (3 - u % 3) % 3;
                    }
                    v[p * 3 + s] = 3 * t + u % 3;
                }
            }
        }
    }
};
struct Sym {
    vector<Action> gen;
    Sym() {
        for (int k = 0; k < 8; k++) {
            gen.emplace_back(k);
        }
    }
    int verify() const {
        int cover[nv * 3] = {};
        int nr = 0;
        for (auto [name, q, s] : reps()) {
            int a = 3 * q + s;
            if (q > neg(q)) {
                a = 3 * neg(q) + (3 - s) % 3;
            }
            if (cover[a]) {
                continue;
            }
            nr++;
            vector<int> all{a};
            cover[a] = nr;
            for (int i = 0; i < ssize(all); i++) {
                for (auto &f : gen) {
                    int y = f.v[all[i]];
                    if (!cover[y]) {
                        cover[y] = nr;
                        all.push_back(y);
                    }
                    assert(cover[y] == nr);
                }
            }
        }
        for (int p = 1; p < nv; p++) {
            if (p < neg(p)) {
                for (int s = 0; s < 3; s++) {
                    assert(cover[3 * p + s]);
                }
            }
        }
        return nr;
    }
};
} // namespace trit
