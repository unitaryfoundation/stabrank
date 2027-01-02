// The two-sector dictionary and simultaneous measurements.
#pragma once
#include "lines.hpp"
namespace trit {
using Twin = Row<18>;
using Sub = System<18, 9>;
struct Pairs {
    Two b;
    vector<Twin> x;
    Pairs() {
        for (int a = 0; a < 360; a++) {
            Twin z{}, w{};
            for (int i = 0; i < 9; i++) {
                z[i] = b.t[a][i];
                w[i + 9] = b.t[a][i];
            }
            x.push_back(z);
            x.push_back(w);
        }
        for (int a = 0; a < 360; a++) {
            for (int t = a / 9 * 9; t < a / 9 * 9 + 9; t++) {
                for (int s = 0; s < 3; s++) {
                    Twin z{};
                    for (int i = 0; i < 9; i++) {
                        z[i] = b.t[a][i];
                        z[i + 9] = b.t[t][i] * rt(s);
                    }
                    x.push_back(z);
                }
            }
        }
        // 360 * 9 * 3 = 9720. The phase at the omitted trit is free.
        assert(ssize(x) == 10440);
    }
};
// The same three-site measurement with possibly different signs in the two sectors.
struct Slice {
    Target v, u;
    Slice(int q) : v(Target::orbit().project(81 * q, 1)), u(Target::orbit().project(81 * q, 2)) {
        assert(v.r == 3 && u.r == 3);
    }
    Sub make(int q, int s, int t) const {
        int a = q % 27, b = q / 27, j = 0;
        while (!dig(a ? a : b, j)) {
            j++;
        }
        int g = pw(j);
        Twin h[3]{};
        for (int k = 0; k < 2; k++) {
            auto &y = k ? u : v;
            int r = k ? t : s;
            for (int i = 0; i < 9; i++) {
                int x = i % g + i / g * (3 * g);
                if (a) {
                    for (int l = 0; l < 3; l++) {
                        int z = sum(x, a, l);
                        int e = (l * (dot(b, sum(x, a, 2 * l)) + 3 - r)) % 3;
                        for (int m = 0; m < 3; m++) {
                            h[m][9 * k + i] = h[m][9 * k + i] + mod(y.y[m][z].rot(3 - e));
                        }
                    }
                } else {
                    x += ((r + 3 - dot(x, b)) * dig(b, j) % 3) * g;
                    for (int m = 0; m < 3; m++) {
                        h[m][9 * k + i] = mod(y.y[m][x]);
                    }
                }
            }
        }
        Sub o;
        for (auto &r : h) {
            o.add(r);
        }
        return o;
    }
};
// A second line test, now in dimension 18 and on the two-sector dictionary.
struct TwinCheck {
    const Pairs &d;
    int n;
    struct Pt {
        Twin x;
        int id;
    };
    vector<Pt> pt;
    vector<int> first;
    Sub fixed;
    vector<Sub> basis;
    int base;

    int rank1(const Sub &v) {
        n = 0;
        basis.clear();
        first.clear();
        pt.clear();
        if (v.r != 3) {
            return v.r + 2;
        }
        fixed = Sub();
        for (int a = 0; a < ssize(d.x); a++) {
            auto w = v.reduce(d.x[a]);
            if (w.canon() == 18) {
                fixed.add(d.x[a]);
            } else {
                pt.push_back({w, a});
            }
        }
        base = fixed.r;
        if (base == 3) {
            return 3;
        }
        sort(pt.begin(), pt.end(), [](auto &a, auto &b) { return a.x < b.x; });
        for (int i = 0; i < ssize(pt);) {
            first.push_back(i);
            int j = i;
            auto &g = basis.emplace_back(fixed);
            do {
                g.add(d.x[pt[j].id]);
                j++;
            } while (j < ssize(pt) && pt[i].x == pt[j].x);
            if (g.r >= 4) {
                return 4;
            }
            i = j;
            n++;
        }
        first.push_back(ssize(pt));
        return 6;
    }
    TwinCheck(const Pairs &d) : d(d) {
        pt.reserve(10440);
        basis.reserve(10440);
    }
    int lines() {
        vector<F> x(n), y(n);
        for (int seed = 1;; seed++) {
            assert(seed < 512);
            u32 st = seed;
            auto val = [&]() {
                st ^= st << 13;
                st ^= st >> 17;
                st ^= st << 5;
                return F::red(st & F::p);
            };
            F c[3][18];
            for (auto &a : c) {
                for (auto &f : a) {
                    f = val();
                }
            }
            vector<array<F, 2>> seen;
            for (int i = 0; i < n; i++) {
                F v[3]{};
                for (int g = 0; g < 3; g++) {
                    for (int j = 0; j < 18; j++) {
                        v[g] = v[g] + c[g][j] * pt[first[i]].x[j];
                    }
                }
                if (!v[0].a) {
                    break;
                }
                F inv = v[0].inv();
                seen.push_back({x[i] = v[1] * inv, y[i] = v[2] * inv});
            }
            if (ssize(seen) != n) {
                continue;
            }
            sort(seen.begin(), seen.end());
            if (adjacent_find(seen.begin(), seen.end()) == seen.end()) {
                break;
            }
        }
        struct Entry {
            u32 s;
            int head = -1, size = 0;
        };
        vector<Entry> hs(32768);
        vector<int> link(n), used;
        vector<F> pre(n), diff(n);
        for (int i = 0; i + 1 < n; i++) {
            F prod = 1;
            for (int j = i + 1; j < n; j++) {
                pre[j] = prod;
                diff[j] = x[j] - x[i];
                if (diff[j].a) {
                    prod = prod * diff[j];
                }
            }
            prod = prod.inv();
            for (int j = n - 1; j > i; j--) {
                u32 z = F::p;
                if (diff[j].a) {
                    z = ((y[j] - y[i]) * pre[j] * prod).a;
                    prod = prod * diff[j];
                }
                unsigned a = (z * 0x9E3779B9u) >> 17;
                while (hs[a].size && hs[a].s != z) {
                    a = (a + 1) & 32767;
                }
                auto &g = hs[a];
                if (!g.size) {
                    g.s = z;
                    used.push_back(a);
                }
                link[j] = g.head;
                g.head = j;
                g.size += basis[j].r - base;
            }
            for (int a : used) {
                auto &z = hs[a];
                int j = z.head, sz = z.size;
                z.size = 0;
                z.head = -1;
                if (sz + basis[i].r < 5) {
                    continue;
                }

                Sub g = basis[i];
                for (; j != -1 && g.r < 5; j = link[j]) {
                    for (int l = base; l < basis[j].r; l++) {
                        g.add(basis[j].b[l]);
                    }
                }
                if (g.r >= 5) {
                    return 5;
                }
            }
            used.clear();
        }
        return 6;
    }
};
// Orbits on the 364 x 9 signed commuting readouts at the retained sectors.
struct Canonical {
    int q;
    vector<int> orbit;
    vector<vector<int>> groups;

    vector<array<int, 4>> perm;
    Sym s;
    int decode(int e) {
        int a = e / 3 % 81, b = e / 3 / 81, h = e % 3, c = b % 3;
        assert(dot(a, q) == 0);
        int f = a / 3 + 27 * (sum(b, q, 3 - c) / 3);
        assert(f && f < 729);
        if (f > neg(f)) {
            f = neg(f);
            c = (3 - c) % 3;
            h = (3 - h) % 3;
        }
        return 9 * f + 3 * c + h;
    }
    int encode(int p) {
        int f = p / 9, c = p / 3 % 3, h = p % 3;
        int a = 3 * (f % 27), b = 3 * (f / 27);
        a += (3 - dot(a, q)) % 3;
        return 3 * (a + 81 * sum(b, q, c)) + h;
    }
    explicit Canonical(int q) : q(q), orbit(6561, -1), s() {
        assert(q % 3 == 1);
        array<int, 4> pi{0, 1, 2, 3};
        do {
            int z = 0;
            for (int j = 0; j < 4; j++) {
                z += dig(q, j) * pw(pi[j]);
            }
            if (line(z) == line(q)) {
                perm.push_back(pi);
            }
        } while (next_permutation(pi.begin(), pi.end()));
        for (int f = 1; f < 729; f++) {
            if (f < neg(f)) {
                for (int l = 0; l < 9; l++) {
                    int p = 9 * f + l;
                    assert(decode(encode(p)) == p);
                    if (orbit[p] >= 0) {
                        continue;
                    }
                    int g = ssize(groups);
                    auto &ls = groups.emplace_back();
                    auto add = [&](int e) {
                        int x = decode(e);
                        if (orbit[x] == -1) {
                            ls.push_back(x);
                            orbit[x] = g;
                        } else {
                            assert(orbit[x] == g);
                        }
                    };
                    add(encode(p));
                    assert(ls[0] == p);
                    for (int m = 0; m < ssize(ls); m++) {
                        int e = encode(ls[m]);
                        assert(decode(e) == ls[m]);
                        add(s.gen[4].v[e]);
                        for (int j = 1; j < 4; j++) {
                            int t = s.gen[j].v[e];
                            for (int i = 0; i < (3 - dig(q, j)) % 3; i++) {
                                t = s.gen[0].v[t];
                            }
                            add(t);
                        }
                        for (auto &pi : perm) {
                            int a = 0;
                            for (int j = 0; j < 4; j++) {
                                a += (dig(e / 3, j) + 81 * dig(e / 3 / 81, j)) * pw(pi[j]);
                            }
                            add(3 * a + e % 3);
                        }
                    }
                }
            }
        }
    }
};
} // namespace trit
