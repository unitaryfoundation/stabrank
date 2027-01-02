// Find every ray that could contribute at a tight two-site budget.
#pragma once
#include "sectors.hpp"
namespace trit {
using Row9 = Row<9>;
using Small = bitset<360>;
struct Secants {
    int r, cap;
    Small allowed;
    int base = 0;

    // k = maximum number of rays after losing one
    Secants(const Two &b, const Target &w, int k) {
        System<9> v(w);
        r = v.r;
        cap = k + 1;
        auto allowall = [&](int size) {
            cap = size;
            allowed.set();
        };
        if (r + 2 != k) {
            allowall(r + 2);
            return;
        }
        struct Dot {
            Row9 a;
            int id;
            bool operator<(const Dot &o) const { return a < o.a; }
        };
        Dot u[360];
        int len = 0, n = 0;
        int index[361];
        System<9> fixed;
        vector<int> pureids;
        for (int i = 0; i < 360; i++) {
            Row9 z = v.reduce(b.t[i]);
            if (z.canon() == 9) {
                pureids.push_back(i);
                fixed.add(b.t[i]);
            } else {
                u[len++] = {z, i};
            }
        }
        base = fixed.r;
        if (base == r) {
            allowall(r);
            return;
        }
        sort(u, u + len);
        System<9> point[360];
        for (int i = 0; i < len;) {
            int j = i + 1;
            while (j < len && u[i].a == u[j].a) {
                j++;
            }
            index[n] = i;
            auto &g = point[n];
            g = fixed;
            for (int a = i; a < j; a++) {
                g.add(b.t[u[a].id]);
            }
            if (g.r == r + 1) {
                allowall(r + 1);
                return;
            }
            i = j;
            n++;
        }
        index[n] = len;
        // Each class at one projective point was tested above. Two or more
        // distinct points must be collinear for a cover at this budget.
        // Map projective points to an affine plane. Hash collisions only overinclude.
        F x[360], y[360];
        for (int seed = 1;; seed++) {
            assert(seed < 512);
            u32 st = seed;
            auto val = [&]() {
                st ^= st << 13;
                st ^= st >> 17;
                st ^= st << 5;
                return F::red(st & F::p);
            };
            F c[3][9];
            for (auto &a : c) {
                for (auto &f : a) {
                    f = val();
                }
            }
            vector<array<F, 2>> seen;
            for (int i = 0; i < n; i++) {
                F v[3]{};
                for (int g = 0; g < 3; g++) {
                    for (int j = 0; j < 9; j++) {
                        v[g] = v[g] + c[g][j] * u[index[i]].a[j];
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
        unsigned char cnt[2048];
        u32 hs[2048];
        short head[2048], link[360], all[360];
        F pre[361], diff[360];
        int success = 0;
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
            memset(cnt, 0, sizeof(cnt));
            int nb = 0;
            for (int j = n - 1; j > i; j--) {
                u32 z = F::p;
                if (diff[j].a) {
                    z = ((y[j] - y[i]) * pre[j] * prod).a;
                    prod = prod * diff[j];
                }
                unsigned at = (z * 0x9E3779B9u) >> 21;
                while (cnt[at] && hs[at] != z) {
                    at = (at + 1) & 2047;
                }
                if (!cnt[at]) {
                    hs[at] = z;
                    head[at] = -1;
                    cnt[at] = 1;
                    all[nb++] = at;
                }
                link[j] = head[at];
                head[at] = j;
            }
            for (int h = 0; h < nb; h++) {
                int j = head[all[h]];
                if (link[j] < 0 && point[i].r + point[j].r < k + base) {
                    continue;
                }
                System<9> g = point[i];
                for (int a = j; a != -1 && g.r < k; a = link[a]) {
                    for (int z = base; z < point[a].r; z++) {
                        g.add(point[a].b[z]);
                    }
                }
                if (g.r < k) {
                    continue;
                }
                success++;
                auto add = [&](int z) {
                    for (int t = index[z]; t < index[z + 1]; t++) {
                        int id = u[t].id;
                        allowed.set(id);
                    }
                };

                add(i);
                for (int a = j; a != -1; a = link[a]) {
                    add(a);
                }
            }
        }
        if (success) {
            cap = k;
            for (int i : pureids) {
                allowed.set(i);
            }
        }
    }
};
} // namespace trit
