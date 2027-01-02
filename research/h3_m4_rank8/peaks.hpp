// Exact conditional projection scores and the transverse case.
#pragma once
#include "lines.hpp"
namespace trit {
using I = __int128_t;
constexpr i64 scale = 1000000;

// Keep all cases of equality. These are downward rounded lower bounds.
int threshold(int k, int r, int d) {
    auto valid = [&](i64 t) {
        i64 a = (r * scale - k * t) * d;
        return a >= 0 && I(a) * a >= I(r) * (k - r) * (k - 1) * scale * scale;
    };
    int a = 0, b = scale + 1;
    assert(valid(a));
    while (a + 1 < b) {
        int t = (a + b) / 2;
        if (valid(t)) {
            a = t;
        } else {
            b = t;
        }
    }
    return a;
}
// A column reaching t after a pivot of score at most m had at least
// the following score before it. d is the reciprocal coherence bound.
int precursor(i64 m, i64 t, i64 d) {
    auto small = [&](i64 f) {
        i64 z = (scale - m) * (d * d - 1) * t - scale * (d * d * f + m);
        return z > 0 && I(z) * z > I(4) * d * d * scale * scale * m * f;
    };
    int a = 0, b = scale + 1;
    while (a + 1 < b) {
        int g = (a + b) / 2;
        if (small(g)) {
            a = g;
        } else {
            b = g;
        }
    }
    return a;
}
struct Ray {
    int id, score;
    ST val;
    int group() const { return id / 81; }
};
using B4 = Base<4>;
struct Space {

    const int r, k, lambda, unit;
    const Target v;
    const Sym sym;
    vector<B4> all;
    vector<Ray> rays;
    E gram(const ST &u, const ST &v) const {
        E a = u[0].conj() * v[0], b = u[1].conj() * v[1];

        return (a + b * 3) * 7 - (u[0].conj() * v[1] + u[1].conj() * v[0]) * 12;
    }
    Space() : r(2), k(7), lambda(288), unit(81 * lambda), v(Target::orbit()) {
        assert(sym.verify() == 16);
        all.reserve(91840);
        map<int, vector<Ray>> split;
        i64 trace = 0;
        B4::each([&](auto &b) {
            assert(b.id == ssize(all));
            all.push_back(b);
            b.rays([&](int i, const int *x, const int *ph) {
                ST val{};
                for (int j = 0; j < b.h; j++) {
                    for (int t = 0; t < 2; t++) {
                        val[t] = val[t] + v.y[t][x[j]].conj().rot(ph[j]);
                    }
                }
                auto a = gram(val, val);
                assert(!a.b && a.a >= 0 && a.a <= lambda * b.h);
                int f = a.a * (81 / b.h);

                split[-f].push_back({b.id * 81 + i, f, val});
                trace += f;
            });
        });
        assert(ssize(all) == 91840 && trace == i64(unit) * 91840 * r);
        rays.reserve(7439040);
        for (auto &[s, b] : split) {
            rays.insert(rays.end(), b.begin(), b.end());
        }
        assert(ssize(rays) == 7439040);
    }
    R4 code(const Ray &q) const { return key(all[q.group()], q.id % 81); }
};
struct Fixed {
    const Space &l;
    const Ray &x;
    R4 code;
    E y[81]{};
    vector<unsigned char> blocked;
    Fixed(const Space &l, const Ray &x) : l(l), x(x), code(l.code(x)), blocked(ssize(l.all)) {
        auto &B = l.all[x.group()];
        bool bad[6561]{};
        for (int p : B.proj) {
            bad[p] = true;
        }
        for (int i = 0; i < B.h; i++) {
            y[B.at(x.id % 81, i)] = one.rot(3 - B.phase(i, x.id % 81));
        }
        for (auto &b : l.all) {
            for (int p : b.proj) {
                if (bad[p]) {
                    blocked[b.id] = 1;
                    break;
                }
            }
        }
        assert((cross(x) == E{B.h, 0}));
    }
    E cross(const Ray &b) const {
        auto &B = l.all[b.group()];
        static const auto dotmat = []() {
            array<array<int, 81>, 81> u{};
            for (int a = 0; a < 81; a++) {
                for (int b = 0; b < 81; b++) {
                    u[a][b] = dot(a, b);
                }
            }
            return u;
        }();
        const int *x = &B.x[b.id % 81 / B.h * B.h];
        const int *ph = dotmat[b.id % B.h].data();
        int a = 0, c = 0;
        for (int i = 0; i < B.h; i++) {
            auto u = y[x[i]].rot(B.qt[i] + ph[i]);
            a += u.a;
            c += u.b;
        }
        return {a, c};
    }
};
// Border two Gram matrices by one column, using the determinant identity
// for a Schur complement. Products in the last two steps need 128 bits.
struct Entry {
    i64 a = 0, b = 0;
};
struct Trial {
    Entry u[4]{};
    I value = 0;
};
struct Flag {
    i64 det[5] = {1};
    Entry col[4][4]{};
    template <class W> void step(int h, E raw, Trial &v) const {
        W a = raw.a, b = raw.b;
        for (int j = 0; j < h; j++) {
            auto x = col[h][j], y = v.u[j];
            // subtract conjugate(x) times y
            W c = W(x.a - x.b) * y.a + W(x.b) * y.b;
            W e = W(x.a) * y.b - W(x.b) * y.a;
            a = (a * det[j + 1] - c) / det[j];
            b = (b * det[j + 1] - e) / det[j];
        }
        v.u[h] = {i64(a), i64(b)};
        v.value = (W(v.value) * det[h + 1] - (a * a - a * b + b * b)) / det[h];
    }
    void record(int h, const Trial &v) {
        assert(h < 4 && v.value > 0 && v.value <= numeric_limits<i64>::max());
        det[h + 1] = i64(v.value);
        for (int i = 0; i < h; i++) {
            col[h][i] = v.u[i];
        }
    }
};
struct Choice4 {
    Trial raw, rem;
    int upper = 0;
};
// det[0] = 1. A zero residual pivot at position four decreases the
// target dimension, leaving the preceding residual determinant in force.
struct Prefix {
    const Space &l;
    int n = 0, r;
    const Fixed *item[4]{};
    int cap[4]{};
    Flag raw, rem;
    Prefix(const Space &l) : l(l), r(l.r) {}
    void push(const Fixed &x, const Choice4 &v) {
        item[n] = &x;
        cap[n] = v.upper;
        raw.record(n, v.raw);
        if (v.rem.value == 0) {
            assert(n == 3);
            --r;
        } else {
            rem.record(n, v.rem);
        }
        n++;
    }
    template <class Visit> void next(Visit visit) const {
        int low[5] = {};
        low[n] = threshold(l.k - n, r, 9 - n);
        for (int i = n - 1; i >= 0; i--) {
            low[i] = precursor(cap[i], low[i + 1], 9 - i);
        }
        vector<unsigned char> bad(ssize(l.all));
        for (int h = 0; h < n; h++) {
            for (int j = 0; j < ssize(bad); j++) {
                bad[j] |= item[h]->blocked[j];
            }
        }
        int first = (low[0] * i64(l.unit) + scale - 1) / scale;
        int last = n ? i64(cap[0]) * l.unit / scale : l.unit;
        for (const auto &b : l.rays) {
            if (b.score < first) {
                break;
            }
            if (b.score > last || bad[b.group()]) {
                continue;
            }
            int hb = l.all[b.group()].h;
            Choice4 t;
            t.raw.value = hb;
            t.rem.value = l.lambda * hb - b.score / (81 / hb);
            I top = t.rem.value, bot = hb * l.lambda;
            int h = 0;
            for (; h < n; h++) {
                auto &x = *item[h];
                E u = x.cross(b);
                assert(u.norm() * 81 == hb * l.all[x.x.group()].h);
                raw.step<i64>(h, u, t.raw);
                int e = h;
                if (rem.det[h + 1]) {
                    E v = u * l.lambda - l.gram(x.x.val, b.val);
                    if (h <= 1) {
                        rem.step<i64>(h, v, t.rem);
                    } else {
                        rem.step<I>(h, v, t.rem);
                    }
                    e++;
                }
                assert(t.raw.value > 0 && t.rem.value >= 0);
                top = t.rem.value * raw.det[h + 1];
                bot = t.raw.value * l.lambda * rem.det[e];
                assert(top <= bot);
                if (top * scale > (scale - low[h + 1]) * bot) {
                    break;
                }
                if (h + 1 < n && top * scale < (scale - cap[h + 1]) * bot) {
                    break;
                }
            }
            if (h != n) {
                continue;
            }
            t.upper = scale - int(top * scale / bot);
            visit(b, t);
        }
    }
};
template <int n> struct Cut {
    static constexpr int d = pw(n), h = d / 3;
    int p, j = 0, c = 0;
    bool flip = false;
    Cut(int p) : p(p) {
        flip = p % d == 0;
        while (!dig(flip ? p / d : p % d, j)) {
            j++;
        }
        c = dig(flip ? p / d : p % d, j);
    }
    pair<int, int> map(int q) const {
        int a = q % d, b = q / d;
        if (dot(a, p / d) != dot(b, p % d)) {
            return {-1, -1};
        }
        int t = (dig(flip ? b : a, j) * c) % 3;
        int u = sum(q, p, 3 - t);
        auto cut = [&](int x) { return x % pw(j) + x / pw(j + 1) * pw(j); };
        return {cut(u % d) + h * cut(u / d), t};
    }
};
struct Plane {
    int p, s, q, t;
    auto operator<=>(const Plane &) const = default;
    Target decode(const Target &v) const {
        auto [u, e] = Cut<4>(p).map(q);
        assert(u > 0);
        return v.project(p, s).project(u, (t + 6 - s * e) % 3);
    }
};

template <int n> struct Classes {
    using Tuple = array<R4, n>;
    set<Tuple> seen;
    bool fresh(const Sym &sym, const Tuple &x) {
        if (!seen.insert(x).second) {
            return false;
        }
        vector<Tuple> q{x};
        for (int i = 0; i < ssize(q); i++) {
            for (auto &f : sym.gen) {
                Tuple next;
                for (int m = 0; m < n; m++) {
                    next[m] = f(q[i][m]);
                }
                if (seen.insert(next).second) {
                    q.push_back(next);
                }
            }
        }
        return true;
    }
};
// When five pivots are reached, look for a measurement killing at least
// three chosen columns and leaving a target with no four-ray cover.
struct Separate {
    const Space &l;
    Two b;
    Classes<1> first;
    Classes<2> second;
    Classes<3> third;
    int paths[5]{};
    int reduced = 0, witnesses = 0;
    Separate(const Space &l) : l(l) {}
    bool excludes(const R4 &A, const R4 &B, const R4 &C) {
        int h[nv];
        memset(h, 0xff, sizeof(h));
        for (int a : C) {
            h[a / 3] = a % 3;
            h[neg(a / 3)] = (3 - a % 3) % 3;
        }
        for (int i : A) {
            for (int j : B) {
                int p = i / 3, q = j / 3;
                if (dot(p % 81, q / 81) != dot(q % 81, p / 81)) {
                    continue;
                }
                for (int a : {1, 2}) {
                    int r = sum(p, q, a);
                    if (h[r] < 0) {
                        continue;
                    }
                    for (int s = 0; s < 3; s++) {
                        if (s != i % 3) {
                            for (int t = 0; t < 3; t++) {
                                if (t != j % 3 && (s + t * a) % 3 != h[r]) {
                                    Plane pl{p, s, q, t};
                                    auto w = pl.decode(l.v);

                                    Secants u(b, w, l.k - 3);
                                    if (u.cap > l.k - 3) {
                                        return true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        return false;
    }
    bool impossible(const Prefix &prefix, const Ray &x) {
        R4 g[5];
        for (int i = 0; i < 4; i++) {
            g[i] = prefix.item[i]->code;
        }
        g[4] = l.code(x);
        for (int i = 0; i < 5; i++) {
            for (int j = i + 1; j < 5; j++) {
                for (int k = j + 1; k < 5; k++) {
                    if (excludes(g[i], g[j], g[k])) {
                        return true;
                    }
                }
            }
        }
        return false;
    }
    void visit(const Prefix &prefix) {
        int n = prefix.n;
        prefix.next([&](const Ray &x, const Choice4 &v) {
            if (n == 0 && !first.fresh(l.sym, {l.code(x)})) {
                return;
            }
            if (n == 1 && !second.fresh(l.sym, {prefix.item[0]->code, l.code(x)})) {
                return;
            }
            if (n == 2 &&
                !third.fresh(l.sym, {prefix.item[0]->code, prefix.item[1]->code, l.code(x)})) {
                return;
            }
            paths[n]++;
            if (n == 4) {
                if (!impossible(prefix, x)) {
                    cerr << "unresolved";
                    for (auto a : prefix.item) {
                        cerr << " " << a->x.id;
                    }
                    cerr << " " << x.id << endl;
                    abort();
                }
                witnesses++;
                return;
            }
            Fixed f(l, x);
            Prefix z = prefix;
            z.push(f, v);
            if (z.r < l.r) {
                reduced++;
            }
            visit(z);
            if (n == 1 && paths[n] % 5 == 0) {
                cout << "pairs " << paths[n] << " triples " << paths[2] << " fourth " << paths[3]
                     << " fifth " << paths[4] << endl;
            }
        });
    }
    void run() {
        Prefix p(l);
        visit(p);
        assert(witnesses == paths[4]);
        cout << "High anchors, ordered pairs and triples: " << ssize(first.seen) << " "
             << ssize(second.seen) << " " << ssize(third.seen) << endl;
        cout << "Prefixes visited:";
        for (int z : paths) {
            cout << " " << z;
        }
        cout << endl;
        cout << "Dimension drops: " << reduced << ", final obstructions: " << witnesses << endl;
    }
};
} // namespace trit
