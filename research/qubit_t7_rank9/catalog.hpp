// Stabilizer dictionaries and covers of a two-dimensional target.
#pragma once
#include "algebra.hpp"

namespace face {
using Rays = vector<Ket>;
using Cover = vector<int>;
using Covers = vector<Cover>;

Rays build_dictionary(int n) {
    assert(n >= 1 && n <= 4);
    int d = 1 << n;
    Rays rays;
    for (int pivots = 0; pivots < d; pivots++) {
        vector<pair<int, int>> free_entries;
        vector<int> basis;
        for (int p = 1; p < d; p *= 2)
            if (pivots & p) {
                for (int q = 2 * p; q < d; q *= 2)
                    if (!(pivots & q))
                        free_entries.emplace_back(int(basis.size()), q);
                basis.push_back(p);
            }
        int k = int(basis.size());
        for (int w = 0; w < (1 << free_entries.size()); w++) {
            auto rows = basis;
            for (int j = 0; j < int(free_entries.size()); j++)
                if (w >> j & 1) {
                    auto [r, b] = free_entries[j];
                    rows[r] |= b;
                }
            vector<int> points{0};
            for (int b : rows) {
                int size = int(points.size());
                for (int j = 0; j < size; j++)
                    points.push_back(points[j] ^ b);
            }
            // Every translate has one representative zero on the pivots.
            for (int g = 0; g < (1 << (2 * k + k * (k - 1) / 2)); g++) {
                vector<int> values;
                for (int v = 0; v < (1 << k); v++) {
                    int e = 0, t = g;
                    for (int i = 0; i < k; i++) {
                        if ((v >> i) & 1)
                            e += t & 3;
                        t >>= 2;
                    }
                    for (int i = 0; i < k; i++)
                        for (int j = 0; j < i; j++) {
                            if ((v >> i) & (v >> j) & 1)
                                e += 2 * (t & 1);
                            t >>= 1;
                        }
                    values.push_back(units[e & 3]);
                }
                for (int a = 0; a < d; a++)
                    if (!(a & pivots)) {
                        Ket v(d);
                        for (int j = 0; j < (1 << k); j++)
                            v[a ^ points[j]] = values[j];
                        assert(normalize(v));
                        rays.push_back(std::move(v));
                    }
            }
        }
    }
    sort(rays.begin(), rays.end());
    assert(adjacent_find(rays.begin(), rays.end()) == rays.end());
    constexpr int sizes[] = {1, 6, 60, 1080, 36720};
    assert(int(rays.size()) == sizes[n]);
    return rays;
}

const Rays &dictionary(int n) {
    static map<int, Rays> cache;
    auto [it, fresh] = cache.try_emplace(n);
    if (fresh)
        it->second = build_dictionary(n);
    return it->second;
}

// Hashing is only an index. All groupings compare the full field vectors.
struct KetHash {
    size_t operator()(const Ket &v) const {
        uint64_t h = 17;
        for (int a : v)
            h = (h ^ unsigned(a)) * 1099511628211ULL;
        return size_t(h);
    }
};
using Buckets = unordered_map<Ket, vector<int>, KetHash>;
struct Fibres {
    vector<int> inside;
    Buckets outside;
    Fibres(const Plane &t, const Rays &rays) {
        Basis b(t);
        assert(b.rank() == 2);
        for (int i = 0; i < int(rays.size()); i++) {
            Ket r = rays[i];
            b.reduce(r);
            if (normalize(r))
                outside[std::move(r)].push_back(i);
            else
                inside.push_back(i);
        }
    }
};

// A span of at most three columns has at most one dimension left modulo
// the target plane. A rank drop of the target itself is retained.
bool possible_three(const Plane &t) {
    if (Basis(t).rank() < 2)
        return true;
    const auto &rays = dictionary(log_size(int(t[0].size())));
    Fibres f(t, rays);
    Basis a;
    for (int i : f.inside)
        a.insert(rays[i]);
    if (a.rank() >= 2)
        return true;
    for (const auto &[point, ids] : f.outside) {
        if (int(ids.size()) + a.rank() < 3)
            continue;
        Basis b = a;
        for (int i : ids)
            if (b.insert(rays[i]) && b.rank() == 3)
                return true;
    }
    return false;
}

Covers triples() {
    const auto &rays = dictionary(3);
    Fibres f(tensor(8), rays);
    assert(f.inside.empty());
    Covers result;
    for (const auto &[point, ids] : f.outside) {
        if (ids.size() < 3)
            continue;
        assert(ids.size() == 3);
        Basis b;
        for (int i : ids)
            assert(b.insert(rays[i]));
        result.push_back(ids);
    }
    sort(result.begin(), result.end());
    assert(result.size() == 72);
    return result;
}

const vector<Labels> &groups_four() {
    static const auto groups = []() {
        vector<Labels> result;
        for (const auto &v : dictionary(4)) {
            result.push_back(checks(v));
            assert(result.back().size() == 16);
        }
        return result;
    }();
    return groups;
}

struct Vocabulary {
    vector<int> ids;
    int count = 0;
    explicit Vocabulary(const Plane &t) {
        assert(t[0].size() == 16 && !possible_three(t));
        array<bool, 512> allowed{};
        allowed[0] = true;
        for (int p = 1; p < 512; p++)
            if (p != 256) {
                allowed[p] = possible_three(slice(t, p ^ 256));
                count += int(allowed[p]);
            }
        const auto &groups = groups_four();
        for (int i = 0; i < int(groups.size()); i++) {
            const auto &g = groups[i];
            if (all_of(g.begin(), g.end(), [&](int p) { return allowed[p]; }))
                ids.push_back(i);
        }
    }
};

// Anchor at the smallest selected index. In the second quotient we must
// include the zero fibre together with each nonzero projective fibre.
Covers quartets(const Plane &t, const Vocabulary &vocab) {
    const auto &rays = dictionary(4);
    const auto &ids = vocab.ids;
    Basis b(t);
    assert(b.rank() == 2);
    Rays q;
    for (int i : ids) {
        Ket v = rays[i];
        b.reduce(v);
        assert(normalize(v));
        q.push_back(std::move(v));
    }
    Covers result;
    for (int i = 0; i < int(ids.size()); i++) {
        int lead = first(q[i]);
        vector<int> common;
        Buckets cells;
        cells.reserve(ids.size() - i);
        for (int j = i + 1; j < int(ids.size()); j++) {
            Ket v = q[j];
            accumulate_scaled(v, sub(0, v[lead]), q[i]);
            if (normalize(v))
                cells[std::move(v)].push_back(ids[j]);
            else
                common.push_back(ids[j]);
        }
        for (auto &[key, c] : cells) {
            if (c.size() + common.size() < 3)
                continue;
            c.insert(c.end(), common.begin(), common.end());
            sort(c.begin(), c.end());
            for (int k = 2; k < int(c.size()); k++)
                for (int j = 1; j < k; j++)
                    for (int h = 0; h < j; h++) {
                        Cover row{ids[i], c[h], c[j], c[k]};
                        Basis a;
                        for (int v : row)
                            a.insert(rays[v]);
                        if (a.rank() == 4)
                            result.push_back(std::move(row));
                    }
        }
    }
    sort(result.begin(), result.end());
    assert(adjacent_find(result.begin(), result.end()) == result.end());
    return result;
}

// Both right hand sides are solved at once. Check every reconstructed entry.
using Coefficients = vector<Scalar>;
Coefficients solve(const Plane &t, const Cover &row) {
    const int d = int(t[0].size()), k = int(row.size());
    const auto &rays = dictionary(log_size(d));
    vector<Ket> m(d, Ket(k + 2));
    for (int i = 0; i < d; i++) {
        for (int j = 0; j < k; j++)
            m[i][j] = rays[row[j]][i];
        for (int j = 0; j < 2; j++)
            m[i][k + j] = t[j][i];
    }
    for (int j = 0; j < k; j++) {
        int i = j;
        while (i < d && !m[i][j])
            ++i;
        assert(i < d);
        if (i != j)
            swap(m[i], m[j]);
        int a = inverse(m[j][j]);
        for (int &x : m[j])
            x = mul(x, a);
        for (int r = 0; r < d; r++)
            if (r != j)
                accumulate_scaled(m[r], sub(0, m[r][j]), m[j]);
    }
    Coefficients c;
    auto sum = blank(d);
    for (int j = 0; j < k; j++) {
        c.push_back({m[j][k], m[j][k + 1]});
        assert(c.back() != Scalar{});
        for (int h = 0; h < 2; h++)
            accumulate_scaled(sum[h], c[j][h], rays[row[j]]);
    }
    assert(sum == t);
    return c;
}

struct Parities {
    array<Plane, 2> targets;
    array<Covers, 2> lists;
    Parities() {
        for (int b = 0; b <= 1; b++) {
            auto &t = targets[b];
            t = slice(tensor(32), 15 * 32 + b * 1024);
            Vocabulary v(t);
            assert(v.count == (b ? 434 : 304) && v.ids.size() == (b ? 4068 : 234));
            lists[b] = quartets(t, v);
            assert(lists[b].size() == (b ? 1089 : 24));
            cout << "Parity " << b << ": " << v.ids.size() << " rays, " << lists[b].size()
                 << " quartets." << endl;
        }
    }
};
} // namespace face
