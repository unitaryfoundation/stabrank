// Weighted terms in Bell coordinates. Retain the scale of the whole sum.
#pragma once
#include "catalog.hpp"

namespace face {
using Key = pair<Labels, Scalar>;

// For c = c0 + c1 z write c/z = u conjugate(z) + v. The six projective
// values of v/u come in the pairs {0,infinity}, {1,-1}, {i,-i}.
int color(int u, int v) {
    assert(u || v);
    if (!u || !v)
        return 0;
    if (mul(u, u) == mul(v, v))
        return 1;
    assert(add(mul(u, u), mul(v, v)) == 0);
    return 2;
}

// Each unsigned group gets just one color. Each triple uses all three.
// Multiplication by (1+z^2)/(1-z^2) cycles the colors.
void color_test(const Covers &rows) {
    map<Labels, int> groups;
    set<Scalar> directions;
    for (const Cover &row : rows) {
        auto c = solve(tensor(8), row);
        int used = 0;
        for (int j = 0; j < 3; j++) {
            int u = c[j][0], v = add(c[j][1], mul(sub(1, imag_unit), u));
            int a = color(u, v);
            used |= 1 << a;
            directions.insert(times(inverse(u ? u : v), {u, v}));
            auto g = unsigned_group(dictionary(3)[row[j]]);
            assert(groups.emplace(g, a).first->second == a);
            int iu = mul(imag_unit, u);
            assert(color(add(v, iu), sub(v, iu)) == (a + 1) % 3);
        }
        assert(used == 7);
    }
    assert(directions.size() == 6 && groups.size() == 108);
}

// On two measured pairs in odd total parity there are two scales,
// 2 z (1+z^2) and 2 z (1-z^2).
void opposite_scales(const Covers &rows) {
    array<set<Key>, 2> all;
    for (int a : {0, 1}) {
        auto t = blank(8);
        for (int y = 0; y < 8; y++) {
            auto b = z_power(bits(y) + 1), c = z_power(bits(y) + 3);
            put(t, y, times(2, minus_pair(b, times(a ? 1 : prime - 1, c))));
        }
        for (const auto &row : rows) {
            auto c = solve(t, row);
            for (int j = 0; j < 3; j++)
                all[a].emplace(unsigned_group(dictionary(3)[row[j]]), phase_class(c[j]));
        }
        assert(all[a].size() == 216);
    }
    for (const auto &key : all[0])
        assert(!all[1].count(key));
    cout << "Three copies: 72 triples, 108 groups, six directions, three colors. "
            "The two sets of 216 weighted keys are disjoint."
         << endl;
}

namespace bell {
struct Term {
    int id;
    Scalar c;
    Key key;
    Term(int ray, Scalar weight)
        : id(ray), c(weight), key{unsigned_group(dictionary(4)[id]), phase_class(c)} {}
};
using Row = vector<Term>;
using List = vector<Row>;

// s=0,1,2 respectively denotes (a,b)=(0,0),(1,0),(0,1).
// First four bits have parity h. The last bit of y is the seventh bit.
int first_block(int h, int y) {
    return 2 * (y & 7) + (parity(y & 7) ^ h);
}
int place(int h, int y, int b, int x) {
    return first_block(h, y) + 16 * x + 32 * (x ^ b) + 64 * (y >> 3);
}
Plane target(int h, int s) {
    auto t = blank(16);
    for (int y = 0; y < 16; y++) {
        auto r = z_power(bits(place(h, y, s == 2, 0)));
        auto w = z_power(bits(place(h, y, s == 2, 1)));
        put(t, y, minus_pair(r, times(s == 1 ? 1 : prime - 1, w)));
    }
    return t;
}
List catalogue(const Parities &p, int h, int s) {
    auto t = target(h, s);
    Basis b(t);
    assert(b.rank() == 2);
    for (const auto &v : p.targets[h])
        assert(!b.insert(v));
    List result;
    for (const auto &cover : p.lists[h]) {
        auto c = solve(t, cover);
        Row row;
        for (int i = 0; i < 4; i++)
            row.emplace_back(cover[i], c[i]);
        result.push_back(std::move(row));
    }
    return result;
}

// Invert the Bell transform, omitting a common factor of 1/2.
void embed(Plane &v, const Term &a, int h, int s) {
    const Ket &r = dictionary(4)[a.id];
    for (int y = 0; y < 16; y++)
        for (int x = 0; x < 2; x++) {
            int j = place(h, y, s == 2, x);
            auto c = times(r[y], a.c);
            for (int k = 0; k < 2; k++)
                v[k][j] = (x && s == 1) ? sub(v[k][j], c[k]) : add(v[k][j], c[k]);
        }
}

using Order = array<int, 4>;
using Two = array<Key, 2>;
struct Entry {
    int row;
    Order perm;
    Two second;
};
using Index = map<Two, vector<Entry>>;

// The two pairs in each row go to the two other sectors. Order the two
// terms of a pair at its first appearance only.
Index index_rows(const List &rows, int s) {
    Index out;
    for (int i = 0; i < int(rows.size()); i++) {
        const Row &r = rows[i];
        Order a{0, 1, 2, 3};
        do {
            if (s == 0 && a[0] > a[1])
                continue;
            if (s != 2 && a[2] > a[3])
                continue;
            Two first{r[a[0]].key, r[a[1]].key};
            Two second{r[a[2]].key, r[a[3]].key};
            out[first].push_back({i, a, second});
        } while (next_permutation(a.begin(), a.end()));
    }
    return out;
}

void check_six(const array<List, 3> &rows, const array<int, 3> &h, const array<Entry, 3> &choice,
               int p) {
    Plane sum = blank(D);
    vector<Labels> groups;
    for (int i = 0; i < 3; i++)
        for (int j = i + 1; j < 3; j++)
            for (int a : {0, 1}) {
                // Sectors 0 and 1 use their first pair together.
                // Sector 2 uses its first pair with 0 and its second with 1.
                const auto &left = choice[i];
                const auto &right = choice[j];
                const auto &r = rows[i][left.row][left.perm[(j == 1 ? 0 : 2) + a]];
                const auto &t = rows[j][right.row][right.perm[(i == 0 ? 0 : 2) + a]];
                assert(r.key == t.key);
                Plane v = blank(D);
                embed(v, r, h[i], i);
                embed(v, t, h[j], j);
                for (int k = 0; k < 2; k++)
                    accumulate_scaled(sum[k], 1, v[k]);
                const auto &component = first(v[0]) < D ? v[0] : v[1];
                Labels g = checks(component);
                assert(g.size() == D && find(g.begin(), g.end(), p) != g.end());
                for (int u : g)
                    for (const auto &part : v)
                        assert(act(u, part) == part);
                sort(g.begin(), g.end());
                groups.push_back(std::move(g));
            }
    for (int j = 0; j < D; j++) {
        Scalar wanted = exponent(p, j, D) ? Scalar{} : times(2, z_power(bits(j)));
        assert(at(sum, j) == wanted);
    }
    // Count physical checks, including p. Three independent common checks
    // modulo p force a common check on three original columns.
    for (int i = 0; i < 6; i++)
        for (int j = 0; j < i; j++)
            for (int k = 0; k < j; k++) {
                int n = 0;
                for (int u : groups[i])
                    if (binary_search(groups[j].begin(), groups[j].end(), u) &&
                        binary_search(groups[k].begin(), groups[k].end(), u))
                        ++n;
                if (n >= 16)
                    return;
            }
    assert(false);
}

void exclude(const Parities &parities, int w, int negative) {
    int p = zz(w) + negative * sign_bit;
    array<int, 3> h{negative, negative, negative ^ (w == 6)};
    array<List, 3> rows;
    array<Index, 3> index;
    for (int s = 0; s < 3; s++) {
        rows[s] = catalogue(parities, h[s], s);
        index[s] = index_rows(rows[s], s);
    }
    int matches = 0;
    for (const auto &[key, firsts] : index[0]) {
        auto q = index[1].find(key);
        if (q == index[1].end())
            continue;
        for (const auto &a : firsts) {
            auto t = index[2].find(a.second);
            if (t == index[2].end())
                continue;
            for (const auto &b : q->second)
                for (const auto &c : t->second)
                    if (b.second == c.second) {
                        check_six(rows, h, {a, b, c}, p);
                        matches++;
                    }
        }
    }
    assert(matches == (w == 4 && negative ? 576 : 0));
    cout << "Bell sectors at " << show(p) << ": " << matches << " matches, no lift." << endl;
}
} // namespace bell
} // namespace face
