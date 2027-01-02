// Incidence of the checks supported on the four measured sites.
#pragma once
#include "spin.hpp"

namespace face::local {
using Mask = int;
using Pattern = array<Mask, 6>;

bool contains(const Labels &g, int a) {
    return binary_search(g.begin(), g.end(), a);
}
int common(const Labels &a, const Labels &b) {
    int n = 0;
    for (int x : a)
        n += int(contains(b, x));
    return n;
}

// Enumerate even signed subgroups in the code fixed by p, including identity.
vector<Labels> groups(int p) {
    Labels candidates;
    for (int a : even_words())
        if (a && first_four(a) && commute(a, p, D) && representative(p, a) == a)
            candidates.push_back(a);
    assert(candidates.size() == 35);
    set<Labels> layer{{0}};
    vector<Labels> all;
    for (int k = 0; k <= 3; k++) {
        constexpr int counts[] = {1, 70, 420, 240};
        assert(int(layer.size()) == counts[k]);
        set<Labels> next;
        for (const auto &g : layer) {
            all.push_back(g);
            for (int x : candidates) {
                if (contains(g, x) || contains(g, opposite(x)))
                    continue;
                if (!all_of(g.begin(), g.end(), [&](int a) { return commute(x, a, D); }))
                    continue;
                for (int y : {x, opposite(x)}) {
                    Labels v = g;
                    for (int a : g)
                        v.push_back(representative(p, prod(a, y)));
                    sort(v.begin(), v.end());
                    assert(adjacent_find(v.begin(), v.end()) == v.end());
                    next.insert(std::move(v));
                }
            }
        }
        layer = std::move(next);
    }
    assert(layer.empty() && all.size() == 731);
    return all;
}

struct Group {
    Labels labels;
    Mask good;
};

// Store only membership in the list of checks which may repeat. The union
// of the good flags is a relaxation, resolved in the last pass.
struct Shape {
    Mask have = 0, possible = 0;
    vector<Group> choices;
};
struct Search {
    int p, m;
    Labels checks;
    vector<Mask> in_fixed;
    vector<Shape> shapes;
    vector<vector<unsigned char>> compatible;
    Pattern selected{};
    int coarse = 0;
    int64_t leaves = 0;
    int survivors = 0;

    explicit Search(int first, const LocalTable &table) : p(first), m(int(table.size())) {
        for (const auto &[t, fixed] : table)
            checks.push_back(t);
        assert(m == (p < sign_bit ? 4 : 14));
        in_fixed.resize(m);
        for (int i = 0; i < m; i++)
            for (int j = 0; j < m; j++) {
                if (contains(table.at(checks[i]), checks[j]))
                    in_fixed[i] |= 1 << j;
            }
        map<Mask, Shape> by_mask;
        for (const auto &g : groups(p)) {
            Mask have = 0, good = 0;
            for (int i = 0; i < m; i++) {
                int t = checks[i], q = opposite(t);
                if (contains(g, t)) {
                    have |= 1 << i;
                    continue;
                }
                const auto &fixed = table.at(t);
                int n = common(g, fixed);
                if (n == (int)fixed.size() || (!contains(g, q) && n >= 4))
                    good |= 1 << i;
            }
            auto &shape = by_mask[have];
            shape.have = have;
            shape.possible |= good;
            shape.choices.push_back({g, good});
        }
        for (auto &[key, v] : by_mask)
            shapes.push_back(std::move(v));
        int size = int(shapes.size());
        compatible.assign(size, vector<unsigned char>(size));
        for (int i = 0; i < size; i++)
            for (int j = 0; j < size; j++) {
                int n = 1 + bits(shapes[i].have & shapes[j].have);
                compatible[i][j] = (low(n) == n);
            }
    }

    bool outcome(int k) const {
        int b = 1 << k, n = 0;
        array<const Shape *, 6> r{};
        for (int index : selected)
            if (!(shapes[index].have & b))
                r[n++] = &shapes[index];
        assert(n == 3 || n == 4);
        auto edge = [&](int i, int j) { return (r[i]->have & r[j]->have & in_fixed[k]) != 0; };
        auto good = [&](int i) { return (r[i]->possible & b) != 0; };
        if (n == 3) {
            for (int i = 0; i < 3; i++)
                if (!good(i) || !edge(i, (i + 1) % 3))
                    return false;
            return true;
        }
        for (int i = 1; i <= 3; i++) {
            int j = i % 3 + 1, l = 6 - i - j;
            if (edge(0, i) && edge(j, l) && ((good(0) && good(i)) || (good(j) && good(l))))
                return true;
        }
        return false;
    }

    void assess(Mask repeated, Mask triple) {
        ++leaves;
        // A label seen twice gives one pair, a label seen three times gives three.
        if (bits(repeated) + 2 * bits(triple) < 5)
            return;
        for (Mask a = repeated; a; a -= low(a))
            if (!outcome(log_size(low(a))))
                return;
        for (int i = 0; i < 6; i++)
            for (int j = 0; j < i; j++) {
                Mask common_pair = shapes[selected[i]].have & shapes[selected[j]].have;
                for (int l = 0; l < j; l++)
                    if (bits(common_pair & shapes[selected[l]].have) >= 7)
                        return;
            }
        ++coarse;
        finish(selected, repeated, triple);
    }

    // Choose a nondecreasing list with repetitions. The three masks record
    // occurrences at least once, at least twice and at least three times.
    void choose(int i, int start, Mask used, Mask repeated, Mask triple) {
        if (i == 6) {
            assess(repeated, triple);
            return;
        }
        for (int j = start; j < int(shapes.size()); j++) {
            Mask a = shapes[j].have;
            if (triple & a)
                continue;
            bool ok = true;
            for (int h = 0; h < i; h++)
                if (!compatible[j][selected[h]])
                    ok = false;
            if (!ok)
                continue;
            selected[i] = j;
            choose(i + 1, j, used | a, repeated | (used & a), triple | (repeated & a));
        }
    }

    // Restore the complete subgroup for each shape. No label outside the
    // permitted set may repeat. At most two of four survivors can be bad.
    bool refine(const Pattern &row, int i, Mask repeated, Mask triple, Mask bad, Mask twice,
                array<const Group *, 6> &chosen) const {
        if (i == 6)
            return true;
        const auto &s = shapes[row[i]];
        for (const Group &g : s.choices) {
            Mask fail = repeated & ~(s.have | g.good);
            if (fail & (triple | twice))
                continue;
            bool valid = true;
            for (int j = 0; j < i; j++) {
                int n = common(g.labels, chosen[j]->labels);
                if (n != 1 + bits(s.have & shapes[row[j]].have))
                    valid = false;
            }
            if (!valid)
                continue;
            chosen[i] = &g;
            if (refine(row, i + 1, repeated, triple, bad | fail, twice | (bad & fail), chosen))
                return true;
        }
        return false;
    }

    void finish(const Pattern &row, Mask repeated, Mask triple) {
        array<const Group *, 6> chosen{};
        if (!refine(row, 0, repeated, triple, 0, 0, chosen))
            return;
        ++survivors;
        assert(p == opposite(zz(4)) && bits(repeated) == 4 && triple == repeated);
        set<Mask> pairs;
        for (int i : row) {
            Mask h = shapes[i].have & repeated;
            assert(bits(h) == 2 && pairs.insert(h).second);
        }
        set<int> actual;
        for (int i = 0; i < m; i++)
            if (repeated >> i & 1)
                actual.insert(checks[i]);
        for (int j = 1; j <= 3; j++) {
            int pair = 1 | (1 << j);
            set<int> expected;
            for (int x : {pair, 15 ^ pair}) {
                expected.insert(representative(p, x));
                expected.insert(representative(p, x + D * x));
            }
            if (expected == actual)
                return;
        }
        assert(false);
    }

    void run() {
        choose(0, 0, 0, 0, 0);
        assert(shapes.size() == (p < sign_bit ? 10 : 75));
        assert(leaves == (p < sign_bit ? 986 : 130010842));
        cout << show(p) << "  " << shapes.size() << " shapes, " << leaves << " visits, " << coarse
             << " multisets, " << survivors << " after restoring the groups." << endl;
        assert(coarse == (p < sign_bit ? 7 : 64));
        assert(survivors == (p < sign_bit ? 0 : 12));
    }
};

void check(const Census &census) {
    for (int p : {zz(4), opposite(zz(4))})
        Search(p, census.local.at(p)).run();
}

} // namespace face::local
