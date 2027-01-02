// Integer expectations of even Paulis after one and two measurements.
#pragma once
#include "catalog.hpp"

namespace face {
const Labels &even_words() {
    static const Labels labels = [] {
        Labels v;
        for (int p = 0; p < sign_bit; p++)
            if (!(weight(p, D) & 1))
                v.push_back(p);
        assert(v.size() == 8128);
        return v;
    }();
    return labels;
}
int moment(int a) {
    constexpr int positive[] = {27, 9, 3, 1};
    int w = weight(a, D);
    assert(!(w & 1));
    return (a < sign_bit ? 1 : -1) * positive[w / 2];
}

struct Table {
    Labels group, reps, extra;
    array<int, sign_bit> values;
    int total = 0;

    int reduce(int a) const {
        int best = a;
        for (int b : group) {
            int c = prod(a, b);
            if (word(c, D) < word(best, D))
                best = c;
        }
        return best;
    }
    int get(int a) const { return a < sign_bit ? values[a] : -values[a - sign_bit]; }

    explicit Table(const Labels &generators) : group(generated(generators)) {
        for (int g : group)
            total += moment(g);
        assert(total > 0);
        int squares = 0;
        for (int u : even_words()) {
            bool keep = true;
            for (int g : generators)
                if (!commute(u, g, D)) {
                    keep = false;
                    break;
                }
            if (!keep || reduce(u) != u)
                continue;
            int a = 0;
            for (int g : group)
                a += moment(prod(u, g));
            assert(-total <= a && a <= total);
            for (int g : group) {
                int y = prod(u, g);
                values[word(y, D)] = y < sign_bit ? a : -a;
            }
            reps.push_back(u);
            squares += a * a;
            if (u && std::abs(a) == total)
                extra.push_back(a < 0 ? opposite(u) : u);
        }
        int d = D / int(group.size());
        assert(int(reps.size()) == d * (d - 1) / 2);
        assert(get(0) == total && squares == d / 2 * total * total);
    }

    // Which outcomes could leave a stabilizer spin line?
    Labels pair_outcomes() const {
        assert(group.size() == 4 && extra.empty());
        Labels list;
        for (int r : reps)
            if (r) {
                bool plus = true, minus = true;
                for (int u : reps)
                    if (commute(u, r, D)) {
                        int a = get(u), b = get(prod(u, r));
                        if (a + b && std::abs(a + b) != total + get(r))
                            plus = false;
                        if (a - b && std::abs(a - b) != total - get(r))
                            minus = false;
                        if (!plus && !minus)
                            break;
                    }
                if (plus)
                    list.push_back(r);
                if (minus)
                    list.push_back(opposite(r));
            }
        return list;
    }

    // Opposite signs of three common checks on the two survivors.
    bool has_triangle(int r, const Labels &list) const {
        Labels partners;
        for (int s : list)
            if (word(r, D) != word(s, D) && commute(r, s, D) &&
                total + get(r) + get(s) + get(prod(r, s)) == 0)
                partners.push_back(s);
        for (int a : partners)
            for (int b : partners)
                if (a < b && word(a, D) != word(b, D) && commute(a, b, D)) {
                    int c = opposite(reduce(prod(a, b)));
                    if (find(partners.begin(), partners.end(), c) != partners.end())
                        return true;
                }
        return false;
    }

    bool possible_four() const {
        auto list = pair_outcomes();
        while (list.size() >= 5) {
            Labels next;
            for (int r : list)
                if (has_triangle(r, list))
                    next.push_back(r);
            if (next.size() == list.size())
                return true;
            list = std::move(next);
        }
        return false;
    }
};

Plane measured(int p, int q) {
    Plane v = tensor(D);
    for (int a : {p, q})
        for (auto &u : v)
            accumulate_scaled(u, 1, act(a, u));
    assert(Basis(v).rank() == 2);
    return v;
}

// Equal row spaces give identical cover tests in the same coordinates.
Plane row_space(const Plane &t) {
    Basis a(t);
    assert(a.rank() == 2);
    accumulate_scaled(a.rows[0], sub(0, a.rows[0][a.columns[1]]), a.rows[1]);
    if (a.columns[0] > a.columns[1])
        swap(a.rows[0], a.rows[1]);
    return {a.rows[0], a.rows[1]};
}

struct EmptyLists {
    set<Plane> seen;
    void exclude(const Table &h, int p, int q) {
        assert(h.extra.size() == 1);
        auto v = measured(p, q);
        int s = h.extra.front();
        for (const auto &u : v)
            assert(act(s, u) == u);
        Plane t = row_space(coordinates(v, generated({p, q, s})));
        if (seen.insert(t).second) {
            Vocabulary vocab(t);
            assert(vocab.ids.empty());
        }
    }
};

bool first_four(int p) {
    return !((flip(p, D) | mask_z(p, D)) & 112);
}

// For weight four the pair lies on two untouched sites. For weight six
// it lies inside the measured set and has two equal letters.
bool bell_label(int w, int a) {
    if (a < sign_bit || weight(a, D) != 2)
        return false;
    int sites = flip(a, D) | mask_z(a, D);
    if (w == 4)
        return !(sites & 15);
    if (w != 6 || (sites & 64))
        return false;
    return !flip(a, D) || !mask_z(a, D) || flip(a, D) == mask_z(a, D);
}

using LocalTable = map<int, Labels>;
struct Census {
    map<int, LocalTable> local;
    EmptyLists reduction;

    void record(int p, int q, const Table &h) {
        assert(first_four(q) && h.extra.size() == 3);
        Labels fixed;
        for (int x : generated({q, h.extra[0], h.extra[1]})) {
            assert(first_four(x) && !(weight(x, D) & 1));
            fixed.push_back(representative(p, x));
        }
        sort(fixed.begin(), fixed.end());
        assert(adjacent_find(fixed.begin(), fixed.end()) == fixed.end());
        assert(binary_search(fixed.begin(), fixed.end(), representative(p, h.extra[2])));
        // The three independent checks, together with p, fix a ray on
        // the first four sites, leaving precisely the untouched tensor.
        auto v = measured(p, q);
        for (int a : fixed)
            for (const auto &u : v)
                assert(act(a, u) == u);
        assert(local[p].emplace(opposite(q), fixed).second);
    }

    void run(int p) {
        int w = weight(p, D);
        assert(p != opposite(zz(2)));
        Table f({p});
        assert(f.extra.empty());
        int tested = 0, triangles = 0, thin = 0, bells = 0, ordinary = 0;
        for (int u : f.reps)
            if (u)
                for (int q : {u, opposite(u)}) {
                    ++tested;
                    Table h({p, q});
                    bool bell = bell_label(w, q) || bell_label(w, prod(p, q));
                    if (bell) {
                        assert(h.extra.size() == 1);
                        ++bells;
                    } else if (h.extra.empty()) {
                        if (!h.possible_four()) {
                            ++triangles;
                            continue;
                        }
                        assert(w == 6);
                        assert(word(q, D) == 63 || word(prod(p, q), D) == 63);
                        ++ordinary;
                    } else if (h.extra.size() == 1) {
                        reduction.exclude(h, p, q);
                        ++thin;
                    } else {
                        assert(w == 4);
                        record(p, q, h);
                    }
                }
        assert(tested == 4030);
        assert(ordinary == (w == 6 ? 2 : 0));
        assert(bells == (w == 4 ? 27 : w == 6 ? 45 : 0));
        assert(thin == (w == 2 ? 90 : w == 4 ? (p < sign_bit ? 15 : 12) : 0));
        int count = int(local[p].size());
        assert(count == (w == 4 ? (p < sign_bit ? 4 : 14) : 0));
        assert(triangles + thin + bells + count + ordinary == tested);
        cout << show(p) << "  " << triangles << "  " << thin << "  " << bells << "  " << count
             << "  " << ordinary << endl;
    }
    Census() {
        cout << "First outcome, excluded by spin, empty vocabulary, Bell, local, other" << endl;
        for (int p : {zz(2), zz(4), opposite(zz(4)), zz(6), opposite(zz(6))})
            run(p);
        assert(reduction.seen.size() == 4);
        cout << "Distinct four-bit planes with empty vocabulary: " << reduction.seen.size()
             << endl;
    }
};

} // namespace face
