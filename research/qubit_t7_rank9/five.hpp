// Five copies. Extend each four-term parity cover to the other half.
#pragma once
#include "catalog.hpp"

namespace face::five {
using Digits = array<int, 16>;
using Options = vector<Digits>;
constexpr int alphabet[5] = {0, 1, imag_unit, prime - 1, prime - imag_unit};

Options translates(const Ket &v) {
    set<Ket> rays;
    for (int p = 0; p < 256; p++) {
        auto image = act(p, v);
        assert(normalize(image));
        rays.insert(std::move(image));
    }
    assert(rays.size() == 16);
    Options result(1); // The other slice may vanish.
    for (const Ket &r : rays)
        for (int u : units) {
            Digits a;
            for (int i = 0; i < 16; i++) {
                int y = mul(r[i], u);
                int k = 0;
                while (k < 5 && alphabet[k] != y)
                    k++;
                assert(k < 5);
                a[i] = k;
            }
            result.push_back(a);
        }
    assert(result.size() == 65);
    return result;
}

bool one_ray(const Plane &t) {
    Ket v = t[0];
    if (!normalize(v)) {
        v = t[1];
        if (!normalize(v))
            return true;
    }
    int j = first(v);
    for (const Ket &w : t)
        for (int i = 0; i < 16; i++)
            if (w[i] != mul(w[j], v[i]))
                return false;
    const auto &rays = dictionary(4);
    return binary_search(rays.begin(), rays.end(), v);
}

int det(Scalar a, Scalar b) {
    return sub(mul(a[0], b[1]), mul(a[1], b[0]));
}

struct Lift {
    array<Options, 4> list;
    Scalar contributions[4][5];
    Coefficients coefficients;
    int64_t passed = 0;

    Lift(const Cover &row, const Plane &base) : coefficients(solve(base, row)) {
        for (int i = 0; i < 4; i++) {
            list[i] = translates(dictionary(4)[row[i]]);
            for (int j = 0; j < 5; j++)
                contributions[i][j] = times(alphabet[j], coefficients[i]);
        }
    }

    Plane remainder(const Plane &other, const array<int, 4> &selected) const {
        auto r = other;
        for (int i = 0; i < 4; i++) {
            const auto &a = list[i][selected[i]];
            for (int y = 0; y < 16; y++)
                put(r, y, minus_pair(at(r, y), contributions[i][a[y]]));
        }
        return r;
    }

    bool search(const Plane &other, const array<int, 4> *wanted = nullptr) {
        // A determinant kills either of the last two terms. After fixing
        // the first two translates this gives independent tests for the
        // other two. Nonzero entries must have one common fourth power.
        int table[2][16][125];
        for (int j : {0, 1})
            for (int y = 0; y < 16; y++)
                for (int k = 0; k < 125; k++) {
                    Scalar x = at(other, y);
                    x = minus_pair(x, contributions[0][k / 25]);
                    x = minus_pair(x, contributions[1][k / 5 % 5]);
                    x = minus_pair(x, contributions[2 + j][k % 5]);
                    table[j][y][k] = power(det(x, coefficients[3 - j]), 4);
                }
        for (int a = 0; a < 65; a++)
            for (int b = 0; b < 65; b++) {
                Digits left;
                for (int y = 0; y < 16; y++)
                    left[y] = 25 * list[0][a][y] + 5 * list[1][b][y];
                int keep[2][65], count[2] = {};
                for (int j : {0, 1}) {
                    for (int c = 0; c < 65; c++) {
                        const auto &right = list[2 + j][c];
                        int common = 0, y = 0;
                        for (; y < 16; y++) {
                            int value = table[j][y][left[y] + right[y]];
                            if (value && common && value != common)
                                break;
                            if (value)
                                common = value;
                        }
                        if (y == 16)
                            keep[j][count[j]++] = c;
                    }
                    if (!count[j])
                        break;
                }
                for (int i = 0; i < count[0]; i++)
                    for (int j = 0; j < count[1]; j++) {
                        array<int, 4> index{a, b, keep[0][i], keep[1][j]};
                        ++passed;
                        if (one_ray(remainder(other, index)) && (!wanted || *wanted == index))
                            return true;
                    }
            }
        return false;
    }

    void control() {
        const array<int, 4> index{0, 7, 23, 52};
        auto example = blank(16);
        const auto &ray = dictionary(4).back();
        for (int y = 0; y < 16; y++) {
            auto x = times(ray[y], {7, 11});
            for (int i = 0; i < 4; i++) {
                auto a = times(alphabet[list[i][index[i]][y]], coefficients[i]);
                for (int j = 0; j < 2; j++)
                    x[j] = add(x[j], a[j]);
            }
            put(example, y, x);
        }
        assert(search(example, &index));
        passed = 0;
    }
};

void exclude(const Parities &p) {
    for (int b : {0, 1}) {
        int64_t count = 0;
        for (const auto &row : p.lists[b]) {
            Lift lift(row, p.targets[b]);
            if (&row == &p.lists[b].front())
                lift.control();
            assert(!lift.search(p.targets[1 - b]));
            count += lift.passed;
        }
        assert(count == (b ? 3735345 : 21424));
        cout << "Five copies, parity " << b << ": " << count
             << " assignments passed both determinant tests, no lift." << endl;
    }
}

} // namespace face::five
