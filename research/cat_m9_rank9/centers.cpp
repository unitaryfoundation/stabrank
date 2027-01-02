// Integer measurement-basis enumeration for the nine-site cat.
#ifdef NDEBUG
#error Enable assertions for this computation.
#endif
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <map>
#include <set>
#include <vector>

namespace centers {
using namespace std;
using I = int64_t;
struct Z {
    int a, b;
    Z operator+(Z z) const { return {a + z.a, b + z.b}; }
    Z operator-(Z z) const { return {a - z.a, b - z.b}; }
    Z operator*(Z z) const { return {a * z.a - b * z.b, a * z.b + b * z.a}; }
    Z operator*(int n) const { return {n * a, n * b}; }
    int norm() const { return a * a + b * b; }
};
int wt(int x) {
    return popcount(unsigned(x));
}
int bit(int x) {
    return wt(x) & 1;
}
constexpr Z units[] = {{1, 0}, {0, 1}, {-1, 0}, {0, -1}};

int permuted(int g, int k, const int *p) {
    int value = 0;
    for (int i = 1; i < k; i++) {
        for (int j = 0; j < i; j++) {
            int x = p[i], y = p[j];
            if (x < y) {
                swap(x, y);
            }
            value |= ((g >> (x * (x - 1) / 2 + y)) & 1) << (i * (i - 1) / 2 + j);
        }
    }
    return value;
}

// Only permute vertices within each of two blocks. Sorting by degree
// first leaves permutations of equal-degree vertices to check.
int representative(int g, int k, int split) {
    int p[8] = {}, d[8] = {};
    for (int i = 0; i < k; i++) {
        p[i] = i;
        for (int j = 0; j < i; j++) {
            if (g & (1 << (i * (i - 1) / 2 + j))) {
                d[i]++;
                d[j]++;
            }
        }
    }
    for (int i = 0; i < split; ++i) {
        d[i] -= 9;
    }
    sort(p, p + k, [&](int a, int b) { return d[a] != d[b] ? d[a] < d[b] : a < b; });
    int left[8], right[8], s = 0;
    for (int i = 0; i < k;) {
        int j = i + 1;
        while (j < k && d[p[i]] == d[p[j]]) {
            ++j;
        }
        if (j > i + 1) {
            left[s] = i;
            right[s++] = j;
        }
        i = j;
    }
    int best = permuted(g, k, p);
    for (;;) {
        int j = 0;
        while (j < s && !next_permutation(p + left[j], p + right[j])) {
            ++j;
        }
        if (j == s) {
            break;
        }
        best = min(best, permuted(g, k, p));
    }
    return best;
}
vector<int> graphs(int k, int split) {
    if (k == 0) {
        return {0};
    }
    if (split < 0) {
        vector<int> out;
        for (int g = 0; g < (1 << (k * (k - 1) / 2)); g++) {
            out.push_back(g);
        }
        return out;
    }
    auto p = graphs(k - 1, min(split, k - 1));
    set<int> out;
    for (int v : p) {
        for (int e = 0; e < (1 << (k - 1)); ++e) {
            out.insert(representative(v | (e << ((k - 1) * (k - 2) / 2)), k, split));
        }
    }
    return vector<int>(out.begin(), out.end());
}

void walsh(Z *a, int d) {
    for (int s = 1; s < d; s += s) {
        for (int x = 0; x < d; x += s + s) {
            for (int z = x; z < x + s; z++) {
                auto u = a[z], v = a[z + s];
                a[z] = u + v;
                a[z + s] = u - v;
            }
        }
    }
}

struct Row {
    int k, split, d, u[8], shift[256] = {}, x[256] = {}, edge[256] = {};
    bool read() {
        if (!(cin >> k >> split)) {
            return false;
        }
        assert(4 <= k && k <= 8);
        d = 1 << k;
        for (int i = 0; i < k; i++) {
            cin >> u[i];
            for (int y = 0; y < 1 << i; y++) {
                int j = (1 << i) + y;
                x[j] = x[y] ^ u[i];
                edge[j] = edge[y] ^ (y << (i * (i - 1) / 2));
            }
        }
        for (int i = 0; i < 256 / d; i++) {
            cin >> shift[i];
        }
        assert(cin);
        bool seen[512] = {};
        for (int i = 0; i < 256; i++) {
            int v = x[i % d] ^ shift[i / d];
            assert(0 <= v && v < 512 && !bit(v) && !seen[v]);
            seen[v] = true;
        }
        return true;
    }
};

int counts[8] = {};
void first(const Z *f, int d, int center) {
    int a = f[center].norm();
    if (a < 18 * d) {
        return;
    }
    int b = 0;
    for (int i = 0; i < 256; i++) {
        if (i != center) {
            b = max(b, f[i].norm());
        }
    }
    for (int z = 0; z <= 7; z++) {
        if (a < (18 + 2 * z) * d || b * (153 + z) > (7 + z) * (256 * d - a)) {
            continue;
        }
        counts[z]++;
        auto norm = [&](int i) { return f[center ^ i].norm(); };
        vector<int> peaks;
        for (int i = 1; i < 256; i++) {
            if (norm(i) == b) {
                peaks.push_back(i);
            }
        }
        if (16 * a == 985 * d) {
            assert(16 * b == 169 * d && peaks.size() == 9);
            int total = 0;
            bool present[256] = {};
            present[0] = true;
            for (int x : peaks) {
                total ^= x;
                for (int i = 0; i < 256; i++) {
                    if (present[i]) {
                        present[i ^ x] = true;
                    }
                }
                for (int y : peaks) {
                    if (x != y) {
                        assert(16 * norm(x ^ y) == 29 * d);
                    }
                }
            }
            assert(total == 0);
            for (int i = 1; i < 256; i++) {
                assert(present[i] && norm(i) > 0);
            }
            if (z == 0) {
                assert(false);
            }
            if (z <= 5) {
                assert(b * (153 + z) * z > ((7 - z) * z + 2 * (z - 1) * (z - 1)) * (256 * d - a));
            }
            // (1+4*sqrt(2))^2 <= 49.
            assert(I(b) * 271 * 159 > I(256 * d - a) * (9 * 159 + 16 * 49));
            assert(29 * 159 * d > 16 * (256 * d - a));
        } else if (a == 29 * d) {
            assert(2 * b == 29 * d && 3 <= z && z <= 5);
            assert(b * (153 + z) > (5 + z) * (256 * d - a));
            bool found = false;
            for (int x : peaks) {
                for (int y : peaks) {
                    if (x != y && 4 * norm(x ^ y) == 29 * d) {
                        found = true;
                    }
                }
            }
            assert(found && 29 * 156 > 4 * 4 * 227);
        } else {
            assert(a == 20 * d && b == 10 * d && z <= 1);
            bool found = false;
            for (int i = 1; i < 256; i++) {
                if (2 * norm(i) == d) {
                    found = true;
                }
            }
            assert(found);
            Z peak = f[center ^ peaks.at(0)];
            I error = 0;
            for (int i = 1; i < 256; i++) {
                int best = 1000000000;
                for (int u = -7; u <= 7; u++) {
                    for (int v = -7; v <= 7; v++) {
                        if (abs(u) + abs(v) <= 7 && (abs(u) + abs(v)) % 2 == 1) {
                            best = min(best, (f[center ^ i] * 7 - peak * Z{u, v}).norm());
                        }
                    }
                }
                error += best;
            }
            assert(5 * error == 891 * b);
        }
    }
}
} // namespace centers
#ifndef CAT_SIX_HPP
#define CAT_SIX_HPP
#include <array>
#include <bit>
#include <bitset>
#include <compare>
#include <cstdint>
#include <limits>
#include <set>
#include <tuple>
#include <utility>
#include <vector>

// The measurement basis and the Gaussian lattice for six-term slices.
namespace six {
using namespace std;
using I = int64_t;
using U = uint32_t;
struct C {
    int a = 0, b = 0;
    int norm() const { return a * a + b * b; }
    auto operator<=>(const C &) const = default;
    C conj() const { return {a, -b}; }
    C operator+(C z) const { return {a + z.a, b + z.b}; }
    C operator-(C z) const { return {a - z.a, b - z.b}; }
    C operator*(C z) const { return {a * z.a - b * z.b, a * z.b + b * z.a}; }
    C phase(int j) const {
        switch (j & 3) {
        case 0:
            return *this;
        case 1:
            return {-b, a};
        case 2:
            return {-a, -b};
        default:
            return {b, -a};
        }
    }
    C rep() const {
        if (!a && !b) {
            return *this;
        }
        C w = *this;
        while (w.a <= 0 || w.b < 0) {
            w = w.phase(1);
        }
        return w;
    }
    C shift(int h) const {
        C w = *this;
        while (h > 0) {
            w = w * C{1, 1};
            h--;
        }
        while (h < 0) {
            w = w * C{1, -1};
            assert((w.a | w.b) % 2 == 0);
            w.a /= 2;
            w.b /= 2;
            h++;
        }
        return w;
    }
};
using V = array<C, 5>;
using State = array<U, 128>;
struct Input {
    array<C, 128> y;
    int z, n;
    bool diagonal;
};
struct Profile {
    int z, n;
    C origin;
    vector<C> values;
    auto operator<=>(const Profile &) const = default;
    explicit Profile(const Input &row) : z(row.z), n(row.n), origin(row.y[0]) {
        set<C> v;
        for (int i = 1; i < 128; i++) {
            v.insert(row.y[i].rep());
        }
        values.assign(v.begin(), v.end());
        sort(values.begin(), values.end(),
             [](C a, C b) { return a.norm() == b.norm() ? a < b : a.norm() > b.norm(); });
    }
};
struct Option {
    V v;
    int total, loss = 0;
    vector<pair<C, int>> centers;
    bitset<1024> residues;
    bitset<257> valid;
    Option(V w, int a, int t) : v(w), total(t) {
        // Possible cross terms in the norm of the five companions.
        valid.set(128);
        for (int i = 0; i < 5; i++) {
            for (int j = 0; j < i; j++) {
                C prod = v[i] * v[j].conj();
                loss += abs(prod.a) + abs(prod.b);
                int x = abs(prod.a + prod.b), y = abs(prod.a - prod.b);
                valid |= (valid << x) | (valid >> x) | (valid << y) | (valid >> y);
            }
        }
        assert(loss < 128);
        for (int i = 0; i < (1 << (2 * a)); i++) {
            C u{};
            bool ok = true;
            for (int j = 0; j < a; j++) {
                int phase = (i >> (2 * j)) & 3;
                if (j && v[j] == v[j - 1] && phase < ((i >> (2 * j - 2)) & 3)) {
                    ok = false;
                    break;
                }
                u = u + v[j].phase(phase);
            }
            if (ok) {
                centers.emplace_back(u, i);
            }
        }
        // Unrestricted single-coordinate sums, before the linear test.
        vector<C> S = {{0, 0}};
        for (int i = 0; i < 5; i++) {
            vector<C> add;
            C u = v[i].shift(i < a ? 0 : 1);
            for (C s : S) {
                if (i >= a) {
                    add.push_back(s);
                }
                for (int k = 0; k < 4; k++) {
                    add.push_back(s + u.phase(k));
                }
            }
            sort(add.begin(), add.end());
            add.erase(unique(add.begin(), add.end()), add.end());
            S.swap(add);
        }
        for (C s : S) {
            C c = s.rep();
            assert(c.a < 32 && c.b < 32);
            residues.set(32 * c.a + c.b);
        }
    }
    bool supports(const Profile &p) const {
        for (C c : p.values) {
            if (c.a >= 32 || c.b >= 32 || !residues.test(32 * c.a + c.b)) {
                return false;
            }
        }
        return true;
    }
};
vector<Option> options[6];
void prepare(int a, int bound) {
    vector<C> units;
    for (int i = 1; i * i <= bound; i++) {
        for (int j = 0; i * i + j * j <= bound; j++) {
            units.push_back({i, j});
        }
    }
    sort(units.begin(), units.end(),
         [](C x, C y) { return x.norm() == y.norm() ? x < y : x.norm() < y.norm(); });
    V v;
    auto rec = [&](auto &self, int j, int first, int total) -> void {
        if (j == 5) {
            options[a].emplace_back(v, a, total);
            return;
        }
        if (j == a) {
            first = 0;
        }
        for (int i = first; i < int(units.size()); i++) {
            int u = total + units[i].norm();
            if (u + 4 - j > bound) {
                break;
            }
            v[j] = units[i];
            self(self, j + 1, i, u);
        }
    };
    rec(rec, 0, 0, 0);
}
struct Candidate {
    V x;
    C center;
};
constexpr int root = 11314;
constexpr int lower(int a) {
    return 128000 - 4 * root - 1000 * a;
}
vector<Candidate> search(const Profile &p) {
    int a = 5 - p.z, energy = p.n * 128 - p.origin.norm();
    vector<Candidate> out;
    for (const auto &m : options[a]) {
        if (lower(a) * m.total > 1000 * energy) {
            continue;
        }
        int h = energy - 128 * m.total;
        if (h > 16 * m.loss || h < -16 * m.loss - a * m.total) {
            continue;
        }
        if (!m.supports(p)) {
            continue;
        }
        for (auto [b, ph] : m.centers) {
            int t = h + b.norm();
            if (t % 16 || abs(t / 16) > m.loss || !m.valid.test(t / 16 + 128)) {
                continue;
            }
            C e = p.origin - b;
            if (e.norm() % 128 || !e.norm()) {
                continue;
            }
            C c = e.shift(-7);
            V v = m.v;
            for (int i = 0; i < a; i++) {
                v[i] = v[i].phase(ph >> (2 * i));
            }
            out.push_back({v, c});
        }
    }
    return out;
}

// A set of five-bit values is encoded by a 32-bit mask.
U moved(U a, int k) {
    if (k & 1) {
        a = (a & 0x55555555u) << 1 | (a & 0xaaaaaaaau) >> 1;
    }
    if (k & 2) {
        a = (a & 0x33333333u) << 2 | (a & 0xccccccccu) >> 2;
    }
    if (k & 4) {
        a = (a & 0x0f0f0f0fu) << 4 | (a & 0xf0f0f0f0u) >> 4;
    }
    if (k & 8) {
        a = (a & 0x00ff00ffu) << 8 | (a & 0xff00ff00u) >> 8;
    }
    if (k & 16) {
        a = a << 16 | a >> 16;
    }
    return a;
}
U sumset(U a, U b) {
    if (popcount(a) > popcount(b)) {
        swap(a, b);
    }
    if (popcount(a) + popcount(b) > 32) {
        return ~U(0);
    }
    U v = 0;
    while (a && ~v) {
        v |= moved(b, countr_zero(a));
        a &= a - 1;
    }
    return v;
}
struct Rule {
    U table[4096] = {};
    int a;
    static int index(C z) {
        assert(abs(z.a) < 32 && abs(z.b) < 32);
        return 64 * (z.a + 32) + z.b + 32;
    }
    Rule(const V &x, int s) : a(s) {
        auto rec = [&](auto &self, int j, C u, int state) -> void {
            if (j == 5) {
                table[index(u)] |= 1u << state;
                return;
            }
            if (j >= a) {
                self(self, j + 1, u, state);
            }
            C v = x[j].shift(j < a ? 0 : 1);
            for (int f = 0; f < 4; f++) {
                self(self, j + 1, u + v.phase(f), state | ((j >= a || (f & 1)) << j));
            }
        };
        rec(rec, 0, {}, 0);
    }
    bool possible(const Input &row, State &w) const {
        w[0] = 1;
        for (int i = 1; i < 128; i++) {
            w[i] = table[index(row.y[i])];
            if (!w[i]) {
                return false;
            }
        }
        bool change = true;
        while (change) {
            change = false;
            for (int i = 1; i < 128; i++) {
                if (popcount(w[i]) > 12) {
                    continue;
                }
                for (int j = 1; j < 128; j++) {
                    if (j != i) {
                        U &r = w[i ^ j];
                        U v = r & sumset(w[i], w[j]);
                        if (!v) {
                            return false;
                        }
                        if (r != v) {
                            change = true;
                            r = v;
                        }
                    }
                }
            }
        }
        for (int j = a; j < 5; j++) {
            for (int k = a; k <= j; k++) {
                U need = 0;
                for (int m = 0; m < 32; m++) {
                    if (((m >> j) ^ (k == j ? 0 : m >> k)) & 1) {
                        need |= 1u << m;
                    }
                }
                int count = 0, left = 0;
                for (U v : w) {
                    count += bool(v & need);
                    left += bool(v & ~need);
                }
                if (count < 64 || left < 64) {
                    return false;
                }
            }
        }
        return true;
    }
};
struct Binary {
    using Row = bitset<141>;
    array<Row, 140> e{};
    bool step(Row v) {
        for (int j = 0; j < 140; j++) {
            if (v[j]) {
                if (e[j].none()) {
                    e[j] = v;
                    return true;
                }
                v ^= e[j];
            }
        }
        return !v[140];
    }
};
U phasesets(const V &x, int t, C v) {
    U out = 0;
    for (int h = 0; h < 32; h++) {
        C m{};
        for (int j = 0; j < 5; j++) {
            m = m + x[j].phase((t >> j & 1) + 2 * (h >> j & 1));
        }
        if (m == v) {
            out |= 1u << h;
        }
    }
    return out;
}
bool quadratic(const Input &row, const Candidate &opt, const State &w) {
    if (row.z) {
        return true;
    }
    Binary B;
    for (int i = 1; i < 128; i++) {
        U allowed = 0, par = w[i];
        while (par) {
            allowed |= phasesets(opt.x, countr_zero(par), row.y[i]);
            par &= par - 1;
        }
        if (!allowed) {
            return false;
        }
        Binary::Row v;
        int p = 0;
        for (int j = 0; j < 7; j++) {
            for (int k = 0; k <= j; k++) {
                v.set(p++, ((i >> j) & (i >> k) & 1));
            }
        }
        for (int r = 1; r < 32; r++) {
            U need = 0;
            for (int m = 0; m < 32; m++) {
                if (popcount(unsigned(r & m)) & 1) {
                    need |= 1u << m;
                }
            }
            if ((need & allowed) && (~need & allowed)) {
                continue;
            }
            Binary::Row u;
            for (int j = 0; j < 5; j++) {
                if (r >> j & 1) {
                    u ^= v << (28 * j);
                }
            }
            if (need & allowed) {
                u.set(140);
            }
            if (!B.step(u)) {
                return false;
            }
        }
    }
    return true;
}

vector<Input> store;
int bound[6] = {};
struct Model {
    const centers::Row &r;
    int graph;
    int zdual[256] = {}, mask[256] = {};
    void setup() {
        for (int z = 0; z < 512; z++) {
            int u = 0;
            for (int i = 0; i < 8; i++) {
                int g = i < r.k ? r.u[i] : r.shift[1 << (i - r.k)];
                u |= centers::bit(g & z) << i;
            }
            zdual[u] = z;
        }
        for (int i = 0; i < r.d; i++) {
            for (int j = 0; j < r.k; j++) {
                mask[i] |= centers::bit(graph & (r.edge[i] ^ r.edge[1 << j] ^ r.edge[i ^ (1 << j)]))
                           << j;
            }
        }
    }
    void apply(const centers::Z *freq, int origin) const {
        int f[256], amp[256];
        for (int i = 0; i < 256; i++) {
            int value = freq[i ^ origin].norm();
            assert((16 * value) % r.d == 0);
            f[i] = 16 * value / r.d;
            amp[i] = f[i];
        }
        int a0 = origin / r.d, b0 = origin % r.d;
        for (int u = 1; u < 256; u++) {
            int i = u % r.d, x = r.x[i], z = zdual[mask[i] + u - i];
            int w = centers::wt(x);
            int l = centers::wt(z & ~x);
            assert(!centers::bit(z & x));
            int neg = centers::bit(graph & r.edge[i]) ^ centers::bit(b0 & i) ^
                      centers::bit(z & r.shift[a0]) ^ ((centers::wt(z & x) >> 1) & 1);
            if (2 * l > 9 - w) {
                neg ^= (w >> 1) & 1;
                l = 9 - w - l;
            }
            if ((!w && l == 2) || (w == 2 && !l && neg)) {
                continue;
            }
            int n = 16 + ((w && !l) ? (1 - 2 * neg) * (16 >> (w / 2)) : 0);
            if (6000 * f[0] < n * (128000 - 5 * root)) {
                continue;
            }
            int peak = 0, sum = 0, nz = 0;
            for (int j = 0; j < 256; j++) {
                if (!centers::bit(j & u)) {
                    peak = j ? max(peak, f[j]) : peak;
                    sum += f[j];
                    nz += (f[j] != 0);
                }
            }
            assert(sum == 128 * n);
            int energy = sum - f[0];
            for (int zc = 0; zc <= 5; zc++) {
                int a = 5 - zc;
                if (6000 * f[0] < n * (128000 - a * root)) {
                    break;
                }
                if (peak * lower(a) > 1000 * energy * (5 + zc)) {
                    continue;
                }
                int size = 1, span[256] = {}, first = 0;
                bool marked[256] = {};
                marked[0] = true;
                if (zc) {
                    for (int j = 1; j < 256; j++) {
                        if (centers::bit(u & j) || amp[j] * lower(a) <= 1000 * energy * (3 + zc)) {
                            continue;
                        }
                        if (!first) {
                            first = j;
                            continue;
                        }
                        int v = j ^ first;
                        if (marked[v]) {
                            continue;
                        }
                        for (int h = 0; h < size; h++) {
                            int t = v ^ span[h];
                            marked[t] = true;
                            span[size + h] = t;
                        }
                        size *= 2;
                    }
                }
                if (!a && nz == 128) {
                    continue;
                }
                if (first && (marked[first] || 64 / size < zc)) {
                    continue;
                }
                bool ok = true;
                for (int j = 1; j < size; j++) {
                    if (f[span[j]] * lower(a) > 1000 * energy * a) {
                        ok = false;
                    }
                }
                if (!ok) {
                    continue;
                }
                Input row;
                int count = 0;
                for (int j = 0; j < 256; j++) {
                    if (!centers::bit(j & u)) {
                        auto v = freq[j ^ origin];
                        row.y[count++] = C{v.a, v.b}.shift(4 - r.k);
                    }
                }
                assert(count == 128);
                while (row.y[0].a <= 0 || row.y[0].b < 0) {
                    for (C &v : row.y) {
                        v = v.phase(1);
                    }
                }
                row.z = zc;
                row.n = n;
                row.diagonal = (w == 0);
                store.push_back(row);
                bound[a] = max(bound[a], energy * 1000 / lower(a));
            }
        }
    }
};
void run() {
    static_assert(root * root > 128000000);
    for (int a = 0; a <= 5; a++) {
        assert(bound[a] <= 36);
        prepare(a, bound[a]);
    }
    map<Profile, vector<Candidate>> cache;
    I trials = 0, linear = 0;
    for (auto &row : store) {
        Profile p(row);
        auto [it, created] = cache.try_emplace(p);
        if (created) {
            it->second = search(p);
        }
        for (const Candidate &cand : it->second) {
            if (row.diagonal) {
                bool odd = cand.center.norm() & 1;
                for (C v : cand.x) {
                    odd |= bool(v.norm() & 1);
                }
                if (odd) {
                    continue;
                }
            }
            ++trials;
            Rule r(cand.x, 5 - row.z);
            State w;
            if (!r.possible(row, w)) {
                continue;
            }
            ++linear;
            assert(!quadratic(row, cand, w));
        }
    }
    assert(store.size() == 97175 && cache.size() == 1639 && trials == 56382 && linear == 242);
    cout << "Six-column cases " << store.size() << " profiles " << cache.size() << " combinations "
         << trials << " after linear tests " << linear << '\n';
}
} // namespace six
#endif

namespace centers {
void run() {
    int rows[9] = {};
    for (;;) {
        Row r;
        if (!r.read()) {
            break;
        }
        rows[r.k]++;
        for (int g : graphs(r.k, r.split)) {
            int sign[256];
            for (int i = 0; i < r.d; i++) {
                sign[i] = 2 * bit(g & r.edge[i]);
            }
            Z f[256];
            for (int j = 0; j < 256 / r.d; j++) {
                for (int i = 0; i < r.d; i++) {
                    int w = wt(r.x[i] ^ r.shift[j]);
                    f[j * r.d + i] = units[(w / 2 + sign[i]) & 3];
                }
                walsh(f + j * r.d, r.d);
            }
            six::Model model{r, g};
            bool ready = false;
            for (int i = 0; i < 256; i++) {
                first(f, r.d, i);
                if (f[i].norm() < 8 * r.d) {
                    continue;
                }
                if (!ready) {
                    model.setup();
                    ready = true;
                }
                model.apply(f, i);
            }
        }
    }
    assert(cin.eof() && rows[4] == 35 && rows[5] == 26 && rows[6] == 13 && rows[7] == 4 &&
           rows[8] == 1);
    for (int i = 0; i < 8; i++) {
        assert(counts[i] == (i >= 3 && i <= 5 ? 4 : 2));
    }
    assert(42 * 17 * 17 - 100 * 100 < 47 * 47);
    for (auto [l, h] : {pair{153, 302}, pair{155, 357}}) {
        assert(I(49) * h * (236 * 7 - 10 * l) * 5 < I(891) * 10 * l * 7);
    }
    cout << "Center cases";
    for (int x : counts) {
        cout << " " << x;
    }
    cout << "\n";
}
} // namespace centers
int main() {
    centers::run();
    six::run();
}
