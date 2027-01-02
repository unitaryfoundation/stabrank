// Direction and quadratic-form orbits for the four pairs.
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstdint>
#include <set>
#include <map>
#include <iostream>
#include <vector>
#include <unordered_set>
namespace tiles {
using namespace std;
using Space = array<uint8_t, 8>;
using Linear = array<uint8_t, 256>;
int wt(int x) {
    return __builtin_popcount(x);
}
int bit(int x) {
    return wt(x) % 2;
}
Space echelon(Space a) {
    int row = 0;
    for (int k = 1; k < 256; k *= 2) {
        int j = row;
        while (j < 8 && !(a[j] & k)) {
            j++;
        }
        if (j >= 8) {
            continue;
        }
        swap(a[j], a[row]);
        for (int i = 0; i < 8; i++) {
            if (i != row && (a[i] & k)) {
                a[i] ^= a[row];
            }
        }
        row++;
    }
    return a;
}
Space unit() {
    Space x;
    for (int i = 0; i < 8; i++) {
        x[i] = 1 << i;
    }
    return x;
}
Linear tab(const Space &s) {
    Linear f{};
    for (int i = 0; i < 8; i++) {
        for (int j = 0; j < (1 << i); j++) {
            f[j + (1 << i)] = f[j] ^ s[i];
        }
    }
    return f;
}
vector<Linear> group() {
    vector<Linear> G;
    array<int, 4> perm = {0, 1, 2, 3};
    do {
        for (int l = 0; l < 1296; l++) {
            int t = l;
            Space A{};
            for (int j = 0; j < 4; j++) {
                int a = 1 + t % 3;
                int b = 1 + (a + t / 3 % 2) % 3;
                t /= 6;
                A[2 * j] = a << (2 * perm[j]);
                A[2 * j + 1] = b << (2 * perm[j]);
            }
            G.push_back(tab(A));
        }
    } while (next_permutation(perm.begin(), perm.end()));
    assert(G.size() == 31104);
    return G;
}
Space compose(const Linear &u, const Space &v) {
    Space r;
    for (int j = 0; j < 8; j++) {
        r[j] = u[v[j]];
    }
    return r;
}
vector<Linear> generators(const vector<Space> &all) {
    vector<Linear> gen;
    set<Space> known = {unit()};
    vector<Space> live = {unit()};
    for (auto g : all) {
        if (!known.count(g)) {
            gen.push_back(tab(g));
            for (size_t i = 0; i < live.size(); i++) {
                for (auto &a : gen) {
                    Space h = compose(a, live[i]);
                    if (known.insert(h).second) {
                        live.push_back(h);
                    }
                }
            }
        }
    }
    assert(all.size() % live.size() == 0);
    return gen;
}
struct Tile {
    int k, d;
    Space src;
    Linear basis, inv;
    vector<Linear> aut;
    long long orbit;
    Tile(int n, const Space &b, const vector<Linear> &G, set<Space> &seen)
        : k(n), d(1 << n), src(b) {
        int j = k;
        for (int a = 1; a < 256; a *= 2) {
            bool used = false;
            for (int i = 0; i < k; i++) {
                if ((b[i] & -b[i]) == a) {
                    used = true;
                }
            }
            if (!used) {
                src[j++] = a;
            }
        }
        assert(j == 8);
        basis = tab(src);
        for (int i = 0; i < 256; i++) {
            inv[basis[i]] = i;
        }
        for (int i = 0; i < 256; i++) {
            assert(inv[basis[i]] == i);
        }
        vector<Space> group;
        for (auto &perm : G) {
            Space h = compose(perm, b), v = unit();
            bool good = true;
            for (int i = 0; i < k; i++) {
                v[i] = inv[h[i]];
                if (v[i] >= d) {
                    good = false;
                }
            }
            if (good) {
                group.push_back(v);
            } else {
                seen.insert(echelon(h));
            }
        }
        orbit = G.size() / group.size();
        aut = generators(group);
    }
};
template <class Op> void dirs(int k, Op op) {
    static auto G = group();
    set<Space> seen;
    long long count = 0, tally = 0;
    for (int piv = 0; piv < 256; piv++) {
        if (wt(piv) == k) {
            vector<pair<int, int>> keys;
            Space b{};
            int r = 0;
            for (int i = 0; i < 8; i++) {
                if (piv >> i & 1) {
                    b[r] = 1 << i;
                    for (int j = i + 1; j < 8; j++) {
                        if (!(piv >> j & 1)) {
                            keys.emplace_back(r, j);
                        }
                    }
                    r++;
                }
            }
            for (int h = 0; h < (1 << (int)keys.size()); h++) {
                Space x = b;
                for (int i = 0; i < (int)keys.size(); i++) {
                    if (h >> i & 1) {
                        x[keys[i].first] |= 1 << keys[i].second;
                    }
                }
                count++;
                if (!seen.insert(x).second) {
                    continue;
                }
                Tile tile(k, x, G, seen);
                op(tile);
                tally += tile.orbit;
            }
        }
    }
    assert(count == tally && count == (long long)seen.size());
}
int edges(int x) {
    int q = 0;
    for (int i = 0; i < 8; i++) {
        if (x >> i & 1) {
            q |= (x & ((1 << i) - 1)) << (i * (i - 1) / 2);
        }
    }
    return q;
}
struct Transfer {
    vector<int> lo, hi;
    int mask, shift;
    Transfer(const Linear &T, int n) {
        int M = n * (n - 1) / 2;
        shift = (M + 1) / 2;
        mask = (1 << shift) - 1;
        int b[28] = {};
        for (int j = 0; j < n; j++) {
            for (int i = 0; i < j; i++) {
                int a = T[1 << i], c = T[1 << j];
                int z = edges(a) ^ edges(c) ^ edges(a ^ c);
                for (int r = 0; r < M; r++) {
                    if (z >> r & 1) {
                        b[r] |= 1 << (j * (j - 1) / 2 + i);
                    }
                }
            }
        }
        auto fill = [&](vector<int> &v, int start, int stop) {
            v.push_back(0);
            for (int r = start; r < stop; r++) {
                for (int t = 0; t < (1 << (r - start)); t++) {
                    v.push_back(v[t] ^ b[r]);
                }
            }
        };
        fill(lo, 0, shift);
        fill(hi, shift, M);
    }
    int apply(int x) const { return lo[x & mask] ^ hi[x >> shift]; }
};
template <class Op> int graphs(const Tile &t, Op op) {
    int n = t.k, d = n * (n - 1) / 2;
    vector<Transfer> h;
    for (auto &a : t.aut) {
        h.emplace_back(a, n);
    }
    vector<uint64_t> seen(((1 << d) + 63) / 64);
    vector<int> todo;
    int count = 0;
    for (int g = 0; g < (1 << d); g++) {
        if (!(seen[g >> 6] >> (g & 63) & 1)) {
            seen[g >> 6] |= 1ULL << (g & 63);
            todo.clear();
            todo.push_back(g);
            for (size_t j = 0; j < todo.size(); j++) {
                for (auto &a : h) {
                    int x = a.apply(todo[j]);
                    auto &u = seen[x >> 6];
                    uint64_t mask = 1ULL << (x & 63);
                    if (!(u & mask)) {
                        u |= mask;
                        todo.push_back(x);
                    }
                }
            }
            count += todo.size();
            op(g, todo.size());
        }
    }
    assert(count == (1 << d));
    return count;
}
} // namespace tiles
namespace isolate {
using namespace std;
struct L {
    int v[16] = {};
    int dim, proj;
    L(int n, int graph, int axes[4]) : dim(n), proj(0) {
        int dot[4] = {};
        for (int j = 0; j < n; j++) {
            for (int i = 0; i <= j; i++) {
                if (graph & 1) {
                    dot[i] |= 1 << j;
                    dot[j] |= 1 << i;
                }
                graph >>= 1;
            }
        }
        int m[16] = {};
        for (int i = 0; i < 16; i++) {
            for (int j = 0; j < n; j++) {
                m[i] |= (__builtin_parity(axes[j] & i) << j);
            }
        }
        for (int k = 0; k < n; k++) {
            int u = axes[k];
            for (int r = 0; r < 16; r++) {
                if (m[r] == dot[k]) {
                    u |= 16 * r;
                    break;
                }
            }
            assert(m[u >> 4] == dot[k]);
            for (int r = 0; r < (1 << k); r++) {
                v[r + (1 << k)] = u ^ v[r];
            }
        }
        for (int i = 0; i < 1 << n; i++) {
            proj |= 1 << (v[i] & 15);
        }
        int t = 1 << n;
        for (int i = 1; i < 16; i++) {
            if (!m[i]) {
                for (int j = 0; j < (1 << n); j++) {
                    v[t++] = 16 * i ^ v[j];
                }
            }
        }
        assert(t == 16);
    }
};
int comm(int x, int y) {
    return !__builtin_parity(((x >> 4) & y) ^ (x & (y >> 4)));
}
bool good(const L &a, const L &b, const L &c) {
    for (int x : a.v) {
        if (x & 15) {
            for (int y : b.v) {
                if ((y & 15) && ((x ^ y) & 15) && comm(x, y)) {
                    for (int z : c.v) {
                        if ((z & 15) && ((z ^ x) & 15) && ((z ^ y) & 15) && ((z ^ x ^ y) & 15) &&
                            comm(x, z) && comm(y, z)) {
                            return true;
                        }
                    }
                }
            }
        }
    }
    return false;
}
void check() {
    vector<L> Lgs;
    set<int> seen;
    int u[4] = {1, 2, 4, 8};
    auto gen = [&](auto &fn, int n) -> void {
        int mask = 1;
        for (int i = 0; i < n; i++) {
            int v = mask;
            for (int j = 0; j < 16; j++) {
                if (v >> j & 1) {
                    mask |= 1 << (j ^ u[i]);
                }
            }
        }
        if (!seen.insert(mask).second) {
            return;
        }
        for (int g = 0; g < (1 << (n * (n + 1) / 2)); g++) {
            Lgs.emplace_back(n, g, u);
        }
        for (int i = 1; i < 16; i++) {
            if (!(mask >> i & 1)) {
                u[n] = i;
                fn(fn, n + 1);
            }
        }
    };
    gen(gen, 0);
    assert(Lgs.size() == 2295 && seen.size() == 67);
    int base[4] = {1, 2, 4, 8};
    int tested = 0;
    for (int n : {3, 4}) {
        L a(n, 0, base);
        for (auto &b : Lgs) {
            if (b.dim >= n) {
                for (auto &c : Lgs) {
                    if (c.dim >= b.dim) {
                        assert(good(a, b, c));
                        ++tested;
                    }
                }
            }
        }
    }
    // The test detects failure if the dimension restriction is relaxed.
    L bad(2, 0, base);
    bool detected = false;
    for (auto &b : Lgs) {
        if (b.dim == 4 && !detected) {
            for (auto &c : Lgs) {
                if (c.dim == 4 && !good(bad, b, c)) {
                    detected = true;
                    break;
                }
            }
        }
    }
    assert(detected);
    cout << "Isolation on four bits, triples checked: " << tested << endl;
}
} // namespace isolate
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
    int k, d, u[8], shift[256] = {}, x[256] = {}, edge[256] = {};
};
int value[65536] = {};
} // namespace centers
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
vector<Input> store;
int bound[6] = {};
struct Model {
    const centers::Row &r;
    int graph;
    int zdual[256] = {}, mask[256] = {};
    void setup() {
        for (int z = 0; z < 256; z++) {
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
            int w = centers::wt((x | (x >> 1)) & 85);
            int l = centers::wt((z | (z >> 1)) & ~(x | (x >> 1)) & 85);
            assert(!centers::bit(z & x));
            int neg = centers::bit(graph & r.edge[i]) ^ centers::bit(b0 & i) ^
                      centers::bit(z & r.shift[a0]) ^ ((centers::wt(z & x) >> 1) & 1);
            int n = 16 + (neg ? -1 : 1) * centers::value[x + 256 * z];
            if (w + l == 1 && n <= 16) {
                continue;
            }
            assert(n >= 12 && n <= 24);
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

// If another column is certainly eligible as a center, choose a largest
// coefficient among the eligible columns.
bool prefer_large(const Candidate &c, int n) {
    int m = 0, large = 0;
    for (C x : c.x) {
        m = max(m, x.norm());
        large += (x.norm() > 2);
    }
    if (m <= c.center.norm()) {
        return false;
    }
    if (6 * 6313 * m >= 11314 * n) {
        return true;
    }
    return n == 16 && m == 4 && c.center.norm() <= 2 && large <= 3;
}
void run() {
    static_assert(root * root > 128000000 && (root - 1) * (root - 1) < 128000000);
    for (int h = 0; h <= 5; h++) {
        int a = 5 - h;
        int t = 2 * 11313 - 2000 * min(a, 2) - 1415 * max(0, a - 2);
        assert(t > 0 && 6LL * t * t >= 16000LL * (128000 - 11313 * a));
    }
    for (int a = 0; a <= 5; a++) {
        assert(bound[a] <= 36);
        prepare(a, bound[a]);
    }
    map<Profile, vector<Candidate>> cache;
    map<pair<V, int>, Rule> rules;
    I trials = 0, selected = 0;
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
            if (prefer_large(cand, row.n)) {
                continue;
            }
            ++selected;
            auto ir = rules.try_emplace(make_pair(cand.x, row.z), cand.x, 5 - row.z).first;
            State w;
            assert(!ir->second.possible(row, w));
        }
    }
    assert(store.size() == 271439 && cache.size() == 26048 && trials == 3290996);
    cout << "Six columns, centers: " << store.size() << ", profiles: " << cache.size()
         << ", coefficient tests: " << trials << ", linear tests: " << selected << endl;
}
} // namespace six

namespace eight {
using namespace std;
using six::C;
typedef array<C, 7> V;
struct Data {
    C y[256];
    int z;
};
using U = __uint128_t;
struct Rule {
    U table[4096] = {};
    int a;
    int idx(C x) {
        assert(abs(x.a) < 32 && abs(x.b) < 32);
        return 64 * (x.a + 32) + (x.b + 32);
    }
    void build(V &v, int j, C t, int state) {
        if (j == 7) {
            table[idx(t)] |= U(1) << state;
            return;
        }
        if (j >= a) {
            build(v, j + 1, t, state);
        }
        C x = v[j].shift(j < a ? 0 : 1);
        for (int k = 0; k < 4; k++) {
            build(v, j + 1, t + x.phase(k), state | (((j >= a) || (k & 1)) << j));
        }
    }
    static int wt(U x) { return __builtin_popcountll(x) + __builtin_popcountll(x >> 64); }
    static int low(U x) { return (uint64_t)x ? __builtin_ctzll(x) : 64 + __builtin_ctzll(x >> 64); }
    static U moved(U x, int k) {
        if (k & 64) {
            x = (x << 64) | (x >> 64);
        }
        for (int i = 1; i < 64; i *= 2) {
            if (k & i) {
                U mask = ~U(0) / ((U(1) << i) + 1);
                x = ((x & mask) << i) | ((x >> i) & mask);
            }
        }
        return x;
    }
    U sumset(U x, U y) {
        if (wt(x) > wt(y)) {
            swap(x, y);
        }
        if (wt(x) + wt(y) > 128) {
            return ~U(0);
        }
        U z = 0;
        while (x && ~z) {
            z |= moved(y, low(x));
            x &= x - 1;
        }
        return z;
    }
    bool possible(const Data &r, U *w) {
        w[0] = 1;
        for (int i = 1; i < 256; i++) {
            w[i] = table[idx(r.y[i])];
            if (!w[i]) {
                return false;
            }
        }
        bool change = true;
        while (change) {
            change = false;
            for (int i = 1; i < 256; i++) {
                if (wt(w[i]) <= 6) {
                    for (int j = 1; j < 256; j++) {
                        if (j != i) {
                            U &u = w[i ^ j];
                            U v = u & sumset(w[i], w[j]);
                            if (!v) {
                                return false;
                            }
                            if (v != u) {
                                u = v;
                                change = true;
                            }
                        }
                    }
                }
            }
        }
        for (int j = a; j < 7; j++) {
            for (int k = a; k <= j; k++) {
                U need = 0;
                for (int m = 0; m < 128; m++) {
                    if (((m >> j) ^ (k == j ? 0 : m >> k)) & 1) {
                        need |= U(1) << m;
                    }
                }
                int count = 0, left = 0;
                for (int i = 0; i < 256; i++) {
                    count += bool(w[i] & need);
                    left += bool(w[i] & ~need);
                }
                if (count < 128 || left < 128) {
                    return false;
                }
            }
        }
        return true;
    }
};
int nrun = 0;
void test(const Data &r, V v, C center) {
    int t = center.norm(), a = 7 - r.z;
    for (auto q : v) {
        t += q.norm();
    }
    int e = (16 - t) * 8;
    int l = 0;
    bitset<401> reach;
    reach[200] = 1;
    for (int i = 0; i < 7; i++) {
        if (i < a) {
            e -= (v[i] * center.conj()).a;
        }
        for (int j = 0; j < i; j++) {
            auto prod = v[i] * v[j].conj();
            int x = abs(prod.a), y = abs(prod.b);
            reach |= (reach << x) | (reach >> x) | (reach << y) | (reach >> y);
            l += max(x, y);
        }
    }
    if (abs(e) > l || !reach[200 + e]) {
        return;
    }
    ++nrun;
    Rule rule;
    rule.a = a;
    rule.build(v, 0, {}, 0);
    U w[256];
    if (!rule.possible(r, w)) {
        return;
    }
    assert(false && "unexpected eight-term coefficient pattern");
}
void search(const Data &r) {
    int a = 7 - r.z;
    for (int M : {2, 4, 5}) {
        if ((M == 2 && r.y[0].norm() < 512) || (M > 2 && r.y[0].norm() < M * (16 - a) * (16 - a))) {
            continue;
        }
        vector<C> vals, other;
        for (int i = -2; i <= 2; i++) {
            for (int j = -2; j <= 2; j++) {
                C t{i, j};
                if (t.norm() > 0 && t.norm() <= M) {
                    vals.push_back(t);
                }
                if (t.norm() > 0 && t.norm() <= M && t == t.rep()) {
                    other.push_back(t);
                }
            }
        }
        V v;
        for (C c : vals) {
            if (M == 2 || c.norm() == M) {
                auto choose = [&](auto &self, int j, int lo, C rem, int cost) -> void {
                    if (rem.norm() > (a - min(a, j)) * (a - min(a, j)) * M) {
                        return;
                    }
                    if (cost + 7 - j > 28) {
                        return;
                    }
                    if (j == 7) {
                        test(r, v, c);
                        return;
                    }
                    if (j == a) {
                        lo = 0;
                    }
                    auto &lst = j < a ? vals : other;
                    for (int i = lo; i < int(lst.size()); i++) {
                        v[j] = lst[i];
                        self(self, j + 1, i, j < a ? rem - v[j] : rem, cost + v[j].norm());
                    }
                };
                choose(choose, 0, 0, r.y[0] - C{16, 0} * c, c.norm());
            }
        }
    }
}
} // namespace eight
namespace centers {
int phase(int x) {
    return wt(x & (x >> 1) & 85);
}
int rows = 0, maxpeak = 0;
void first(const Z *f, int d, int j, int k) {
    int a = f[j].norm();
    if (a < 18 * d) {
        return;
    }
    int b = 0, nz = 0;
    for (int i = 1; i < 256; i++) {
        b = max(b, f[i ^ j].norm());
        nz += f[i ^ j].norm() != 0;
    }
    int ok = 0;
    for (int z = 0; z <= 7; z++) {
        int E = 256 * d - a, L = 153 + z;
        if (a < (18 + 2 * z) * d || b * L > (7 + z) * E) {
            continue;
        }
        if (z) {
            int span[256] = {}, m = 1, first = 0;
            bool seen[256] = {};
            seen[0] = true;
            for (int i = 1; i < 256; i++) {
                if (f[i ^ j].norm() * L > (5 + z) * E) {
                    if (!first) {
                        first = i;
                        continue;
                    }
                    int u = first ^ i;
                    if (seen[u]) {
                        continue;
                    }
                    for (int l = 0; l < m; l++) {
                        int t = span[l] ^ u;
                        span[l + m] = t;
                        seen[t] = true;
                    }
                    m *= 2;
                }
            }
            if (first && (seen[first] || 128 / m < z)) {
                continue;
            }
            bool pass = true;
            for (int l = 1; l < m; l++) {
                if (f[span[l] ^ j].norm() * L > (7 - z) * E) {
                    pass = false;
                }
            }
            if (!pass || (z == 7 && nz == 255)) {
                continue;
            }
        }
        ok |= 1 << z;
    }
    if (!ok) {
        return;
    }
    ++rows;
    eight::Data w;
    for (int i = 0; i < 256; i++) {
        auto v = f[i ^ j];
        w.y[i] = six::C{v.a, v.b}.shift(4 - k);
    }
    while (w.y[0].a <= 0 || w.y[0].b < 0) {
        for (auto &v : w.y) {
            v = v.phase(1);
        }
    }
    for (int z = 0; z <= 7; z++) {
        if (ok >> z & 1) {
            w.z = z;
            eight::search(w);
        }
    }
}
void init() {
    for (int u = 0; u < 65536; u++) {
        int x = u & 255, z = u >> 8;
        Z a{};
        for (int i = 0; i < 256; i++) {
            a = a + units[(phase(i) - phase(i ^ x) + wt(z & x) + 2 * bit(z & i)) & 3];
        }
        assert(!a.b && a.a % 16 == 0);
        value[u] = a.a / 16;
    }
}
void run() {
    init();
    long long total = 0;
    for (int k = 4; k <= 8; k++) {
        int cnt = 0, ngraph = 0, high = 0;
        tiles::dirs(k, [&](auto &t) {
            cnt++;
            Row r{};
            r.k = k;
            r.d = t.d;
            for (int i = 0; i < k; i++) {
                r.u[i] = t.src[i];
            }
            for (int i = 0; i < r.d; i++) {
                r.x[i] = t.basis[i], r.edge[i] = tiles::edges(i);
            }
            for (int i = 0; i < 256 / r.d; i++) {
                r.shift[i] = t.basis[i * r.d];
            }
            tiles::graphs(t, [&](int g, int size) {
                ngraph++;
                total += t.orbit * size * r.d;
                Z f[256];
                for (int j = 0; j < 256 / r.d; j++) {
                    for (int i = 0; i < r.d; i++) {
                        f[j * r.d + i] =
                            units[(phase(r.x[i] ^ r.shift[j]) + 2 * bit(g & r.edge[i])) & 3];
                    }
                    walsh(f + j * r.d, r.d);
                }
                six::Model m{r, g};
                bool ready = false;
                for (int i = 0; i < 256; i++) {
                    if (f[i].norm() >= 8 * r.d) {
                        ++high;
                        maxpeak = max(maxpeak, 16 * f[i].norm() / r.d);
                        first(f, r.d, i, k);
                        {
                            if (!ready) {
                                m.setup(), ready = true;
                            }
                            m.apply(f, i);
                        }
                    }
                }
            });
        });

        cout << "Support dimension " << k << ", directions: " << cnt << ", forms: " << ngraph
             << ", high entries: " << high << endl;
    }
    assert(total == 163198454784LL && maxpeak == 625 && rows == 83 && eight::nrun == 189);
    cout << "Eight columns, centers: " << rows << ", coefficient tests: " << eight::nrun << endl;
}
} // namespace centers
int main() {
    isolate::check();
    centers::run();
    six::run();
}
