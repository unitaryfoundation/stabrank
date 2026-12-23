#include "core.hpp"

namespace local_blocks_mod {
void run(int threads) {
    (void)ops<3>;
    (void)ops<4>;
    (void)ops<5>;
    (void)ops<6>;
    (void)value(C{1, 0});

    Groups<3> g;
    g.good.fill(1);
    g.contains(2000);
    assert(g.found.size() == 1080);

    Groups<4> four;
    four.good.fill(1);
    four.contains(40000);
    assert(four.found.size() == 36720);

    auto control = ops<6>[5].reduce(aux_target("CCO"));
    Groups<5> permitted;
    for (int i = 1; i < permitted.M; ++i)
        for (int q : {i, i + permitted.M})
            permitted.good[q] = possible<4>(ops<5>[q].reduce(control));
    permitted.contains(5000);
    assert(permitted.found.size() == 246);
    assert(checkspan<5>(control, permitted));

    vector<pair<string, int>> jobs;
    for (const string& s : {string("CCC"), string("CCO"), string("COO")}) {
        for (int l = 0; l < 27; ++l) {
            int p = 0;
            bool valid = true;
            for (int j = 0, d = l; j < 3; ++j, d /= 3) {
                int t = d % 3;
                if (t == 2 && s[j] == 'C') valid = false;
                if (j < 2 && s[j] == s[j + 1] && t > (d / 3) % 3) valid = false;
                p += (t == 0 ? 1 : t == 1 ? 64 : 65) << (2 * j);
            }
            if (valid && (p & 63)) {
                for (int sign : {0, 4096}) jobs.emplace_back(s, p + sign);
            }
        }
    }
    assert(jobs.size() == 44);

    vector<string> out(jobs.size());
    atomic<size_t> head{0};
    int nthreads = max(1, min(threads, (int)jobs.size()));
    vector<thread> pool;
    for (int t = 0; t < nthreads; ++t) {
        pool.emplace_back([&] {
            while (true) {
                size_t idx = head++;
                if (idx >= jobs.size()) return;
                const auto& [name, p] = jobs[idx];
                auto w = aux_target(name);
                auto a = ops<6>[p].reduce(w);
                Groups<5> gr;
                for (int j = 1; j < gr.M; ++j)
                    for (int q : {j, j + gr.M})
                        gr.good[q] = possible<4>(ops<5>[q].reduce(a));
                gr.contains(5000);
                assert(gr.found.size() < 5000 && !checkspan<5>(a, gr));
                ostringstream os;
                os << name << " " << p << " checks " << gr.candidates.size()
                   << " groups " << gr.found.size() << " excluded\n";
                out[idx] = os.str();
            }
        });
    }
    for (auto& th : pool) th.join();
    for (const auto& s : out) cout << s;
}
}  // namespace local_blocks_mod

namespace pairs_mod {
using Real32 = array<int, 32>;

int det3(int a, int b, int c, int d, int e, int f, int g, int h, int i) {
    return a * (e * i - f * h) + b * (f * g - d * i) + c * (d * h - e * g);
}
int minor3(const Real32& a, const Real32& b, const Real32& c, int i, int j, int k) {
    return det3(a[i], b[i], c[i], a[j], b[j], c[j], a[k], b[k], c[k]);
}
bool real_stabilizer(const Real32& v) {
    int n = 0, t = -1;
    for (int i = 0; i < 32; ++i)
        if (v[i]) {
            if (t < 0) t = i;
            if (abs(v[i]) != abs(v[t])) return false;
            ++n;
        }
    if (!n) return true;
    if (n & (n - 1)) return false;
    int count = 0;
    for (int x = 0; x < 32; ++x)
        if (v[t ^ x])
            for (int z = 0; z < 32; ++z)
                if (!parity(x & z)) {
                    int sign = v[t] != v[t ^ x];
                    bool ok = true;
                    for (int i = 0; i < 32; ++i)
                        if (v[i ^ x] != ((sign ^ parity((t ^ i) & z)) ? -v[i] : v[i])) {
                            ok = false;
                            break;
                        }
                    count += ok;
                }
    return count == 32;
}
vector<Real32> choices(const Real32& v, int scale) {
    set<Real32> out;
    out.insert(Real32{});
    for (int x = 0; x < 32; ++x)
        for (int z = 0; z < 32; ++z)
            for (int s : {-1, 1}) {
                Real32 y;
                for (int j = 0; j < 32; ++j)
                    y[j] = v[j ^ x] * scale * s * (1 - 2 * parity(j & z));
                out.insert(y);
            }
    assert(out.size() == 65);
    return vector<Real32>(out.begin(), out.end());
}
int lift(int sign, array<Row, 3> rows, const Vec<5>& w, const Vec<5>& other, ostream& out) {
    Real32 a, b, c, u, v;
    for (int j = 0; j < 32; ++j) {
        auto entry = [&](int t) {
            int x = rows[t][j];
            assert(x == 1 || x == prime - 1 || x == 0);
            return x == prime - 1 ? -1 : x;
        };
        a[j] = entry(0);
        b[j] = entry(1);
        c[j] = entry(2);
        u[j] = w[j].a;
        v[j] = other[j].a;
        assert(!w[j].b && !other[j].b);
    }
    int d = 0, A = 0, B = 0, C0 = 0;
    for (int i = 0; i < 32 && !d; ++i)
        for (int j = 0; j < i && !d; ++j)
            for (int k = 0; k < j && !d; ++k) {
                d = minor3(a, b, c, i, j, k);
                A = minor3(u, b, c, i, j, k);
                B = minor3(a, u, c, i, j, k);
                C0 = minor3(a, b, u, i, j, k);
            }
    assert(d && A && B && C0);
    for (int j = 0; j < 32; ++j) assert(d * u[j] == A * a[j] + B * b[j] + C0 * c[j]);
    auto ra = choices(a, A), rb = choices(b, B), rc = choices(c, C0);
    int hits = 0;
    for (auto& x : ra)
        for (auto& y : rb) {
            Real32 t;
            for (int j = 0; j < 32; ++j) t[j] = d * v[j] - x[j] - y[j];
            for (auto& z : rc) {
                Real32 left;
                for (int j = 0; j < 32; ++j) left[j] = t[j] - z[j];
                if (real_stabilizer(left)) {
                    ++hits;
                    auto print = [&](const Real32& m, int scale, const Real32& n) {
                        array<int, 64> f;
                        for (int j = 0; j < 32; ++j) {
                            f[2 * j] = n[j] + scale * m[j];
                            f[(2 * j) ^ 9] = (n[j] - scale * m[j]) * (1 - 2 * (sign ^ parity(9 & (2 * j))));
                        }
                        for (int q : f) out << " " << q;
                    };
                    out << "identity " << sign << " " << d * 2;
                    print(a, A, x);
                    print(b, B, y);
                    print(c, C0, z);
                    print(Real32{}, 0, left);
                    out << '\n';
                }
            }
        }
    return hits;
}

bool stab3(const Vec<3>& a) {
    int pivot = 0;
    while (pivot < 8 && a[pivot] == C{}) ++pivot;
    if (pivot == 8) return true;
    int count = 0;
    for (int x = 0; x < 8; ++x)
        for (int z = 0; z < 8; ++z) {
            int phase = parity(x & z);
            C w = a[pivot].rot(phase);
            if (w == a[pivot ^ x].rot(2))
                phase += 2;
            else if (w != a[pivot ^ x])
                continue;
            bool ok = true;
            for (int j = 0; j < 8; ++j)
                if (a[j].rot(phase + 2 * parity(z & (j ^ pivot))) != a[j ^ x]) {
                    ok = false;
                    break;
                }
            count += ok;
        }
    return count == 8;
}

bool two4(const Vec<4>& a) {
    Groups<4> g;
    for (int j = 1; j < 256; ++j)
        for (int q : {j, j + 256}) g.good[q] = stab3(ops<4>[q].reduce(a));
    return g.contains();
}

void run(int threads) {
    (void)ops<4>;
    (void)ops<5>;
    (void)ops<6>;
    (void)value(C{1, 0});
    Vec<6> f;
    for (int x = 0; x < 64; ++x) f[x] = {((x < 8) ^ ((x & 7) == 0)) ? -1 : 1, 0};

    vector<tuple<int, int, int>> jobs;
    for (int i : {9, 1})
        for (int j : {0, 1, 8, 9})
            if (i && j <= i)
                for (int sign : {0, 1}) {
                    if (i == 1 && (sign != 1 || j != 0)) continue;
                    jobs.emplace_back(i, j, sign);
                }
    assert(jobs.size() == 9);
    vector<string> out(jobs.size());
    atomic<size_t> head{0};
    int nthreads = max(1, min(threads, (int)jobs.size()));
    vector<thread> pool;
    for (int t = 0; t < nthreads; ++t) {
        pool.emplace_back([&] {
            while (true) {
                size_t idx = head++;
                if (idx >= jobs.size()) return;
                auto [i, j, sign] = jobs[idx];
                int p = (i & 7) + 8 * (j & 7) + 64 * (i >> 3) + 512 * (j >> 3) + 4096 * sign;
                auto w = ops<6>[p].reduce(f);
                Groups<5> g;
                for (int l = 1; l < 1024; ++l)
                    for (int q : {l, l + 1024}) g.good[q] = two4(ops<5>[q].reduce(w));
                g.contains(5000);
                assert(g.found.size() < 5000);
                vector<Row> rpool;
                for (auto& c : g.found) rpool.push_back(reconstruct<5>(c));
                Row target{};
                for (int k = 0; k < 32; ++k) target[k] = value(w[k]);
                int hit = 0, extensions = 0;
                ostringstream os;
                for (int a = 0; a < int(rpool.size()); ++a)
                    for (int b = 0; b < a; ++b)
                        for (int c = 0; c < b; ++c)
                            if (sparse(32, target, {rpool[a], rpool[b], rpool[c]}, 3)) {
                                ++hit;
                                if (i == 9 && j == 9) {
                                    array<int, 3> sizes{};
                                    int k = 0;
                                    for (int m : {a, b, c})
                                        sizes[k++] = count_if(rpool[m].begin(), rpool[m].end(),
                                                              [](int x) { return x != 0; });
                                    sort(sizes.begin(), sizes.end());
                                    assert((sizes == array<int, 3>{1, 32, 32}));
                                    extensions +=
                                        lift(sign, {rpool[a], rpool[b], rpool[c]}, w, ops<6>[p ^ 4096].reduce(f), os);
                                }
                            }
                os << i << " " << j << " " << sign << " pass " << g.candidates.size()
                   << " groups " << g.found.size() << " hit " << hit << " lifts " << extensions << "\n";
                out[idx] = os.str();
            }
        });
    }
    for (auto& th : pool) th.join();
    for (const auto& s : out) cout << s;
}
}  // namespace pairs_mod

namespace cats_mod {
using Ray = array<int8_t, 64>;
using Basis = array<Ray, 4>;

int target_sign(int x, int k) { return (1 - 2 * ((x & 7) == 0)) * (k == 1 ? 1 : 1 - 2 * (x < 8)); }

vector<Basis> single() {
    vector<Basis> v;
    for (int m = 0; m < 15; ++m) {
        Basis b{};
        for (int x = 0; x < 8; ++x) {
            b[0][x] = m < 8 ? 2 * (x == m) : parity(x & (m - 7));
            b[1][x] = 1 - b[0][x];
        }
        v.push_back(b);
    }
    return v;
}

void run() {
    auto singles = single();
    set<Basis> known;
    vector<Basis> work;
    auto add = [&](Basis b) {
        sort(b.begin(), b.end());
        if (known.insert(b).second) work.push_back(b);
    };
    for (auto& a : singles)
        for (auto& b : singles)
            for (auto& c : singles)
                for (int sw : {0, 1}) {
                    Basis d{};
                    for (int x = 0; x < 8; ++x)
                        for (int y = 0; y < 8; ++y)
                            for (int j = 0; j < 4; ++j)
                                d[j][sw ? x * 8 + y : x + 8 * y] = a[j / 2][x] * (j < 2 ? b : c)[j % 2][y];
                    add(d);
                }
    assert(known.size() == 6525);
    ifstream file("raw.out");
    assert(file);
    string row;
    while (getline(file, row))
        if (row.starts_with("identity ")) {
            istringstream in(row.substr(9));
            int s, d;
            in >> s >> d;
            Basis b;
            for (auto& ray : b)
                for (int j = 0; j < 64; ++j) {
                    int a;
                    in >> a;
                    assert(in && d && a % d == 0);
                    ray[j] = a / d * target_sign(j, 2);
                }
            add(b);
        }
    vector<array<int, 64>> actions;
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j)
            if (i / 3 == j / 3) {
                array<int, 64> a;
                for (int x = 0; x < 64; ++x) a[x] = x ^ ((i == j || ((x >> j) & 1)) << i);
                actions.push_back(a);
            }
    for (size_t i = 6525; i < work.size(); ++i) {
        Basis b = work[i];
        for (auto& a : actions) {
            Basis t;
            for (int r = 0; r < 4; ++r)
                for (int j = 0; j < 64; ++j) t[r][j] = b[r][a[j]];
            add(t);
        }
    }
    assert(work.size() == 39453);
    map<Ray, Ray> normalized;
    for (auto& b : work) {
        for (int j = 0; j < 64; ++j) assert(b[0][j] + b[1][j] + b[2][j] + b[3][j] == 1);
        for (auto& v : b) {
            Ray ray = v;
            int c = *find_if(v.begin(), v.end(), [](int x) { return x != 0; });
            for (auto& x : ray) {
                assert(x % c == 0);
                x /= c;
            }
            auto [it, new_ray] = normalized.emplace(ray, v);
            assert(new_ray || it->second == v);
        }
    }
    assert(normalized.size() == 27556);
    // Verify directly on the full 27,556-ray catalog that every term factoring across
    // the (3,3) block cut has aligned three-qubit factors on both blocks.
    auto is_aligned_real3 = [](const array<int, 8>& s) -> bool {
        for (int h = 1; h < 8; ++h)
            for (int z = 0; z < 8; ++z) {
                bool supp_ok = true;
                for (int i = 0; i < 8; ++i)
                    if ((s[i] == 0) != (s[i ^ h] == 0)) {
                        supp_ok = false;
                        break;
                    }
                if (!supp_ok) continue;
                int ph = -1;
                bool eq = true;
                for (int i = 0; i < 8; ++i)
                    if (s[i] != 0) {
                        int d = ((s[i] < 0 ? 2 : 0) + 2 * parity(i & z) - (s[i ^ h] < 0 ? 2 : 0)) & 3;
                        if (ph < 0)
                            ph = d;
                        else if (ph != d) {
                            eq = false;
                            break;
                        }
                    }
                if (eq && ph != (z == 0 ? 0 : 2)) return false;
            }
        return true;
    };
    int product_terms = 0, misaligned_factors = 0;
    for (const auto& [key, val] : normalized) {
        (void)key;
        array<int, 64> raw{};
        int p0 = -1;
        for (int j = 0; j < 64; ++j) {
            raw[j] = int(val[j]) * target_sign(j, 2);
            if (raw[j] && p0 < 0) p0 = j;
        }
        assert(p0 >= 0);
        int x0 = p0 & 7, y0 = p0 >> 3;
        bool factors = true;
        for (int x = 0; x < 8 && factors; ++x)
            for (int y = 0; y < 8; ++y)
                if (raw[x + 8 * y] * raw[x0 + 8 * y0] != raw[x + 8 * y0] * raw[x0 + 8 * y]) {
                    factors = false;
                    break;
                }
        if (factors) {
            ++product_terms;
            array<int, 8> fa{}, fb{};
            for (int x = 0; x < 8; ++x) fa[x] = raw[x + 8 * y0];
            for (int y = 0; y < 8; ++y) fb[y] = raw[x0 + 8 * y];
            if (!is_aligned_real3(fa) || !is_aligned_real3(fb)) ++misaligned_factors;
        }
    }
    assert(product_terms > 0 && misaligned_factors == 0);
    cout << "Four-term identities " << work.size() << " distinct scaled terms " << normalized.size()
         << " product terms " << product_terms << " misaligned " << misaligned_factors << endl;
}
}  // namespace cats_mod

int main(int argc, char** argv) {
    assert(argc >= 2);
    string mode = argv[1];
    int threads = argc >= 3 ? stoi(argv[2]) : 1;
    assert(threads > 0);
    if (mode == "local_blocks")
        local_blocks_mod::run(threads);
    else if (mode == "pairs")
        pairs_mod::run(threads);
    else if (mode == "cats")
        cats_mod::run();
    else
        abort();
    return 0;
}
