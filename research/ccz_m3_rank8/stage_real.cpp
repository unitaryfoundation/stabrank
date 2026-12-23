#include "real.hpp"
#include <filesystem>

namespace stage_mod {
using namespace ::real;
using Four = array<int, 4>;
using MC = MR<6>;
using V = Real<6>;
using Out = pair<MC, int>;

struct Match {
    int budget = 3000000;
    set<Four> found;
    Four pick{};
    bool walk(const MC& w, const vector<Out>& cols, int r) {
        const int m = cols.size();
        if ((budget -= m + 1) < 0) return false;
        int k = -1, best = m + 1;
        for (int j = 0; j < 64; j++)
            if (w[j]) {
                int count = 0;
                for (auto& a : cols)
                    if (a.first[j] && ++count >= best) break;
                if (count < best) {
                    k = j;
                    best = count;
                    if (!count) return true;
                }
                if (r == 2) break;
            }
        if (k < 0) return false;
        if (r == 2) {
            vector<tuple<uint64_t, int, int>> keys;
            keys.reserve(m);
            for (auto& [a, id] : cols) {
                auto b = clearrow<6>(a, w, k);
                int z = 0;
                uint64_t key = 0;
                for (int j = 0; j < 64; j++)
                    if (b[j]) {
                        if (!z) z = reciprocal[b[j]];
                        key = key * 0x100000001b3ULL + uint64_t(j) * field + mult(z, b[j]);
                    }
                if (!z) {
                    if (a[k]) return false;
                    continue;
                }
                keys.emplace_back(key, mult(z, a[k]), id);
            }
            sort(keys.begin(), keys.end());
            for (int j = 1; j < (int)keys.size(); j++)
                for (int i = j - 1; i >= 0 && get<0>(keys[i]) == get<0>(keys[j]); --i)
                    if (get<1>(keys[i]) != get<1>(keys[j])) {
                        auto x = pick;
                        x[0] = get<2>(keys[i]);
                        x[1] = get<2>(keys[j]);
                        sort(x.begin(), x.end());
                        found.insert(x);
                        if (found.size() > 2000) return false;
                    }
            return true;
        }
        vector<Out> next;
        next.reserve(m);
        for (int i = 0; i < m; i++)
            if (cols[i].first[k]) {
                auto t = clearrow<6>(w, cols[i].first, k);
                next.clear();
                for (int j = 0; j < m; j++)
                    if (j > i || !cols[j].first[k])
                        next.emplace_back(clearrow<6>(cols[j].first, cols[i].first, k), cols[j].second);
                pick[r - 1] = cols[i].second;
                if (!walk(t, next, r - 1)) return false;
            }
        return true;
    }
};

int det4(Four a, Four b, Four c, Four d) {
    auto two = [](Four& a, Four& b, int i, int j) { return a[i] * b[j] - a[j] * b[i]; };
    return two(a, b, 0, 1) * two(c, d, 2, 3) - two(a, b, 0, 2) * two(c, d, 1, 3) +
           two(a, b, 0, 3) * two(c, d, 1, 2) + two(a, b, 1, 2) * two(c, d, 0, 3) -
           two(a, b, 1, 3) * two(c, d, 0, 2) + two(a, b, 2, 3) * two(c, d, 0, 1);
}

bool exact4(const V& w, const array<V, 4>& x, int& den, Four& coeff) {
    array<MC, 4> r;
    Four pivs;
    for (int j = 0; j < 4; j++) {
        auto a = convert<6>(x[j]);
        for (int i = 0; i < j; i++) a = clearrow<6>(a, r[i], pivs[i]);
        int i = 0;
        while (i < 64 && !a[i]) i++;
        if (i == 64) return false;
        pivs[j] = i;
        r[j] = a;
    }
    auto sub = [&](const V& y) { return Four{y[pivs[0]], y[pivs[1]], y[pivs[2]], y[pivs[3]]}; };
    auto a = sub(x[0]), b = sub(x[1]), c = sub(x[2]), d = sub(x[3]), v = sub(w);
    den = det4(a, b, c, d);
    assert(den != 0);
    coeff = {det4(v, b, c, d), det4(a, v, c, d), det4(a, b, v, d), det4(a, b, c, v)};
    for (int i = 0; i < 64; i++) {
        int val = 0;
        for (int j = 0; j < 4; j++) val += coeff[j] * x[j][i];
        if (val != w[i] * den) return false;
    }
    int h = abs(den);
    for (int c0 : coeff) h = gcd(h, c0);
    if (den < 0) h = -h;
    den /= h;
    for (int& c0 : coeff) c0 /= h;
    return true;
}

struct Compute {
    int u, v, id, threads;
    Vec<7> w;
    string dir;
    vector<int> reps;
    atomic<size_t> head{0};
    atomic<int> n_empty{0}, n_frames{0}, n_unknown{0}, n_solutions{0};
    int cap = 1900;

    Compute(int i, int a, int b, int n)
        : u(a), v(b), id(i), threads(n), dir("data/" + to_string(i) + "/") {
        makeorbits(u, v);
        w = measure<8>(measure<9>(cube(), 73, u & 511, u >> 9), 73, (v & 511) >> 1, v >> 9);
        filesystem::create_directories(dir);
        for (int t : labels<7>)
            if (orbit_root(t) == t) reps.push_back(t);
        mt19937 gen(3912);
        shuffle(reps.begin(), reps.end(), gen);
    }

    void run() {
        vector<thread> jobs;
        int nthreads = max(1, min(threads, (int)reps.size()));
        for (int j = 0; j < nthreads; j++)
            jobs.emplace_back([&] {
                while (true) {
                    size_t k = head++;
                    if (k >= reps.size()) return;
                    test(reps[k]);
                }
            });
        for (auto& th : jobs) th.join();
        cout << "Class " << id << " six-qubit tests " << reps.size()
             << " empty " << n_empty.load() << " frames " << n_frames.load()
             << " unknown " << n_unknown.load() << " solutions " << n_solutions.load() << endl;
    }

    void test(int t) {
        string path = dir + to_string(t) + ".txt";
        auto raw = ops<7>[t].reduce(w);
        V z;
        for (int j = 0; j < 64; j++) {
            z[j] = raw[j].a;
            assert(!raw[j].b);
        }
        Groups<6> g;
        ostringstream out;
        int nr = 0;
        for (int j : labels<6>)
            if (checkreal<5>(project<6>(z, j))) {
                g.good[j] = 1;
                nr++;
            }
        for (int i = 0; i < 8192; i++) out << char('0' + g.good[i]);
        out << "\n";
        vector<V> cols;
        int result = -1;
        int total = 0;
        if (nr < cap) {
            g.contains(320);
            if (g.found.size() < 320) {
                vector<Out> vv;
                for (auto& s : g.found) {
                    auto a = column<6>(s);
                    vv.emplace_back(convert<6>(a), vv.size());
                    cols.push_back(a);
                }
                Match st;
                if (st.walk(convert<6>(z), vv, 4)) {
                    result = 0;
                    for (auto stset : st.found) {
                        array<V, 4> arr;
                        for (int j = 0; j < 4; j++) arr[j] = cols[stset[j]];
                        int d;
                        Four c;
                        if (!exact4(z, arr, d, c)) continue;
                        if (find(c.begin(), c.end(), 0) != c.end()) {
                            result = -1;
                            break;
                        }
                        out << "frame " << d;
                        for (int j = 0; j < 4; j++) {
                            out << " " << c[j] << " ";
                            for (int y : arr[j]) out << (y == 0 ? '.' : y == 1 ? '+' : '-');
                        }
                        out << "\n";
                        result++;
                    }
                }
                total = st.found.size();
            }
        }
        if (result < 0)
            n_unknown++;
        else if (result == 0)
            n_empty++;
        else {
            n_frames++;
            n_solutions += result;
        }
        out << "summary " << t << " labels " << nr << " rays " << g.found.size()
            << " matches " << total << " frames " << result << "\n";
        ofstream f(path + ".tmp");
        f << out.str();
        f.close();
        assert(f);
        filesystem::rename(path + ".tmp", path);
    }
};

void run_batch(int threads) {
    real::prepare();
    real::initinv();
    int id, u, v;
    while (cin >> id >> u >> v) {
        Compute comp(id, u, v, threads);
        comp.run();
    }
}
}  // namespace stage_mod

namespace lifts_mod {
using string64 = real::Real<6>;
using R = real::Real<7>;
using W = array<int, 64>;
using Large = array<int, 128>;
using Pack = array<Large, 5>;
struct Frame {
    int den;
    array<int, 4> c;
    array<string64, 4> a;
};
struct Branch {
    int label;
    vector<Frame> frames;
};
struct Lookup {
    int u, v, id;
    Vec<7> w;
    string dir;
    vector<Branch> branches;
    bool banned[32768] = {};
    int weights[32768] = {};

    void load(int i, int a, int b) {
        id = i;
        u = a;
        v = b;
        dir = "data/" + to_string(id) + "/";
        w = measure<8>(measure<9>(cube(), 73, u & 511, u >> 9), 73, (v & 511) >> 1, v >> 9);
        makeorbits(u, v);
        int nr = 0;
        for (int t = 1; t < 32768; t++)
            if (t % 16384) {
                int r = orbit_root(t);
                weights[r]++;
                if (r != t) continue;
                if (ops<7>[t].phase & 1) {
                    banned[t] = true;
                    continue;
                }
                string path = dir + to_string(t) + ".txt";
                ifstream in(path);
                assert(in);
                string s;
                in >> s;
                assert(s.size() == 8192);
                Branch x{t, {}};
                while (in >> s && s == "frame") {
                    Frame f;
                    in >> f.den;
                    for (int j = 0; j < 4; j++) {
                        in >> f.c[j] >> s;
                        assert(s.size() == 64);
                        for (int k = 0; k < 64; k++) f.a[j][k] = s[k] == '+' ? 1 : s[k] == '-' ? -1 : 0;
                    }
                    x.frames.push_back(f);
                }
                assert(s == "summary");
                int r0, l, g, m, c;
                in >> r0 >> s >> l >> s >> g >> s >> m >> s >> c;
                assert(in && t == r0);
                if (c < 0) continue;
                assert(int(x.frames.size()) == c);
                if (!c)
                    banned[t] = true;
                else
                    branches.push_back(x);
                nr++;
            }
        sort(branches.begin(), branches.end(), [this](auto& a0, auto& b0) {
            return make_pair(a0.frames.size() * weights[b0.label], a0.label) <
                   make_pair(b0.frames.size() * weights[a0.label], b0.label);
        });
        cout << "Class " << id << " classified " << nr << " with frames " << branches.size()
             << " remaining labels " << remain() << endl;
    }

    int remain() const {
        int rem = 0;
        for (int j = 1; j < 32768; j++)
            if (!banned[j]) rem += weights[j];
        return rem;
    }

    bool allowed(const R& a) const {
        int t = 0;
        while (t < 128 && !a[t]) t++;
        assert(t < 128);
        int vs[7], k = 0;
        int piv[7]{};
        for (int j = t + 1; j < 128; j++)
            if (a[j]) {
                int h = t ^ j;
                while (h) {
                    int m = bit_width(unsigned(h)) - 1;
                    if (!piv[m]) {
                        piv[m] = h;
                        vs[k++] = h;
                        break;
                    }
                    h ^= piv[m];
                }
            }
        int zlist[128]{}, m = 1;
        for (int i = 0; i < k; i++) {
            for (int j = 0; j < m; j++) zlist[j + m] = zlist[j] ^ vs[i];
            m *= 2;
        }
        assert(m == count_if(a.begin(), a.end(), [](int x) { return x != 0; }));
        int first[128], link[128];
        fill_n(first, m, -1);
        for (int z = 0; z < 128; z++) {
            int c = 0;
            for (int i = 0; i < k; i++) c |= parity(z & vs[i]) << i;
            link[z] = first[c];
            first[c] = z;
        }
        for (int j = 0; j < m; j++) {
            int x = zlist[j], flip = a[t] != a[t ^ x];
            int c = 0;
            for (int i = 0; i < k; i++) c |= (flip ^ (a[t ^ vs[i]] != a[t ^ vs[i] ^ x])) << i;
            for (int z = first[c]; z >= 0; z = link[z]) {
                assert(!parity(z & x));
                int h = x + (z << 7) + ((flip ^ parity(z & t)) << 14);
                if (banned[orbit_root(h)]) return false;
            }
        }
        return true;
    }

    Large lift(int t, const W& x, const W& y) const {
        auto& q = ops<7>[t];
        Large a;
        if (q.x) {
            for (int j = 0; j < 64; j++) {
                a[q.left[j]] = x[j] + y[j];
                a[q.right[j]] = (x[j] - y[j]) * (1 - q.ph[j]);
            }
        } else {
            auto& p = ops<7>[t ^ 16384];
            for (int j = 0; j < 64; j++) {
                a[q.left[j]] = x[j];
                a[p.left[j]] = y[j];
            }
        }
        return a;
    }

    static R norm(const Large& a) {
        R out;
        int c = 0;
        for (int i = 0; i < 128; i++)
            if (a[i]) {
                c = a[i];
                break;
            }
        assert(c);
        for (int i = 0; i < 128; i++) {
            assert(!a[i] || abs(a[i]) == abs(c));
            out[i] = a[i] / c;
        }
        return out;
    }

    using List = vector<string64>;
    List expand(int t, const string64& x) const {
        List variants;
        W a;
        copy(x.begin(), x.end(), a.begin());
        int h = 0;
        while (h < 64 && !x[h]) h++;
        assert(h < 64);
        int first[64];
        int nc = 0;
        for (int j = 0; j < 64; j++) {
            bool ok = true;
            for (int k = 0; k < j; k++)
                if (x[h ^ j ^ k]) {
                    ok = false;
                    break;
                }
            if (ok) first[nc++] = j;
        }
        auto may = [&](const string64& b) {
            W ww;
            copy(b.begin(), b.end(), ww.begin());
            if (allowed(norm(lift(t, a, ww)))) variants.push_back(b);
        };
        may({});
        int seen = 0;
        for (int d = 0; d < nc; d++) {
            int f = first[d];
            for (int z = 0; z < 64; z++) {
                bool ok = true;
                for (int k = 0; k < z; k++) {
                    bool equal = true;
                    for (int i = 0; i < 64; i++)
                        if (x[i] && parity((i ^ h) & (k ^ z))) {
                            equal = false;
                            break;
                        }
                    if (equal) {
                        ok = false;
                        break;
                    }
                }
                if (!ok) continue;
                for (int sign : {1, -1}) {
                    string64 b;
                    for (int i = 0; i < 64; i++) b[i] = x[i ^ f] * sign * (1 - 2 * parity(i & z));
                    seen++;
                    may(b);
                }
            }
        }
        assert(seen == 128);
        return variants;
    }

    static bool ray6(const W& w) {
        int t = 0;
        while (t < 64 && !w[t]) t++;
        if (t == 64) return false;
        int m = 1, d[64] = {};
        for (int j = 1; j < 64; j++)
            if (w[t ^ j]) {
                if (abs(w[t ^ j]) != abs(w[t])) return false;
                if (m > 1 && bit_floor(unsigned(j)) <= bit_floor(unsigned(d[m - 1]))) continue;
                for (int k = 0; k < m; k++) {
                    int l = d[k] ^ j;
                    if (!w[t ^ l]) return false;
                    d[k + m] = l;
                }
                m *= 2;
            }
        if (count_if(w.begin(), w.end(), [](int x) { return x != 0; }) != m) return false;
        int q[64];
        for (int j = 0; j < m; j++) q[j] = w[t ^ d[j]] < 0;
        for (int bit = 1; bit < m; bit *= 2)
            for (int j = 0; j < m; j++)
                if (j & bit) q[j] ^= q[j ^ bit];
        for (int j = 0; j < m; j++)
            if (q[j] && popcount(unsigned(j)) > 2) return false;
        return true;
    }

    map<string64, List> cache;
    set<Pack> local;
    long long solved = 0;

    bool work(int t, Frame& f, long long budget, long long& tried) {
        auto y = ops<7>[t ^ 16384].reduce(w);
        W target;
        for (int j = 0; j < 64; j++) {
            assert(!y[j].b);
            target[j] = y[j].a * f.den;
        }
        const List* lists[4];
        long long cost = 1;
        for (int j = 0; j < 4; j++) {
            auto [it, ins] = cache.try_emplace(f.a[j]);
            if (ins) it->second = expand(t, f.a[j]);
            lists[j] = &it->second;
            cost *= lists[j]->size();
            if (!cost) return true;
        }
        if (cost + tried > budget) return false;
        tried += cost;
        int scale = f.den * (ops<7>[t].x ? 2 : 1);
        for (auto& a : *lists[0])
            for (auto& b : *lists[1])
                for (auto& c : *lists[2]) {
                    W base;
                    for (int i = 0; i < 64; i++)
                        base[i] = target[i] - f.c[0] * a[i] - f.c[1] * b[i] - f.c[2] * c[i];
                    for (auto& d : *lists[3]) {
                        W w0;
                        int mag = 0, ok = 1;
                        for (int i = 0; i < 64; i++) {
                            int v0 = w0[i] = base[i] - f.c[3] * d[i];
                            if (!v0) continue;
                            if (!mag)
                                mag = abs(v0);
                            else if (mag != abs(v0)) {
                                ok = 0;
                                break;
                            }
                        }
                        if (!ok || !mag || !ray6(w0)) continue;
                        Pack p;
                        p[4] = lift(t, {}, w0);
                        if (!allowed(norm(p[4]))) continue;
                        const string64* z[4] = {&a, &b, &c, &d};
                        for (int k = 0; k < 4; k++) {
                            W l, r;
                            for (int i = 0; i < 64; i++) {
                                l[i] = f.c[k] * f.a[k][i];
                                r[i] = f.c[k] * (*z[k])[i];
                            }
                            p[k] = lift(t, l, r);
                        }
                        for (int i = 0; i < 128; i++) {
                            int v0 = 0;
                            for (auto& x : p) v0 += x[i];
                            assert(v0 == w[i].a * scale);
                        }
                        int mult = 1;
                        for (auto& x : p)
                            for (int v0 : x)
                                if (v0 % scale) mult = 0;
                        if (!mult) return false;
                        for (auto& x : p)
                            for (int& v0 : x) v0 /= scale;
                        sort(p.begin(), p.end());
                        local.insert(p);
                    }
                }
        return true;
    }

    void inspect(long long budget, int repetitions, bool groups) {
        for (int r = 0; r < repetitions; r++) {
            int change = 0;
            for (auto& x : branches) {
                int t = x.label;
                if (banned[t]) continue;
                local.clear();
                cache.clear();
                bool ok = true;
                long long tried = 0;
                for (auto& f : x.frames)
                    if (!work(t, f, budget, tried)) {
                        ok = false;
                        break;
                    }
                if (!ok) continue;
                change++;
                solved += local.size();
                banned[t] = true;
                cout << "label " << t << " frames " << x.frames.size() << " combinations " << tried
                     << " results " << local.size() << " remaining " << remain() << endl;
                for (auto& p : local) {
                    cout << "solution " << t;
                    for (auto& a : p) {
                        int c = *find_if(a.begin(), a.end(), [](int v0) { return v0 != 0; });
                        cout << " " << c << " ";
                        for (int v0 : a) cout << (!v0 ? '.' : v0 == c ? '+' : '-');
                    }
                    cout << "\n";
                }
            }
            cout << "Pass " << r << " removed " << change << " remaining " << remain()
                 << " solutions " << solved << endl;
            if (!change) break;
        }
        string mask;
        mask.reserve(32768);
        for (int i = 0; i < 32768; i++) mask += banned[orbit_root(i)] ? '0' : '1';
        mask[0] = mask[16384] = '0';
        ofstream out("remaining" + to_string(id) + ".txt");
        out << mask << '\n';
        assert(out);
        if (groups) {
            Groups<7> g;
            for (int i = 1; i < 32768; i++) g.good[i] = mask[i] == '1';
            g.contains(20000);
            map<int, int> shapes;
            for (auto& s : g.found) {
                int k = 0;
                for (int j : s) k += !(j & 127);
                shapes[128 / k]++;
            }
            cout << "remainder " << g.found.size();
            for (auto [a, b] : shapes) cout << " " << a << "x" << b;
            cout << endl;
        }
    }
};
}  // namespace lifts_mod

int main(int argc, char** argv) {
    assert(argc >= 2);
    string mode = argv[1];
    if (mode == "stage_batch") {
        assert(argc >= 3);
        stage_mod::run_batch(stoi(argv[2]));
    } else if (mode == "lifts") {
        assert(argc == 8);
        lifts_mod::Lookup l;
        l.load(stoi(argv[2]), stoi(argv[3]), stoi(argv[4]));
        l.inspect(stoll(argv[5]), stoi(argv[6]), stoi(argv[7]) != 0);
    } else {
        abort();
    }
    return 0;
}
