#include "core.hpp"

namespace {
int expectation(const Vec<7>& w, int t) {
    auto& q = ops<7>[t];
    C e{};
    for (int j = 0; j < 128; j++) {
        C h = w[j ^ q.x];
        e = e + w[j].rot(q.phase + 2 * parity(j & q.z)) * C{h.a, -h.b};
    }
    assert(!e.b);
    return e.a;
}

array<int, 16384> make_basis40() {
    array<int, 16384> basis{};
    mt19937 gen(40);
    for (int m = 1; m < 16384;) {
        int t = gen() % 16383 + 1;
        if (find(basis.begin(), basis.begin() + m, t) != basis.begin() + m) continue;
        for (int i = 0; i < m; i++) basis[m + i] = basis[i] ^ t;
        m *= 2;
    }
    return basis;
}

void run_lower(int threads) {
    make(true);
    int id, u, v;
    while (cin >> id >> u >> v) {
        assert(parity(73 & v) == parity(146 & u));
        auto w = measure<8>(measure<9>(cube(), 73, u & 511, u >> 9), 73, (v & 511) >> 1, v >> 9);
        Groups<7> g;
        vector<int> work;
        work.reserve(32766);
        for (int i = 1; i < 32768; i++)
            if (i != 16384) work.push_back(i);
        atomic<size_t> head{0};
        int nthreads = max(1, min(threads, (int)work.size()));
        vector<thread> pool;
        for (int t = 0; t < nthreads; ++t) {
            pool.emplace_back([&] {
                while (true) {
                    size_t idx = head++;
                    if (idx >= work.size()) return;
                    int i = work[idx];
                    if (canbethree(ops<7>[i].reduce(w))) g.good[i] = 1;
                }
            });
        }
        for (auto& th : pool) th.join();
        g.contains();
        assert(g.found.empty());
        int supp = count_if(w.begin(), w.end(), [](C c) { return c.norm() != 0; });
        cout << "class " << id << " allowed " << g.candidates.size()
             << " groups " << g.found.size() << " target " << supp << endl;
    }
}

void run_lower28(int threads) {
    make(true);
    for (int id : {5, 28}) {
        auto w = id == 28
                     ? measure<8>(measure<9>(cube(), 73, 200, 0), 73, 97, 0)
                     : measure<8>(measure<9>(cube(), 73, 0, 0), 73, 36, 1);
        Groups<7> g;
        vector<int> work;
        work.reserve(32766);
        for (int i = 1; i < 16384; i++) {
            work.push_back(i);
            work.push_back(i + 16384);
        }
        atomic<size_t> head{0};
        int nthreads = max(1, min(threads, (int)work.size()));
        vector<thread> pool;
        for (int t = 0; t < nthreads; ++t) {
            pool.emplace_back([&] {
                while (true) {
                    size_t idx = head++;
                    if (idx >= work.size()) return;
                    int j = work[idx];
                    g.good[j] = canbethree(ops<7>[j].reduce(w)) ? 1 : 0;
                }
            });
        }
        for (auto& th : pool) th.join();
        ofstream conflict("lower" + to_string(id) + ".bits");
        for (int i = 0; i < 32768; i++) conflict << int(g.good[i]);
        conflict << '\n';
        assert(conflict);
        g.contains(1000);
        int maxsize = 0;
        for (auto& group : g.found) {
            int diag = 0;
            for (int i : group)
                if (!(i & 127)) diag++;
            maxsize = max(maxsize, 128 / diag);
        }
        int support = count_if(w.begin(), w.end(), [](C z) { return z.norm() != 0; });
        cout << "Class " << id << ". Labels " << g.candidates.size()
             << " groups " << g.found.size() << " largest support " << maxsize
             << " target " << support << endl;
        assert(g.found.size() < 1000 && 4 * maxsize < support);
    }
}

void run_proof_batch(int threads) {
    make(true);
    const auto basis = make_basis40();
    int id, u, v, prof;
    while (cin >> id >> u >> v >> prof) {
        assert(0 <= prof && prof <= 2);
        assert(parity(73 & v) == parity(146 & u));
        makeorbits(u, v);
        auto w = measure<8>(measure<9>(cube(), 73, u & 511, u >> 9), 73, (v & 511) >> 1, v >> 9);
        int entries = count_if(w.begin(), w.end(), [](C z) { return z.norm() != 0; });
        int first[32768] = {};
        for (int a : basis)
            if (a)
                for (int i : {a, a + 16384}) {
                    int j = orbit_root(i);
                    if (!first[j]) first[j] = i;
                }
        vector<int> reps;
        for (int i = 1; i < 32768; i++)
            if (i != 16384 && orbit_root(i) == i) {
                assert(first[i] != 0);
                reps.push_back(i);
            }
        vector<unsigned char> rep_pass(reps.size(), 0);
        atomic<size_t> head{0};
        int nthreads = max(1, min(threads, (int)reps.size()));
        vector<thread> pool;
        for (int t = 0; t < nthreads; ++t) {
            pool.emplace_back([&] {
                while (true) {
                    size_t idx = head++;
                    if (idx >= reps.size()) return;
                    int r = reps[idx];
                    rep_pass[idx] = check6_profile(ops<7>[first[r]].reduce(w), prof) ? 1 : 0;
                }
            });
        }
        for (auto& th : pool) th.join();

        string bits(32768, '0');
        for (size_t idx = 0; idx < reps.size(); ++idx) bits[reps[idx]] = rep_pass[idx] ? '1' : '0';
        Groups<7> groups;
        int total = 0;
        for (int i = 1; i < 32768; i++)
            if (i != 16384) {
                int j = orbit_root(i);
                assert(j <= i);
                if (i == j) {
                    ++total;
                } else {
                    assert(expectation(w, i) == expectation(w, j));
                    bits[i] = bits[j];
                }
                groups.good[i] = bits[i] == '1';
            }
        groups.contains(5000);
        assert(groups.found.size() < 5000);
        int largest = 0;
        map<int, int> shapes;
        for (auto& g : groups.found) {
            int diag = 0;
            for (auto i : g) diag += !(i & 127);
            largest = max(largest, 128 / diag);
            shapes[128 / diag]++;
        }
        cout << "case " << id << " masks " << u << " " << v << " orbits " << total
             << " allowed " << groups.candidates.size() << " rays " << groups.found.size() << " sizes";
        for (auto [size, k] : shapes) cout << " " << size << "x" << k;
        cout << " target " << entries;
        if (5 * largest >= entries) {
            cout << endl;
            findspan::reset();
            if (id == 5 || id == 28) findspan::pairtest(groups, id);
            ostringstream span_out;
            bool hits = findspan::smallspan(w, groups, u, v, span_out);
            cout << span_out.str();
            if (id == 5 || id == 28) {
                assert(hits);
                ofstream f("all" + to_string(id) + ".out");
                f << span_out.str();
                assert(f);
                cout << "Candidate spans require direct verification." << endl;
            } else {
                assert(!hits);
                cout << "Sparse span excluded." << endl;
            }
        } else {
            assert(id != 5 && id != 28);
            cout << " cover excluded" << endl;
        }
    }
}

void run_residual(int id, int u, int v) {
    assert(parity(73 & v) == parity(146 & u));
    makeorbits(u, v);
    auto w = measure<8>(measure<9>(cube(), 73, u & 511, u >> 9), 73, (v & 511) >> 1, v >> 9);
    int entries = count_if(w.begin(), w.end(), [](C z) { return z.norm() != 0; });
    ifstream in("remaining" + to_string(id) + ".txt");
    string saved;
    in >> saved;
    assert(saved.size() == 32768);
    Groups<7> groups;
    int total = 0;
    for (int i = 1; i < 32768; i++)
        if (i != 16384) {
            int j = orbit_root(i);
            assert(j <= i);
            if (i == j) {
                ++total;
            } else {
                assert(expectation(w, i) == expectation(w, j));
                assert(saved[i] == saved[j]);
            }
            groups.good[i] = saved[i] == '1';
        }
    groups.contains(5000);
    assert(groups.found.size() < 5000);
    int largest = 0;
    map<int, int> shapes;
    for (auto& g : groups.found) {
        int diag = 0;
        for (auto i : g) diag += !(i & 127);
        largest = max(largest, 128 / diag);
        shapes[128 / diag]++;
    }
    cout << "case " << id << " masks " << u << " " << v << " orbits " << total
         << " allowed " << groups.candidates.size() << " rays " << groups.found.size() << " sizes";
    for (auto [size, k] : shapes) cout << " " << size << "x" << k;
    cout << " target " << entries;
    if (5 * largest >= entries) {
        cout << endl;
        findspan::reset();
        bool hits = findspan::smallspan(w, groups, u, v, cout);
        assert(!hits);
        cout << "Sparse span excluded." << endl;
    } else {
        cout << " cover excluded" << endl;
    }
}

void run_odd_batch(int threads) {
    make(true);
    const auto basis = make_basis40();
    int id, u, v;
    while (cin >> id >> u >> v) {
        assert(parity(73 & v) == parity(146 & u));
        makeorbits(u, v);
        auto w = measure<8>(measure<9>(cube(), 73, u & 511, u >> 9), 73, (v & 511) >> 1, v >> 9);
        assert(all_of(w.begin(), w.end(), [](C z) { return !z.b; }));
        int first[32768] = {};
        for (int a : basis)
            if (a && parity((a >> 7) & a & 127))
                for (int i : {a, a + 16384}) {
                    int j = orbit_root(i);
                    assert(parity((j >> 7) & j & 127));
                    if (!first[j]) first[j] = i;
                }
        vector<int> reps;
        for (int i = 1; i < 32768; i++)
            if (first[i]) reps.push_back(i);
        atomic<size_t> head{0};
        atomic<int> bad{0};
        int nthreads = max(1, min(threads, (int)reps.size()));
        vector<thread> pool;
        for (int t = 0; t < nthreads; ++t) {
            pool.emplace_back([&] {
                while (true) {
                    size_t idx = head++;
                    if (idx >= reps.size()) return;
                    int r = reps[idx];
                    if (check<6, 2>(ops<7>[first[r]].reduce(w))) bad++;
                }
            });
        }
        for (auto& th : pool) th.join();
        assert(!bad.load());
        cout << "class " << id << " odd representatives " << reps.size()
             << " possible " << bad.load() << endl;
        assert(bad.load() == 0);
    }
}

void run_dump_cube() {
    auto f = cube();
    for (int i = 0; i < 512; ++i) {
        assert(f[i].b == 0 && (f[i].a == 1 || f[i].a == -1));
        cout << f[i].a << (i + 1 == 512 ? '\n' : ' ');
    }
}

void run_verify_sym_all() {
    int id, u, v;
    long long total_maps = 0;
    int n_classes = 0;
    while (cin >> id >> u >> v) {
        assert(id == n_classes++);
        makeorbits(u, v, true);
        total_maps += maps.size();
    }
    assert(n_classes == 30 && total_maps == 6384);
    cout << "Verified " << total_maps << " Clifford symmetry maps across " << n_classes << " classes." << endl;
}
}  // namespace

int main(int argc, char** argv) {
    assert(argc >= 2);
    string mode = argv[1];
    if (mode == "dump_cube") {
        run_dump_cube();
    } else if (mode == "verify_sym") {
        run_verify_sym_all();
    } else if (mode == "lower") {
        run_lower(argc >= 3 ? stoi(argv[2]) : 1);
    } else if (mode == "lower28") {
        run_lower28(argc >= 3 ? stoi(argv[2]) : 1);
    } else if (mode == "proof_batch") {
        assert(argc >= 3);
        run_proof_batch(stoi(argv[2]));
    } else if (mode == "residual") {
        assert(argc == 5);
        run_residual(stoi(argv[2]), stoi(argv[3]), stoi(argv[4]));
    } else if (mode == "odd_batch") {
        assert(argc >= 3);
        run_odd_batch(stoi(argv[2]));
    } else {
        abort();
    }
    return 0;
}
