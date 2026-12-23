// Stage 2: four-term classification and 52 weighted quartet list builder (parallelized).
#include "four.hpp"
#include <atomic>
#include <filesystem>
#include <mutex>
#include <sstream>
#include <thread>

using namespace lift4;

static void run_four(int jobs, bool first_only) {
    vector<pair<int, int>> items;
    int a, b;
    while (scanf("%d %d", &a, &b) == 2) items.emplace_back(a, b);
    for (int i = 1; i <= 256; i++) spectra[i].init(i);
    vector<string> out(items.size());
    atomic<size_t> next{0};
    vector<thread> workers;
    for (int t = 0; t < jobs; ++t) {
        workers.emplace_back([&]() {
            while (true) {
                size_t idx = next.fetch_add(1);
                if (idx >= items.size()) break;
                auto [ia, ib] = items[idx];
                V v = project10(ia, ib);
                assert(norm(v) > 0);
                vector<Split> gc;
                V h = compress(v, gc);
                simplify(h);
                assert(h.size() == 64 || h.size() == 128);
                Learn L(h);
                auto r = search(L, first_only);
                if (r.sol.empty() && !r.triple) {
                    assert(L.yes < 3 * ((int)h.size() - 1));
                }
                ostringstream os;
                os << ia << " " << ib << " " << lg(h.size()) << " " << L.ct << " " << L.yes << " "
                   << L.row.size() << " " << r.sol.size() << " " << int(r.triple) << " "
                   << r.joins << " " << r.meet << " " << r.unpaired << " " << r.alphabet << " "
                   << r.exact << "\n";
                out[idx] = os.str();
            }
        });
    }
    for (auto& w : workers) w.join();
    size_t printed = 0;
    for (auto& s : out) {
        assert(!s.empty());
        fputs(s.c_str(), stdout);
        ++printed;
    }
    assert(printed == items.size());
}

static mutex io_mu;

static void cache_work(int p, int q) {
    string path = "catalog/" + to_string(p) + "_" + to_string(q) + ".bin";
    assert(!filesystem::exists(path));
    auto v = project10(p, q);
    vector<Split> gc;
    auto h = compress(v, gc);
    int f = simplify(h);
    assert(h.size() == 64 || h.size() == 128);
    Learn L(h);
    assert(L.yes < 3 * ((int)h.size() - 1));
    auto r = search(L, false);
    assert(!r.triple && r.sol.size());
    map<array<int, 6>, int> hist;
    ofstream out(path + ".part", ios::binary);
    for (auto& l : r.sol) {
        array<int, 6> t = {};
        int k = 0;
        vector<vector<int>> groups;
        V sum(128);
        for (auto& col : l) {
            V u = scale(col, f);
            if (gc.size()) u = gc[0].join(u, V(64));
            else u = scale(u, 2);
            sum = add(sum, u);
            assert(ray(u));
            auto w = expectations(u);
            for (auto& g : groups) {
                int s = 1;
                for (int a : g) s += (a > 0 ? w[a] : -w[-a]) == w[0];
                t[k++] = lg(s);
            }
            groups.push_back(checks(w));
            array<short, 256> a;
            for (int i = 0; i < 128; i++) {
                assert(abs(u[i].r) < 32768 && abs(u[i].i) < 32768);
                a[2 * i] = u[i].r;
                a[2 * i + 1] = u[i].i;
            }
            out.write((const char*)a.data(), sizeof(a));
            assert(out);
        }
        assert(sum == scale(v, 16));
        sort(t.begin(), t.end(), greater<int>());
        assert(t[0] >= 3);
        hist[t]++;
    }
    out.close();
    assert(out);
    filesystem::rename(path + ".part", path);
    lock_guard guard(io_mu);
    printf("%d %d %lu %lu", p, q, r.sol.size(), gc.size());
    for (auto [a, c] : hist) {
        printf(" ");
        for (int x : a) printf("%d", x);
        printf(":%d", c);
    }
    puts("");
    fflush(stdout);
}

static void run_cache(int jobs) {
    struct Job { int p, q; };
    int p, q;
    vector<Job> jlist;
    while (scanf("%d%d", &p, &q) == 2) jlist.push_back({p, q});
    for (int i = 1; i <= 256; i++) spectra[i].init(i);
    atomic<size_t> next{0};
    vector<thread> workers;
    for (int t = 0; t < jobs; ++t) {
        workers.emplace_back([&]() {
            while (true) {
                size_t j = next.fetch_add(1);
                if (j >= jlist.size()) break;
                cache_work(jlist[j].p, jlist[j].q);
            }
        });
    }
    for (auto& w : workers) w.join();
}

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    string mode = argv[1];
    int jobs = argc > 2 ? max(1, atoi(argv[2])) : max(1u, thread::hardware_concurrency());
    if (mode == "four") run_four(jobs, true);
    else if (mode == "cache") run_cache(jobs);
    else return 2;
    return 0;
}
