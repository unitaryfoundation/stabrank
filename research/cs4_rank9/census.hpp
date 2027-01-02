// Rebuild the list of possible second measurements.
#pragma once
#include "quartets.hpp"
#include "transport.hpp"

#include <fstream>
using namespace maps;

namespace census {
struct CasesSeen {
    vector<Text> entries;
    vector<int> tag;
    map<vector<pair<int, int>>, vector<int>> hist;
    long long nodes = 0;
    int others = 0, grid = 0, filtered = 0;
    int match(const V &b) {
        Text B(b);
        auto &v = hist[B.stat];
        for (int j : v) {
            auto &A = entries[j];
            Match M(A, B);
            M.limit = 80;
            mt19937 gen(1157);
            for (int k = 0; k < 8; k++) {
                if (M.match()) {
                    Map witness(M);
                    return tag[j];
                }
                for (auto &[m, z] : A.buckets) {
                    shuffle(z.begin(), z.end(), gen);
                }
                for (auto &[m, z] : B.buckets) {
                    shuffle(z.begin(), z.end(), gen);
                }
            }
        }
        return -1;
    }
    void add(const V &b, int id) {
        Text B(b);
        hist[B.stat].push_back(entries.size());
        entries.push_back(std::move(B));
        tag.push_back(id);
    }
    int inspect(int p, int q) {
        Chart H(p, q);
        assert(norm(H.v) && H.n >= 4 && H.n <= 6);
        int j = match(H.v);
        if (j >= 0) {
            return j;
        }
        int d = H.d;
        assert(d >= 32);
        V a = H.v;
        simplify(a);
        assert(primitive(a)[0] * 2 <= 256);
        Study S(a);
        assert(!S.rays);
        if (S.yes >= 3 * (d - 1)) {
            cerr << "triplet check " << p << " " << q << " " << S.yes << endl;
            abort();
        }
        if (S.yes) {
            auto t = S.solve(true);
            if (t.triple || !t.sol.empty()) {
                cerr << "unmatched " << p << " " << q << " " << S.yes << endl;
                abort();
            }
        }
        bool try_grid = true;
        if (d == 64) {
            auto e = primitive(a);
            auto out = attempt<6>(e.data());
            nodes += out.first;
            if (out.second < 4 * (d - 1)) {
                try_grid = false;
            }
        }
        if (try_grid) {
            grid++;

            Solver g(H);
            survey(H, g);
            assert(g.solutions.empty());
        } else {
            filtered++;
        }
        others++;
        add(a, 0);
        return 0;
    }
};
} // namespace census
void census_run() {
    census::CasesSeen C;
    int id, p, q, num;
    ifstream leaders("positive");
    set<int> active;
    while (leaders >> id >> p >> q) {
        assert(id > 0 && active.insert(id).second);
        Chart H(p, q);
        C.add(H.v, id);
    }
    assert(active.size() == 14);
    ifstream input("ordered");
    ofstream permitted(".permit");
    set<int> present;
    int n = 0, s = 0;
    while (input >> p >> q >> num) {
        int i = C.inspect(p, q);
        if (i) {
            present.insert(i);
            s++;
            permitted << p << " " << q << " " << i << " " << num << endl;
        }
        ++n;
        if (n % 500 == 0) {
            cout << "Processed " << n << " ordered measurements." << endl;
        }
    }
    assert(present == active && n == 2902 && s == 68);
    assert(input.eof() && leaders.eof());
    permitted.close();
    assert(permitted);
    cout << "Ordered orbits: " << n << ", retained: " << s
         << ", rejected representatives: " << C.others << ", basis searches: " << C.grid << endl;
}
