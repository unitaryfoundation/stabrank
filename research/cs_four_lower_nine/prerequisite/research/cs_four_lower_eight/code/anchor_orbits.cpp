// Traverse target-preserving signed-Pauli symmetries of eight-qubit rays.
// Input is one fidelity score and eight signed independent generators per row.
// Chosen generating maps are supplied as a table by anchor_orbits.py.
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <unordered_map>
#include <vector>

using Ray = std::array<uint32_t, 8>;
using Image = std::vector<uint32_t>;

struct Hash {
    size_t operator()(const Ray& a) const {
        uint64_t h = 0x9e3779b97f4a7c15ULL;
        for (uint32_t p : a) {
            h ^= p + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        }
        return h;
    }
};

static inline int pop(uint32_t u) { return __builtin_popcount(u); }

static inline uint32_t multiply(uint32_t p, uint32_t q) {
    const uint32_t x = (p >> 8) & 255, z = p & 255;
    const uint32_t y = (q >> 8) & 255, w = q & 255;
    const int e = pop(x & z) + pop(y & w) + 2 * pop(z & y) - pop((x ^ y) & (z ^ w));
    return (p ^ q) ^ ((uint32_t(e) & 2) << 15);
}

static Ray rref(Ray a) {
    int pivot = 0;
    for (int bit=0; bit<16 && pivot<8; ++bit) {
        const uint32_t mask = 1u << bit;
        int j = pivot;
        while (j < 8 && !(a[j] & mask)) ++j;
        if (j == 8) continue;
        std::swap(a[j], a[pivot]);
        const uint32_t row=a[pivot];
        for (int i=0; i<8; ++i) {
            if (i != pivot && (a[i] & mask)) a[i] = multiply(row, a[i]);
        }
        ++pivot;
    }
    if (pivot != 8) throw std::runtime_error("dependent generators");
    return a;
}

int main(int argc, char** argv) {
    if (argc != 4) return 2;
    std::ifstream seeds(argv[1]), in(argv[2], std::ios::binary);
    std::ofstream out(argv[3]);
    if (!seeds || !in || !out) return 2;
    uint32_t count = 0;
    in.read(reinterpret_cast<char*>(&count), sizeof(count));
    if (count == 0 || count > 8) throw std::runtime_error("map count");
    std::vector<Image> maps(count, Image(1<<17));
    for (auto& m: maps) {
        in.read(reinterpret_cast<char*>(m.data()), sizeof(uint32_t) * m.size());
        if (!in) throw std::runtime_error("short map");
    }
    std::unordered_map<Ray, int, Hash> seen;
    seen.reserve(1900000);
    int f;
    while (seeds >> f) {
        Ray a;
        for (auto& x: a) if (!(seeds >> x)) return 3;
        a = rref(a);
        auto it = seen.find(a);
        if (it != seen.end()) {
            if (it->second != f) throw std::runtime_error("score disagreement");
            continue;
        }
        std::vector<Ray> orbit(1, a);
        seen[a] = f;
        Ray rep = a;
        for (size_t i=0; i<orbit.size(); ++i) {
            const Ray r = orbit[i];
            for (const auto& m: maps) {
                Ray q;
                for (size_t j=0; j<8; ++j) q[j]=m[r[j]];
                q = rref(q);
                auto result = seen.emplace(q, f);
                if (result.second) {
                    orbit.push_back(q);
                    if (q < rep) rep = q;
                } else if (result.first->second != f) {
                    throw std::runtime_error("collision of distinct scores");
                }
            }
        }
        out << f << '\t' << orbit.size();
        for (const auto& p: rep) out << '\t' << p;
        out << '\n';
    }
    std::cout << "visited " << seen.size() << " signed stabilizer groups\n";
}
