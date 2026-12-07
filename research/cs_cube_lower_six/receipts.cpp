// Rebuild a joint-projector witness for each ordered pair from its physical columns.
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using Word = std::uint64_t;
struct Ray { Word support, low, high; };
struct Axis { int x, z, sign; };

int weight(Word x) { return __builtin_popcountll(x); }
int phase(Ray ray, int i) { return ((ray.low >> i) & 1) + 2*((ray.high >> i) & 1); }
int encode(Axis p) { return (p.x << 7) | (p.z << 1) | int(p.sign < 0); }

// List the signed Paulis for which (I+P) annihilates the column.
std::vector<Axis> annihilators(Ray ray) {
    std::vector<Axis> result;
    for (int x=0; x<64; ++x) for (int z=0; z<64; ++z) {
        if (!x && !z) continue;
        int sign = 0;
        bool consistent = true;
        for (Word mask=ray.support; mask; mask &= mask-1) {
            const int a=__builtin_ctzll(mask), b=a^x;
            if (!((ray.support >> b) & 1)) { consistent=false; break; }
            const int relative=(phase(ray,a)+weight(x&z)+2*weight(a&z)-phase(ray,b)+4)%4;
            if ((relative & 1) || (sign && sign != 1-relative)) { consistent=false; break; }
            sign=1-relative;
        }
        if (consistent) result.push_back({x,z,-sign});
    }
    if (result.size()!=63) throw std::runtime_error("wrong number of nonidentity stabilizers");
    return result;
}

// Multiply the signed Paulis in the convention i^wt(x&z) X^x Z^z.
Word subgroup(Axis a, Axis b) {
    const int x=a.x^b.x, z=a.z^b.z;
    if ((!x && !z) || ((weight(a.x&b.z)+weight(a.z&b.x))&1)) return 0;
    const int e=weight(a.x&a.z)+weight(b.x&b.z)+2*weight(a.z&b.x)-weight(x&z)
                +2*int(a.sign!=b.sign);
    if (e%2) throw std::runtime_error("non-Hermitian product");
    const int sign=((e%4+4)%4)==2 ? -1 : 1;
    std::array<int,3> ids={encode(a),encode(b),encode({x,z,sign})};
    std::sort(ids.begin(),ids.end());
    return Word(ids[0]) | (Word(ids[1])<<13) | (Word(ids[2])<<26);
}

Ray ray(const std::string& s,const std::string& l,const std::string& h) {
    return {std::stoull(s,nullptr,16),std::stoull(l,nullptr,16),std::stoull(h,nullptr,16)};
}

int main(int argc,char** argv) {
    if (argc!=4) return 2;
    std::ifstream orbit_file(argv[1]), first_file(argv[2]), pair_file(argv[3]);
    if (!orbit_file || !first_file || !pair_file) return 2;
    std::unordered_map<Word,int> orbits;
    Word group; int label;
    while (orbit_file>>group>>label)
        if (!orbits.emplace(group,label).second) throw std::runtime_error("duplicate signed subgroup");
    if (orbits.size()!=541728) throw std::runtime_error("incorrect signed orbit union");
    std::string header,s,l,h;
    std::getline(first_file,header); std::getline(pair_file,header);
    int id, multiplicity, score;
    std::map<int,std::vector<Axis>> first;
    while (first_file>>id>>multiplicity>>score>>s>>l>>h) first.emplace(id,annihilators(ray(s,l,h)));
    if (first.size()!=44) throw std::runtime_error("first-orbit count");
    int index=0;
    std::cout<<"pair_id\tkey\tx1\tz1\te1\tx2\tz2\te2\n";
    while (pair_file>>id>>multiplicity>>score>>s>>l>>h) {
        const auto candidates=annihilators(ray(s,l,h));
        bool found=false;
        for (const Axis a:first.at(id)) {
            for (const Axis b:candidates) {
                const auto it=orbits.find(subgroup(a,b));
                if (it==orbits.end()) continue;
                std::cout<<index<<'\t'<<it->second<<'\t'<<a.x<<'\t'<<a.z<<'\t'<<a.sign
                         <<'\t'<<b.x<<'\t'<<b.z<<'\t'<<b.sign<<'\n';
                found=true;
                break;
            }
            if (found) break;
        }
        if (found==(index==5735)) throw std::runtime_error("unexpected exceptional-pair coverage");
        ++index;
    }
    if (index!=13187 || !pair_file.eof()) throw std::runtime_error("incomplete ordered-pair table");
    return 0;
}
