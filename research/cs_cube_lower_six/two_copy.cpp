// Independent four-qubit enumeration. Compile with clang++ -O3 -std=c++17.
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <unordered_set>
#include <vector>

using Phase = std::array<unsigned char,16>;
using Row = std::array<uint32_t,16>;
using Coords = std::array<uint32_t,3>;
constexpr uint32_t prime = 65537;
const int realunit[5] = {1,0,-1,0,0};
const int imagunit[5] = {0,1,0,-1,0};
const uint32_t fieldunit[5] = {1,256,prime-1,prime-256,0};
std::vector<uint32_t> inverse;

void check(bool condition) {
    if (!condition) throw std::runtime_error("invariant failed");
}
uint32_t multiply(uint32_t x,uint32_t y) {
    return uint64_t(x)*y%prime;
}
uint32_t diff(uint32_t x,uint32_t y) {
    return x>=y ? x-y : x+prime-y;
}
uint64_t encode(const Phase &a, int dim) {
    uint64_t out=0;
    for (int j=0;j<dim;++j) out=(out<<3)|a[j];
    return out;
}
Phase canonical(const std::array<int,16> &re, const std::array<int,16> &im,int dim) {
    Phase out; out.fill(4);
    int idx=0;
    while (idx<dim && !re[idx] && !im[idx]) ++idx;
    check(idx<dim);
    for (int x=idx;x<dim;++x) {
        if (!re[x] && !im[x]) continue;
        bool ok=false;
        for (int p=0;p<4;++p) {
            if(re[x]==realunit[p]*re[idx]-imagunit[p]*im[idx] &&
               im[x]==realunit[p]*im[idx]+imagunit[p]*re[idx]) {
                out[x]=p;
                ok=true;
                break;
            }
        }
        check(ok);
    }
    return out;
}
std::vector<Phase> clifford_orbit(int n) {
    const int dim=1<<n;
    Phase start; start.fill(4); start[0]=0;
    std::vector<Phase> rays={start};
    std::unordered_set<uint64_t> seen={encode(start,dim)};
    auto add=[&](const Phase &a) {
        if (seen.insert(encode(a,dim)).second) rays.push_back(a);
    };
    for (size_t i=0;i<rays.size();++i) {
        const Phase a=rays[i];
        for (int b=0;b<n;++b) {
            const int bit=1<<b;
            std::array<int,16> re{}, im{};
            for (int x=0;x<dim;++x) if (!(x&bit)) {
                const int lo=a[x],hi=a[x^bit];
                re[x]=realunit[lo]+realunit[hi]; im[x]=imagunit[lo]+imagunit[hi];
                re[x^bit]=realunit[lo]-realunit[hi]; im[x^bit]=imagunit[lo]-imagunit[hi];
            }
            add(canonical(re,im,dim));
            for (int x=0;x<dim;++x) {
                int e=a[x];
                if(e!=4 && (x&bit)) e=(e+1)%4;
                re[x]=realunit[e]; im[x]=imagunit[e];
            }
            add(canonical(re,im,dim));
            for(int c : {b-1,b+1}) if(c>=0 && c<n) {
                for(int x=0;x<dim;++x) {
                    const int y=(x&bit) ? x^(1<<c) : x;
                    re[y]=realunit[a[x]]; im[y]=imagunit[a[x]];
                }
                add(canonical(re,im,dim));
            }
        }
    }
    return rays;
}
Row target(int n) {
    Row t{};
    for(int x=0;x<(1<<n);++x) {
        int count=0;
        for(int b=0;b<n;b+=2) if(((x>>b)&3)==3) ++count;
        t[x]=fieldunit[count%4];
    }
    return t;
}
std::vector<Row> embed(const std::vector<Phase>& rays,int dim) {
    std::vector<Row> arr(rays.size());
    for(size_t i=0;i<rays.size();++i)
        for(int x=0;x<dim;++x) arr[i][x]=fieldunit[rays[i][x]];
    return arr;
}
std::vector<Row> quotient_target(const std::vector<Row>& arr,const Row& t,int dim) {
    std::vector<Row> q=arr;
    for(size_t i=0;i<q.size();++i)
        for(int x=0;x<dim;++x) q[i][x]=diff(arr[i][x],multiply(arr[i][0],t[x]));
    return q;
}
std::map<int,int> local_plane_histogram() {
    auto local=clifford_orbit(2);
    check(local.size()==60);
    auto quot=quotient_target(embed(local,4),target(2),4);
    std::map<Row,int> counts;
    for(auto r:quot) {
        unsigned int first=0;
        while(first<4 && !r[first]) ++first;
        check(first<4);
        const auto scale=inverse[r[first]];
        for(int x=0;x<4;++x) r[x]=multiply(r[x],scale);
        ++counts[r];
    }
    std::map<int,int> hist;
    for(const auto& kv:counts) ++hist[kv.second];
    return hist;
}
std::vector<Coords> sample_affine(const std::vector<Row>& q) {
    std::mt19937 rng(79241);
    auto sample=[&]() {
        Row weights; for(auto& a:weights) a=rng()%prime;
        std::vector<uint32_t> out(q.size());
        for(size_t j=0;j<q.size();++j) {
            uint64_t sum=0;
            for(int i=0;i<16;++i) sum+=uint64_t(weights[i])*q[j][i];
            out[j]=sum%prime;
        }
        return out;
    };
    std::vector<uint32_t> chart;
    do {chart=sample();} while(std::find(chart.begin(),chart.end(),0)!=chart.end());
    std::vector<Coords> points(q.size());
    std::set<Coords> unique;
    do {
        unique.clear();
        for(int i=0;i<3;++i) {
            auto coord=sample();
            for(size_t j=0;j<q.size();++j) points[j][i]=multiply(coord[j],inverse[chart[j]]);
        }
        unique.insert(points.begin(),points.end());
    } while(unique.size()!=q.size());
    return points;
}
int rank_rows(std::array<Row,4> m,int n) {
    int r=0;
    for(int j=0;j<16 && r<n;++j) {
        int k=r;
        while(k<n && !m[k][j]) ++k;
        if(k==n) continue;
        std::swap(m[r],m[k]);
        const uint32_t scale=inverse[m[r][j]];
        for(int i=r+1;i<n;++i) {
            if(!m[i][j]) continue;
            uint32_t c=multiply(m[i][j],scale);
            for(int x=j;x<16;++x) m[i][x]=diff(m[i][x],multiply(c,m[r][x]));
        }
        ++r;
    }
    return r;
}
bool product_ray(const Row& r) {
    for(int i=0;i<4;++i) for(int k=i+1;k<4;++k)
        for(int j=0;j<4;++j) for(int l=j+1;l<4;++l)
            if(multiply(r[4*i+j],r[4*k+l])!=multiply(r[4*i+l],r[4*k+j])) return false;
    return true;
}
int main() {
    inverse.resize(prime);
    inverse[1]=1;
    for(uint32_t j=2;j<prime;++j)
        inverse[j]=prime-multiply(prime/j,inverse[prime%j]);
    auto hist=local_plane_histogram();
    check(hist==std::map<int,int>{{1,42},{2,3},{3,4}});
    auto rays=clifford_orbit(4);
    check(rays.size()==36720);
    auto arr=embed(rays,16);
    auto t=target(4);
    auto pts=sample_affine(quotient_target(arr,t,16));
    std::cerr<<"Generated "<<rays.size()<<" four-qubit rays, checking all unordered anchor pairs.\n";
    constexpr int bits=17, size=1<<bits;
    std::vector<uint64_t> keytab(size);
    std::vector<int> stamp(size,-1),head(size),next(rays.size());
    std::set<int> participating;
    uint64_t pairs=0,filtered=0,valid=0;
    for(int a=0;a<int(rays.size());++a) {
        for(int b=a+1;b<int(rays.size());++b) {
            ++pairs;
            auto dx=diff(pts[b][0],pts[a][0]),dy=diff(pts[b][1],pts[a][1]),dz=diff(pts[b][2],pts[a][2]);
            uint64_t key;
            if(dx) key=(uint64_t(multiply(dy,inverse[dx]))<<17)|multiply(dz,inverse[dx]);
            else if(dy) key=(UINT64_C(1)<<34)|multiply(dz,inverse[dy]);
            else {check(dz!=0);key=UINT64_C(2)<<34;}
            uint32_t slot=(key*UINT64_C(11400714819323198485))>>(64-bits);
            while(stamp[slot]==a && key!=keytab[slot]) slot=(slot+1)&(size-1);
            if(stamp[slot]==a) {
                for(int c=head[slot];c!=-1;c=next[c]) {
                    ++filtered;
                    std::array<Row,4> m={arr[a],arr[b],arr[c],t};
                    if(rank_rows(m,3)==3 && rank_rows(m,4)==3) {
                        ++valid;
                        for(int x:{a,b,c}) {
                            check(participating.insert(x).second);
                            check(product_ray(arr[x]));
                        }
                        std::cout<<"triple "<<encode(rays[a],16)<<" "<<encode(rays[c],16)<<" "<<encode(rays[b],16)<<"\n";
                    }
                }
                next[b]=head[slot]; head[slot]=b;
            } else {
                stamp[slot]=a; keytab[slot]=key; head[slot]=b; next[b]=-1;
            }
        }
    }
    std::cout<<"local_planes 42x1 3x2 4x3\n";
    std::cout<<"four_qubit_rays "<<rays.size()<<"\nall_pairs "<<pairs<<"\ncollinear_projection_triples "<<filtered
             <<"\nactual_triples "<<valid<<"\ndistinct_participating_product_rays "<<participating.size()<<"\n";
    check(valid==16 && participating.size()==48);
}
