#include <climits>
// Exact rank-at-most-three test for a 16-entry vector of small Gaussian integers.
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <fstream>
#include <chrono>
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
std::vector<Row> embed(const std::vector<Phase>& rays,int dim) {
    std::vector<Row> arr(rays.size());
    for(size_t i=0;i<rays.size();++i)
        for(int x=0;x<dim;++x) arr[i][x]=fieldunit[rays[i][x]];
    return arr;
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
    for (int attempt=0;attempt<10000;++attempt) {
        chart=sample();
        if(std::find(chart.begin(),chart.end(),0)==chart.end()) break;
        check(attempt+1<10000);
    }
    std::vector<Coords> points(q.size());
    std::set<Coords> unique;
    for (int attempt=0;attempt<10000;++attempt) {
        unique.clear();
        for(int i=0;i<3;++i) {
            auto coord=sample();
            for(size_t j=0;j<q.size();++j) points[j][i]=multiply(coord[j],inverse[chart[j]]);
        }
        unique.insert(points.begin(),points.end());
        if(unique.size()==q.size()) break;
        check(attempt+1<10000);
    }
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
// The finite-field linear projection is only a filter. Every candidate triple
// is rechecked against all 16 coordinates; genuine incidences survive it.
int four_qubit(int argc,char** argv) {
    check(argc==2);
    auto start=std::chrono::steady_clock::now();
    inverse.resize(prime);
    inverse[1]=1;
    for(uint32_t j=2;j<prime;++j)
        inverse[j]=prime-multiply(prime/j,inverse[prime%j]);
    auto rays=clifford_orbit(4);
    check(rays.size()==36720);
    auto arr=embed(rays,16);
    Row t{};
    std::ifstream file(argv[1]);
    check(bool(file));
    for(int x=0;x<16;++x) {
        int re,im;
        check(bool(file>>re>>im));
        check(re*re+im*im<256);
        int y=(re+256*im)%int(prime);
        t[x]=y<0 ? y+prime : y;
    }
    int pivot=0;
    while(pivot<16 && !t[pivot]) ++pivot;
    check(pivot<16);
    auto quot=arr;
    const uint32_t scale=inverse[t[pivot]];
    std::map<Row,int> directions;
    for(size_t i=0;i<arr.size();++i) {
        uint32_t c=multiply(arr[i][pivot],scale);
        for(int x=0;x<16;++x) quot[i][x]=diff(arr[i][x],multiply(c,t[x]));
        int d=0;
        while(d<16 && !quot[i][d]) ++d;
        if(d==16) {
            std::cout<<"rank 1\nray_codes "<<encode(rays[i],16)<<"\n";
            return 0;
        }
    }
    for(size_t i=0;i<arr.size();++i) {
        int d=0;
        while(!quot[i][d]) ++d;
        Row r=quot[i];
        const uint32_t c=inverse[r[d]];
        for(auto& x:r) x=multiply(x,c);
        auto [it,inserted]=directions.emplace(r,i);
        if(!inserted) {
            std::cout<<"rank 2\nray_codes "<<encode(rays[it->second],16)<<" "<<encode(rays[i],16)<<"\n";
            return 0;
        }
    }
    auto pts=sample_affine(quot);
    std::cerr<<"Generated "<<rays.size()<<" four-qubit rays, checking all unordered anchor pairs.\n";
    constexpr int bits=17, size=1<<bits;
    std::vector<uint64_t> keytab(size);
    std::vector<int> stamp(size,-1),head(size),next(rays.size());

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
                        std::cout<<"rank 3\nray_codes "<<encode(rays[a],16)<<" "<<encode(rays[b],16)<<" "<<encode(rays[c],16)<<"\n";
                        std::cout<<"pairs_before_hit "<<pairs<<"\nseconds "<<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<"\n";
                        return 0;
                    }
                }
                next[b]=head[slot]; head[slot]=b;
            } else {
                stamp[slot]=a; keytab[slot]=key; head[slot]=b; next[b]=-1;
            }
        }
    }
    std::cout<<"rank >=4\nfour_qubit_rays "<<rays.size()<<"\nall_pairs "<<pairs<<"\ncollinear_projection_triples "<<filtered
             <<"\nactual_triples "<<valid<<"\nseconds "<<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<"\n";
    check(valid==0);
    return 0;
}


bool has_modular_triple(const std::vector<Row>& rays, const Row& target) {
    int pivot=0;
    while(pivot<8 && target[pivot]==0) ++pivot;
    if(pivot==8) return true;
    std::vector<Row> quotient(rays);
    std::set<Row> directions;
    for(Row& q : quotient) {
        const auto alpha=multiply(q[pivot],inverse[target[pivot]]);
        for(int j=0;j<8;++j) q[j]=diff(q[j],multiply(alpha,target[j]));
        int d=0;
        while(d<8 && q[d]==0) ++d;
        if(d==8) return true;
        const auto scale=inverse[q[d]];
        for(int j=0;j<8;++j) q[j]=multiply(q[j],scale);
        if(!directions.insert(q).second) return true;
    }
    const auto p=sample_affine(quotient);
    constexpr int bits=12;
    constexpr int size=1<<bits;
    std::array<uint64_t,size> key_table{};
    std::array<int,size> stamp,head;
    stamp.fill(-1);
    std::vector<int> next(rays.size());
    for(int a=0;a<static_cast<int>(rays.size());++a) {
        for(int b=a+1;b<static_cast<int>(rays.size());++b) {
            const auto x=diff(p[b][0],p[a][0]),y=diff(p[b][1],p[a][1]),z=diff(p[b][2],p[a][2]);
            uint64_t key;
            if(x) key=(uint64_t(multiply(y,inverse[x]))<<17)|multiply(z,inverse[x]);
            else if(y) key=(UINT64_C(1)<<34)|multiply(z,inverse[y]);
            else {check(z!=0);key=UINT64_C(2)<<34;}
            uint32_t slot=(key*UINT64_C(11400714819323198485))>>(64-bits);
            while(stamp[slot]==a && key!=key_table[slot]) slot=(slot+1)&(size-1);
            if(stamp[slot]==a) {
                for(int c=head[slot];c!=-1;c=next[c]) {
                    std::array<Row,4> m={rays[a],rays[b],rays[c],target};
                    if(rank_rows(m,3)==3 && rank_rows(m,4)==3) return true;
                }
                next[b]=head[slot];
            } else {
                stamp[slot]=a;
                key_table[slot]=key;
                next[b]=-1;
            }
            head[slot]=b;
        }
    }
    return false;
}

int three_qubit() {
    inverse.resize(prime);
    inverse[1]=1;
    for(uint32_t j=2;j<prime;++j)inverse[j]=prime-multiply(prime/j,inverse[prime%j]);
    const auto rays=clifford_orbit(3);
    check(rays.size()==1080);
    const auto entries=embed(rays,8);
    size_t total;
    check(bool(std::cin>>total));
    for(size_t i=0;i<total;++i) {
        Row t{};
        for(int j=0;j<8;++j) {
            int64_t re,im;
            check(bool(std::cin>>re>>im));
            int64_t v=((re%prime)+(im%prime)*256)%int64_t(prime);
            t[j]=v<0?v+prime:v;
        }
        std::cout<<(has_modular_triple(entries,t)?1:0)<<'\n';
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc == 1) return three_qubit();
    if (argc == 2) return four_qubit(argc, argv);
    return 2;
}
