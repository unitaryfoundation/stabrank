// Quotient the exact fidelity anchors by target-preserving Clifford symmetries.
#include <array>
#include <complex>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
using M=std::uint64_t;
struct Ray { M support=0, low=0, high=0;
    bool operator==(const Ray& b)const{return support==b.support && low==b.low && high==b.high;}
};
struct Hash {std::size_t operator()(const Ray& r)const {
    return (r.support * UINT64_C(0x9e3779b97f4a7c15)) ^ (r.low * UINT64_C(0xbf58476d1ce4e5b9)) ^ (r.high * UINT64_C(0x94d049bb133111eb));}};
void check(bool x){if(!x)throw std::runtime_error("orbit or input verification failed");}
int w(M x) {return __builtin_popcountll(x);}
int first(M x) {return __builtin_ctzll(x);}
int phase(int x){return ((x&3)==3)+(((x>>2)&3)==3)+((x>>4)==3);}
struct Gate {std::array<int,64> perm{},shift{}; bool anti=false;};
std::vector<Gate> generators(){
    std::vector<Gate> gates;
    for(int i=0;i<12;++i){
        Gate g;g.anti=(i==11);
        for(int x=0;x<64;++x){
            int y=x;
            if(i<9){
                int block=i/3, left=i%3, z=(x>>(2*block))&3;
                if(z==left || z==left+1) y=x^((left^(left+1))<<(2*block));
            }else if(i<11){
                int j=2*(i-9), a=((x>>j)^(x>>(j+2)))&3;
                y=x^(a<<j)^(a<<(j+2));
            }
            g.perm[x]=y;
            g.shift[x]=g.anti ? 2*phase(x) : phase(y)-phase(x);
        }
        gates.push_back(g);
    }
    return gates;
}
Ray transform(Ray r,const Gate& g){
    Ray s;
    for(M live=r.support;live;live&=live-1){
        int x=first(live),y=g.perm[x];
        int a=((r.low>>x)&1)+2*((r.high>>x)&1);
        int e=((g.anti?-a:a)+g.shift[x]+8)&3;
        M m=M(1)<<y; s.support|=m;if(e&1)s.low|=m;if(e&2)s.high|=m;
    }
    M pivot = s.support & -s.support;
    int sub=(bool(s.low&pivot)+2*bool(s.high&pivot));
    if(sub&1){s.high ^= s.support^s.low;s.low ^= s.support;}
    if(sub&2)s.high^=s.support;
    return s;
}
struct Support{std::vector<int> pts;std::vector<int> monomials;};

using Z=std::complex<long long>;
Z inner(Ray a,Ray b){
    const M mask=a.support & b.support, imag=(a.low^b.low)&mask, real=mask^imag;
    const M neg=a.high^b.high^(a.low & ~b.low);
    return {w(real)-2*w(real&neg), w(imag)-2*w(imag&neg)};
}
void count_seconds(const char* path,const std::vector<Ray>& rays,const std::vector<int>& scores,
                   const std::vector<int>& reps){
    Ray t{~M(0),0,0};
    for(int x=0;x<64;++x){
        if(phase(x)&1)t.low|=M(1)<<x;
        if(phase(x)&2)t.high|=M(1)<<x;
    }
    std::vector<Z> target_overlaps;
    for(size_t i=0;i<rays.size();++i){
        Z z=inner(rays[i],t);
        check(64*std::norm(z)==scores[i]*w(rays[i].support));
        target_overlaps.push_back(z);
    }
    std::ofstream out(path);
    check(bool(out));
    out<<"first_orbit\tfirst_score\tcomplete_second_pool\torthogonal_survivors\tunbiased_survivors\n";
    for(size_t k=0;k<reps.size();++k){
        int i=reps[k], x=scores[i], ns=w(rays[i].support);
        long long margin=9*4096-8*x-64*400;
        bool complete=margin>0 && margin*margin>36LL*x*(4096-x);
        int orth=0,unbiased=0;
        for(size_t j=0;j<rays.size();++j){
            if(scores[j]>x || j==size_t(i))continue;
            int nb=w(rays[j].support);
            Z g=inner(rays[j],rays[i]), zs=target_overlaps[i], zb=target_overlaps[j];
            auto g2=std::norm(g);
            if(g2 && 64*g2!=nb*ns)continue;
            Z residue=static_cast<long long>(ns)*zb-g*zs;
            if(64*std::norm(residue)<9LL*nb*ns*(64*ns-std::norm(zs)))continue;
            if(g2)++unbiased;else ++orth;
        }
        out<<k+1<<'\t'<<x<<'\t'<<complete<<'\t'<<orth<<'\t'<<unbiased<<'\n';
    }
}
int main(int argc,char** argv){
    check(argc==3||argc==4);
    std::ifstream input(argv[1]), list(argv[2]);int m,orbit,total;input>>m>>orbit>>total;
    check(m==3&&!orbit&&total>0);
    std::vector<Support> supports(total);
    for(auto& s:supports){
        int k,a,sw,nchars;input>>k>>a>>sw>>nchars;check(sw==1 && k>=0 && k<=6);
        s.pts.push_back(a);
        for(int j=0;j<k;++j){int b;input>>b;for(int y=0;y<(1<<j);++y)s.pts.push_back(s.pts[y]^b);}
        for(int j=0;j<k;++j)s.monomials.push_back(1<<j);
        for(int i=0;i<k;++i)for(int j=i+1;j<k;++j)s.monomials.push_back((1<<i)|(1<<j));
        for(int j=0;j<nchars;++j){int v,wt;input>>v>>wt;check(v==j && wt==1);}
    }
    check(bool(input));std::string title;std::getline(list,title);check(title.find("fidelity_numerator")!=std::string::npos);
    int support,lin,q,score;
    std::vector<Ray> rays;std::vector<int> scores;
    std::unordered_map<Ray,int,Hash> lookup;
    while(list>>support>>lin>>q>>score){
        const auto& s=supports.at(support);Ray r;
        for(int y=0;y<(int)s.pts.size();++y){
            int e=w(lin&y);
            for(unsigned mask=q;mask;mask&=mask-1){int t=s.monomials[__builtin_ctz(mask)];if((y&t)==t)e+=2;}
            M bit=M(1)<<s.pts[y];r.support|=bit;if(e&1)r.low|=bit;if(e&2)r.high|=bit;
        }
        check(!((r.support&-r.support)&(r.low|r.high)));
        check(lookup.emplace(r,rays.size()).second);rays.push_back(r);scores.push_back(score);
    }
    check(rays.size()==418472);
    auto gates=generators();std::vector<bool> done(rays.size());
    std::cout<<"id\torbit_size\tfidelity_over_4096\tsupport_hex\tlow_phase_hex\thigh_phase_hex\n";
    int groups=0,totalweight=0;std::vector<int> reps;
    for(int i=0;i<(int)rays.size();++i)if(!done[i]){
        reps.push_back(i);
        done[i]=true;std::vector<int> todo={i};
        for(size_t at=0;at<todo.size();++at)for(const auto& g:gates){
            Ray image=transform(rays[todo[at]],g);
            int idx=lookup.at(image);check(scores[idx]==scores[i]);
            if(!done[idx]){done[idx]=true;todo.push_back(idx);}
        }
        const auto r=rays[i];totalweight+=todo.size();
        std::cout<<++groups<<'\t'<<todo.size()<<'\t'<<scores[i]<<'\t'<<std::hex<<r.support<<'\t'<<r.low<<'\t'<<r.high<<std::dec<<'\n';
    }
    check(totalweight==418472);
    if(argc==4)count_seconds(argv[3],rays,scores,reps);
    std::cerr<<"anchors "<<totalweight<<" orbits "<<groups<<'\n';
}
