#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <complex>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace census {
// Integer fidelity census and optional generator of all anchors above threshold.
// The input supplies affine supports and phase-character multiplicities.
using Bits=std::uint64_t;
using Count=std::uint64_t;
constexpr int max_dimension_squared=4096;

void require(bool x) {
    if(!x) throw std::runtime_error("invalid census input or result");
}
int pop(Bits x) { return __builtin_popcountll(x); }
int target_phase(int x,int m,int rephase) {
    int sum=0;
    for(int j=0;j<m;++j) {
        const int a=(x>>(2*j))&3;
        sum+=rephase ? -(a!=0) : (a==3);
    }
    return sum&3;
}

int run(int argc,char** argv) {
    require(argc==2||argc==3);
    std::ifstream in(argv[1]);
    require(bool(in));
    std::ofstream listing;
    if(argc==3) {
        listing.open(argv[2]); require(bool(listing));
        listing<<"support_id\tlinear_parity\tquadratic_mask\tfidelity_numerator\n";
    }
    int m,rephase,nrows;
    require(bool(in>>m>>rephase>>nrows));
    require(m>=1 && m<=3 && (rephase==0||rephase==1));
    const int n=2*m, d=1<<n;
    std::array<std::array<Count,max_dimension_squared+1>,7> hist{};
    Count raw=0,all=0,passing=0;
    const auto start=std::chrono::steady_clock::now();
    for(int s=0;s<nrows;++s) {
        int k,a,support_weight,nchars;
        require(bool(in>>k>>a>>support_weight>>nchars));
        require(k>=0&&k<=n&&support_weight>0);
        const int len=1<<k;
        std::array<int,64> point{}; point[0]=a;
        for(int j=0;j<k;++j) {
            int b; require(bool(in>>b));
            for(int y=0;y<(1<<j);++y) point[y+(1<<j)]=point[y]^b;
        }
        std::vector<Bits> monomials;
        auto add_monomial=[&](int bits) {
            Bits mask=0;
            for(int y=0;y<len;++y) if((y&bits)==bits) mask|=Bits(1)<<y;
            monomials.push_back(mask);
        };
        for(int j=0;j<k;++j) add_monomial(1<<j);
        for(int i=0;i<k;++i) for(int j=i+1;j<k;++j) add_monomial((1<<i)|(1<<j));
        const unsigned nq=1U<<monomials.size();
        const Bits active=len==64 ? ~Bits(0) : ((Bits(1)<<len)-1);
        std::array<int,64> target{};
        for(int y=0;y<len;++y) target[y]=target_phase(point[y],m,rephase);
        for(int h=0;h<nchars;++h) {
            int l,char_weight;
            require(bool(in>>l>>char_weight));
            require(l>=0&&l<len&&char_weight>0);
            const Count weight=Count(support_weight)*char_weight;
            if(listing.is_open()) require(!rephase&&weight==1);
            Bits imag=0,neg=0;
            for(int y=0;y<len;++y) {
                const int e=(target[y]-pop(l&y))&3;
                if(e&1) imag|=Bits(1)<<y;
                if(e&2) neg|=Bits(1)<<y;
            }
            const Bits real=active^imag;
            const int ni=pop(imag),nr=len-ni;
            Bits signs=neg;
            for(unsigned index=0;index<nq;++index) {
                if(index) signs^=monomials[__builtin_ctz(index)];
                const int r=nr-2*pop(signs&real);
                const int i=ni-2*pop(signs&imag);
                const int numerator=(r*r+i*i)<<(n-k);
                hist[k][numerator]+=weight;
                if(10*numerator>=d*d) {
                    passing+=weight;
                    if(listing.is_open())
                        listing<<s<<'\t'<<l<<'\t'<<(index^(index>>1))<<'\t'<<numerator<<'\n';
                }
            }
            raw+=nq; all+=weight*nq;
        }
    }
    std::string extra;
    require(!(in>>extra));
    for(int k=0;k<=n;++k)
        for(int v=0;v<=d*d;++v)
            if(hist[k][v]) std::cout<<"bin "<<k<<' '<<v<<' '<<hist[k][v]<<'\n';
    std::cout<<"raw "<<raw<<"\nall "<<all<<"\npassing "<<passing<<"\nseconds "
             <<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<'\n';
    return 0;
}

}  // namespace census

namespace first {
// Quotient the exact fidelity anchors by target-preserving Clifford symmetries.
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
int run(int argc,char** argv){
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
    return 0;
}

}  // namespace first

namespace second {
// Enumerate the original six-qubit stabilizer rays and stream admissible ordered second anchors.
using Bits=std::uint64_t;
using Int=std::int64_t;
int pop(Bits x){return __builtin_popcountll(x);}
void require(bool v){if(!v)throw std::runtime_error("invalid parameters or verification failure");}
struct G {Int r=0,i=0;};
Int norm(G z){return z.r*z.r+z.i*z.i;}
struct Ray {Bits support=0,low=0,high=0;};
G inner(Ray a,Ray b){
    const Bits p=a.support&b.support,odd=(a.low^b.low)&p,even=p^odd;
    const Bits negative=a.high^b.high^(a.low&~b.low);
    return {pop(even)-2*pop(even&negative),pop(odd)-2*pop(odd&negative)};
}
struct First {
    int id=0,orbit_size=0,score=0,num=0;
    Ray ray;
    G z;
    Int by_group[2][2]{};  // [orthogonal or unbiased][below or inside the old pool]
};
int run(int argc,char** argv){
    require((argc==4 && std::string(argv[3])=="--counts") ||
            (argc==5 && std::string(argv[3])=="--list"));
    const bool list=argc==5;
    const bool list_all=list&&std::string(argv[4])=="all";
    const int selected=list&&!list_all?std::stoi(argv[4]):-1;
    std::ifstream input(argv[1]),orbits(argv[2]);
    require(bool(input)&&bool(orbits));
    Ray t{~Bits(0),0,0};
    for(int x=0;x<64;++x){
        int e=((x&3)==3)+(((x>>2)&3)==3)+(((x>>4)&3)==3);
        if(e&1)t.low|=Bits(1)<<x;
        if(e&2)t.high|=Bits(1)<<x;
    }
    std::string header,s,l,h;
    std::getline(orbits,header);
    std::vector<First> firsts;
    int rows=0,first_weight=0;
    for(First a;orbits>>a.id>>a.orbit_size>>a.score>>s>>l>>h;){
        ++rows;
        if(a.score<=424)continue;
        first_weight+=a.orbit_size;
        a.ray={std::stoull(s,nullptr,16),std::stoull(l,nullptr,16),std::stoull(h,nullptr,16)};
        a.num=pop(a.ray.support);
        a.z=inner(a.ray,t);
        require(64*norm(a.z)==a.score*a.num && a.score<=1000);
        if(!list||list_all||a.id==selected)firsts.push_back(a);
    }
    require(rows==44&&first_weight==201896);
    require(firsts.size()==((list&&!list_all)?1:32));
    int m,mode,nrows;
    require(bool(input>>m>>mode>>nrows)&&m==3&&mode==0&&nrows==26387);
    Int scanned=0,pool=0,old=0;
    std::array<Int,4097> spectrum{};
    if(list)std::cout<<"first_orbit\tfirst_score\tsupport_id\tlinear_parity\tquadratic_mask\tsecond_score\tpair_type\tsupport_hex\tlow_phase_hex\thigh_phase_hex\n";
    for(int sid=0;sid<nrows;++sid){
        int k,origin,mult,nchars;
        require(bool(input>>k>>origin>>mult>>nchars)&&mult==1&&0<=k&&k<=6&&nchars==(1<<k));
        std::vector<int> pts={origin};
        for(int j=0;j<k;++j){
            int b;require(bool(input>>b));
            for(int y=0;y<(1<<j);++y)pts.push_back(pts[y]^b);
        }
        const Int nb=pts.size();
        Bits support=0;
        for(int x:pts)support|=Bits(1)<<x;
        require(pop(support)==nb&&origin==__builtin_ctzll(support));
        std::vector<Bits> mono;
        auto add=[&](int term){
            Bits mask=0;
            for(int y=0;y<nb;++y)if((y&term)==term)mask|=Bits(1)<<pts[y];
            mono.push_back(mask);
        };
        for(int i=0;i<k;++i)add(1<<i);
        for(int i=0;i<k;++i)for(int j=i+1;j<k;++j)add((1<<i)|(1<<j));
        const unsigned nq=1U<<mono.size();
        for(int c=0;c<nchars;++c){
            int parity,weight;require(bool(input>>parity>>weight)&&parity==c&&weight==1);
            Bits low=0,high=0;
            for(int y=0;y<nb;++y){
                const int e=pop(parity&y)%4;
                if(e&1)low|=Bits(1)<<pts[y];
                if(e&2)high|=Bits(1)<<pts[y];
            }
            const Bits im=(low^t.low)&support,re=support^im,base=t.high^(low&~t.low);
            const int nr=pop(re),ni=pop(im);
            for(unsigned n=0;n<nq;++n){
                if(n)high^=mono[__builtin_ctz(n)];
                const Bits neg=high^base;
                G zb{nr-2*pop(neg&re),ni-2*pop(neg&im)};
                const int score=(64/nb)*norm(zb);
                ++spectrum[score];
                if(score<287)continue;
                ++pool;
                const bool original_pool=10*score>=4096;
                if(original_pool)++old;
                Ray b{support,low,high};
                for(First& a:firsts){
                    if(score>a.score)continue;
                    const G g=inner(b,a.ray);
                    const auto g2=norm(g);
                    if(g2 && 64*g2!=nb*a.num)continue;
                    const G residue{a.num*zb.r-g.r*a.z.r+g.i*a.z.i,
                                    a.num*zb.i-g.r*a.z.i-g.i*a.z.r};
                    if(64*norm(residue)<9*nb*a.num*(64*a.num-norm(a.z)))continue;
                    const bool unbiased=g2!=0;
                    ++a.by_group[unbiased][original_pool];
                    if(list)
                        std::cout<<a.id<<'\t'<<a.score<<'\t'<<sid<<'\t'<<parity<<'\t'<<(n^(n>>1))
                                 <<'\t'<<score<<'\t'<<(unbiased?"unbiased":"orthogonal")
                                 <<'\t'<<std::hex<<support<<'\t'<<low<<'\t'<<high<<std::dec<<'\n';
                }
            }
            scanned+=nq;
        }
    }
    require(bool(input)&&scanned==315057600&&pool==3699560&&old==418472);
    require(!spectrum[287]&&spectrum[288]>0);
    if(!list){
        std::cout<<"first_orbit\torbit_size\tfirst_score\told_orthogonal\told_unbiased\tbelow_one_tenth_orthogonal\tbelow_one_tenth_unbiased\tall_orthogonal\tall_unbiased\tbelow_one_tenth\tall_second_candidates\n";
        for(const auto& a:firsts){
            const auto& c=a.by_group;
            std::cout<<a.id<<'\t'<<a.orbit_size<<'\t'<<a.score<<'\t'<<c[0][1]<<'\t'<<c[1][1]
                     <<'\t'<<c[0][0]<<'\t'<<c[1][0]<<'\t'<<c[0][0]+c[0][1]<<'\t'<<c[1][0]+c[1][1]
                     <<'\t'<<c[0][0]+c[1][0]<<'\t'<<c[0][0]+c[1][0]+c[0][1]+c[1][1]<<'\n';
        }
    }
    std::cerr<<"all_rays "<<scanned<<" theoretical_integer_cutoff 287 minimum_observed_score 288 complete_pool "
             <<pool<<" old_pool "<<old<<" lower_score_pool "<<pool-old<<" surviving_first_orbits 32 first_orbit_weight "
             <<first_weight<<'\n';
    return 0;
}

}  // namespace second

namespace pairs {
// Complete ordered pair orbits and the common signed Pauli test.
using M=std::uint64_t;
using Perm=std::array<unsigned char,64>;
struct Ray{
    M s=0,l=0,h=0;
    bool operator==(const Ray& o)const{return s==o.s && l==o.l && h==o.h;}
};
struct Hash{
    size_t operator()(const Ray& r)const{return (r.s*UINT64_C(0xbf58476d1ce4e5b9))^(r.l*UINT64_C(0x94d049bb133111eb))^(r.h*UINT64_C(0x9e3779b97f4a7c15));}
};
void check(bool t){if(!t)throw std::runtime_error("pair certificate invariant failed");}
int ct(M v){return __builtin_ctzll(v);}
int wt(M v){return __builtin_popcountll(v);}
int angle(Ray r,int x){return ((r.l>>x)&1)+2*((r.h>>x)&1);}
int target(int x){return ((x&3)==3)+(((x>>2)&3)==3)+((x>>4)==3);}
Ray canonical(Ray r){
    int e=angle(r,ct(r.s));
    if(e&1){r.h^=r.s^r.l;r.l^=r.s;}
    if(e&2)r.h^=r.s;
    return r;
}
void put(Ray& r,int x,int e){
    M m=M(1)<<x;r.s|=m;if(e&1)r.l|=m;if(e&2)r.h|=m;
}
Ray ratio(Ray r){
    Ray v;
    for(M b=r.s;b;b&=b-1){int x=ct(b);put(v,x,angle(r,x)-target(x)+4);}
    return canonical(v);
}
Ray image(Ray ratio_ray,const Perm& p,bool anti){
    Ray r;
    for(M b=ratio_ray.s;b;b&=b-1){int x=ct(b);put(r,p[x],anti?4-angle(ratio_ray,x):angle(ratio_ray,x));}
    return canonical(r);
}
std::vector<Perm> permutations(){
    std::array<int,3> blocks={0,1,2};std::array<int,4> a={0,1,2,3};
    std::vector<std::array<int,4>> local;
    do {local.push_back(a);}while(std::next_permutation(a.begin(),a.end()));
    std::vector<Perm> group;
    do{
        for(auto &u:local)for(auto &v:local)for(auto &w:local){
            Perm p;
            for(int x=0;x<64;++x)p[x]=(u[x&3]<<(2*blocks[0])) | (v[(x>>2)&3]<<(2*blocks[1])) | (w[x>>4]<<(2*blocks[2]));
            group.push_back(p);
        }
    }while(std::next_permutation(blocks.begin(),blocks.end()));
    return group;
}
int eigen(Ray r,int a,int b){
    int result=0;
    for(M m=r.s;m;m&=m-1){
        int x=ct(m),y=x^a;
        if(!((r.s>>y)&1))return 0;
        int d=(angle(r,x)+wt(a&b)+2*wt(x&b)-angle(r,y)+4)&3;
        if(d&1)return 0;
        int sign=1-d;
        if(result && result!=sign)return 0;
        result=sign;
    }
    return result;
}
Ray read_ray(std::string s,std::string l,std::string h){return {std::stoull(s,nullptr,16),std::stoull(l,nullptr,16),std::stoull(h,nullptr,16)};}
struct Second{Ray ray;int score;};
int run(int argc,char** argv){
    check(argc==4);std::ifstream firsts(argv[1]),seconds(argv[2]);std::ofstream summary(argv[3]);
    check(bool(firsts)&&bool(seconds)&&bool(summary));std::string header,s,l,h,kind;
    std::getline(firsts,header);std::array<Ray,45> first{};std::array<int,45> orbit_sizes{};
    int fid,sz,score,first_score,sid,parity,q;
    while(firsts>>fid>>sz>>score>>s>>l>>h){first[fid]=read_ray(s,l,h);orbit_sizes[fid]=sz;}
    std::getline(seconds,header);std::array<std::vector<Second>,45> groups;
    while(seconds>>fid>>first_score>>sid>>parity>>q>>score>>kind>>s>>l>>h)groups[fid].push_back({read_ray(s,l,h),score});
    auto group=permutations();check(group.size()==82944);
    std::cout<<"first_orbit\tmultiplicity_under_first_stabilizer\tsecond_score\tsupport_hex\tlow_hex\thigh_hex\n";
    summary<<"first_orbit\tincoming\tall_pair_classes\tincoming_with_signed_overlap\tremaining_physical_seconds\tremaining_pair_classes\n";
    int total=0,reduced=0,logical=0;
    for(int i=1;i<=44;++i){
        const auto& pool=groups[i];if(pool.empty())continue;
        const auto f=ratio(first[i]);
        std::vector<int> subgroup;
        for(int id=0;id<int(group.size());++id)for(int anti=0;anti<2;++anti)
            if(image(f,group[id],anti)==f)subgroup.push_back(id*2+anti);
        check(subgroup.size()*orbit_sizes[i]==2*group.size());
        std::vector<std::array<int,3>> paulis;
        for(int a=0;a<64;++a)for(int b=0;b<64;++b)if(a||b){
            int sign=eigen(first[i],a,b);if(sign)paulis.push_back({a,b,sign});
        }
        check(paulis.size()==63);
        std::unordered_map<Ray,int,Hash> ids;std::vector<bool> seen(pool.size());
        for(int j=0;j<int(pool.size());++j)check(ids.emplace(ratio(pool[j].ray),j).second);
        int classes=0,blocked=0,passing=0,weights=0;
        for(int j=0;j<int(pool.size());++j)if(!seen[j]){
            ++classes;int weight=0;Ray r=pool[j].ray,relative=ratio(r);
            for(int h:subgroup){
                int k=ids.at(image(relative,group[h/2],h&1));check(pool[k].score==pool[j].score);
                if(!seen[k]){seen[k]=true;++weight;}
            }
            check(weight>0 && subgroup.size()%weight==0);weights+=weight;
            bool overlap=false;
            for(auto p:paulis)if(eigen(r,p[0],p[1])==p[2]){overlap=true;break;}
            if(overlap){blocked+=weight;continue;}
            ++passing;
            std::cout<<i<<'\t'<<weight<<'\t'<<pool[j].score<<'\t'<<std::hex<<r.s<<'\t'<<r.l<<'\t'<<r.h<<std::dec<<'\n';
        }
        check(weights==int(pool.size()));
        summary<<i<<'\t'<<weights<<'\t'<<classes<<'\t'<<blocked<<'\t'<<weights-blocked<<'\t'<<passing<<'\n';
        total+=weights;reduced+=passing;logical+=weights-blocked;
    }
    check(total==376001);
    std::cerr<<"ordered seconds "<<total<<" compatible "<<logical<<" compatible ordered pair classes "<<reduced<<'\n';
    return 0;
}

}  // namespace pairs

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    const std::string operation(argv[1]);
    if (operation == "census") return census::run(argc - 1, argv + 1);
    if (operation == "first") return first::run(argc - 1, argv + 1);
    if (operation == "second") return second::run(argc - 1, argv + 1);
    if (operation == "pairs") return pairs::run(argc - 1, argv + 1);
    return 2;
}
