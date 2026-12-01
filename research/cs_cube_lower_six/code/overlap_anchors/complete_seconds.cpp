// Enumerate the original six-qubit stabilizer rays and stream admissible ordered second anchors.
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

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
int main(int argc,char** argv){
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
}
