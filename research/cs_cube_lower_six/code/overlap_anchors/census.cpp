// Integer fidelity census and optional generator of all anchors above threshold.
// The input supplies affine supports and phase-character multiplicities.
#include <array>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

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

int main(int argc,char** argv) {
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
}
