// Independent replay of the Pauli spectrum for a signed eight-qubit code.
// Input: one line per representative, x1 z1 s1 x2 z2 s2 expected_match.
// Here s1,s2 are physical eigenvalues (+1 or -1). Every projected amplitude
// is computed from (1+s2 P2)(1+s1 P1) CS^4 before any spectral calculation.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>

constexpr int D = 256;
struct Gaussian { int r, i; };
using Wave = std::array<Gaussian,D>;

Gaussian phase(Gaussian a, int e) {
    switch(e & 3) {
        case 0: return a;
        case 1: return {-a.i,a.r};
        case 2: return {-a.r,-a.i};
        default: return {a.i,-a.r};
    }
}
int pop(int a) { return __builtin_popcount((unsigned)a); }
Wave projected(const Wave &v, int x, int z, int s) {
    Wave w;
    for(int j=0;j<D;++j) {
        auto k=phase(v[j^x],pop(x&z)+2*pop(z&(j^x)));
        w[j]={v[j].r+s*k.r,v[j].i+s*k.i};
    }
    return w;
}
bool matches_spectrum(const Wave &v) {
    int n=0;
    for(auto a:v) n+=a.r*a.r+a.i*a.i;
    if(!n || n%8) return false;
    std::array<int,4> desired{4,144,1728,6912},hist{};
    for(int x=0;x<D;++x) {
        Wave w;
        for(int j=0;j<D;++j) {
            auto a=v[j],b=v[j^x];
            w[j]={a.r*b.r+a.i*b.i,a.i*b.r-a.r*b.i};
        }
        for(int h=1;h<D;h*=2) for(int k=0;k<D;k+=2*h) for(int j=k;j<k+h;++j) {
            auto a=w[j],b=w[j+h];
            w[j]={a.r+b.r,a.i+b.i}; w[j+h]={a.r-b.r,a.i-b.i};
        }
        for(auto a:w) {
            if(!a.r && !a.i) continue;
            if(a.r && a.i) return false;
            int magnitude=std::abs(a.r)+std::abs(a.i);
            int i=0;
            while(i<4 && magnitude*(1<<i)!=n) ++i;
            if(i==4 || ++hist[i]>desired[i]) return false;
        }
    }
    return hist==desired;
}
int main() {
    Wave target;
    for(int j=0;j<D;++j) target[j]=phase({1,0},pop(j&(j>>1)&0x55));
    int x,z,s,u,v,t,expected,n=0,matched=0;
    while(std::scanf("%d %d %d %d %d %d %d",&x,&z,&s,&u,&v,&t,&expected)==7) {
        assert((pop(x&v)+pop(u&z))%2==0);
        bool found=matches_spectrum(projected(projected(target,x,z,s),u,v,t));
        if(found!=(bool)expected) {
            std::fprintf(stderr,"mismatch %d %d %d %d %d %d expected %d\n",x,z,s,u,v,t,expected);
            return 1;
        }
        ++n; matched+=found;
    }
    if(n!=12848 || matched!=325) return 2;
    std::printf("{\"signed_targets\":%d,\"dense_spectrum_matches\":%d,\"disagreements\":0}\n",n,matched);
    return 0;
}
