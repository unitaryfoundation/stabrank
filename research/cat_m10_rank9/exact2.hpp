#pragma once
// Test necessary conditions on Pauli expectations. All values are integers.
#ifdef NDEBUG
#error "Enable assertions for the proof calculation."
#endif
static_assert(sizeof(int)==4 && sizeof(short)==2);
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <mutex>
#include <numeric>
#include <random>
#include <vector>
using namespace std;
using I=int;
inline int parity(int x){return __builtin_parity(x);}
template<int n> int sym(int u,int v){return parity(((u>>n)&v)^((v>>n)&u));}
template<int n> int h(int p){return __builtin_popcount(p&(p>>n));}
template<int n> int mul(int u,int v){
    return ((h<n>(u)+h<n>(v)-h<n>(u^v)+2*parity((u>>n)&v))&2)?-1:1;
}
template<int n> struct Probe{
    static constexpr int N=1<<(2*n-2);
    int p,labels[N];
    signed char phase[N];
    void init(int a,int* seq=nullptr){
        p=a;
        int k=__builtin_ctz(p),j=(k+n)%(2*n);
        for(int i=0;i<N;i++){
            int b=seq?seq[i]:i;
            for(int t:{min(k,j),max(k,j)})b+=(b&(-(1<<t)));
            b|=sym<n>(b,p)<<j;
            labels[i]=b;
            phase[i]=mul<n>(b,p);
        }
    }
    void apply(const I* v,I* w,int s)const{
        for(int i=0;i<N;i++) w[i]=v[labels[i]]+s*phase[i]*v[labels[i]^p];
    }
};
// The sum of the two coefficient norms is a+b.
// The real and imaginary cross terms have magnitudes |f| and |g|.
int isq(int n){int r=0;for(int t=512;t;t>>=1)if((r+t)*(r+t)<=n)r+=t;return r;}
struct Spectra{
    using U=unsigned long long;
    U accept[257]={};
    atomic<bool> done{false};
    mutex mu;
    void init(int N){
        if(done.load(memory_order_acquire))return;
        lock_guard<mutex> lk(mu);
        if(done.load(memory_order_relaxed))return;
        map<vector<int>,int> bases;
        auto add=[&](vector<int> a){
            a.push_back(0);a.push_back(N);
            sort(a.begin(),a.end());a.erase(unique(a.begin(),a.end()),a.end());
            if(a.back()>N)return;
            if(bases.count(a))return;
            int k=bases.size();
            bases[a]=k;
            for(int v:a)accept[v]|=1ULL<<min(k,63);
        };
        add({});
        for(int x=0;x<=N;++x)for(int y=x;y<=N;y++){
            int u=N*N-x*x-y*y;
            if(u<y*y)break;
            int z=isq(u);
            if(z*z==u)add({x,y,z});
        }
        for(int d:{4,8,16,32,64}){
            // Orthogonal pair
            for(int a=1;a<=N/2;a++){
                int b=N-a;
                if((8*a*b)%d)continue;
                int q=8*a*b/d;
                for(int f=0;2*f*f<=q;f++){
                    int g=isq(q-f*f);
                    if(g*g+f*f==q)add({a,b,abs(a-b),f,g});
                }
            }
            // Transverse pair
            for(int f=-N;f<=N;f++)
            for(int a=1;a<=(N-f)/2;a++){
                int b=N-a-f;
                if(4*a*b%d)continue;
                int r=4*a*b/d-f*f;
                if(r<0)continue;
                int g=isq(r);
                if(g*g==r)add({abs(a+f),abs(b+f),abs(f),g});
            }
        }
        done.store(true,memory_order_release);
    }
} spectra[257];

template<int n> bool two(const Probe<n>& q,const I* v,int s){
    constexpr int size=1<<(n-1);
    int norm=v[0]+s*v[q.p];
    assert(norm>=0&&norm<=256);
    if(!norm) return true;
    auto& H=spectra[norm];
    if(!H.done.load(memory_order_acquire)) H.init(norm);
    auto mask=~0ULL;
    for(int i=1;i<=48;i++){
        int u=q.labels[i],t=abs(v[u]+s*q.phase[i]*v[u^q.p]);
        assert(t<=norm);
        mask &= H.accept[t];
        if(!mask)return false;
    }
    int hist[8]={0},vals[8]={0},num=0,checks=1;
    for(int i=1;i<size*size;i++){
        int u=q.labels[i],t=abs(v[u]+s*q.phase[i]*v[u^q.p]);
        if(!t){++hist[0];continue;}
        if(t==norm){++checks;continue;}
        int j=1;
        while(j<=num&&vals[j]!=t) ++j;
        if(j>num){
            if(j>5)return false;
            vals[++num]=t;
        }
        ++hist[j];
    }
    if(checks==size)return true;
    int d=size/checks;
    assert(d*checks==size);
    hist[0]-=size*size-d*size;
    for(int j=0;j<=num;j++){
        assert(hist[j]%checks==0);
        hist[j]/=checks;
    }
    // Two orthogonal columns with one common unsigned generator.
    int zeros=d*d/2-2*d+2;
    if(d==2)return true;
    if(hist[0]>=zeros){
        for(int a=1;a<=num;a++)for(int b=a;b<=num;b++){
            int x=vals[a],y=vals[b];
            if(x+y!=norm)continue;
            int u[8];
            copy(hist,hist+num+1,u);
            u[a]-=d-2; u[b]-=d-2;
            int j=0;
            while(j<=num&&vals[j]!=abs(x-y))++j;
            if(j>num)continue;
            --u[j];
            u[0]-=zeros;
            int mags[2],k=0;
            for(int t=0;t<=num;t++){
                if(u[t]<0||u[t]%(d*d/4)||k+u[t]/(d*d/4)>2){k=3;break;}
                for(int z=0;z<u[t]/(d*d/4);z++)mags[k++]=vals[t];
            }
            if(k!=2||8*x*y!=d*(mags[0]*mags[0]+mags[1]*mags[1]))continue;
            // Count the nonzero labels in the half commuting with the common label.

            int w[size*size];
            for(int i=0;i<size*size;i++){
                int u=q.labels[i];
                w[i]=(v[u]+s*q.phase[i]*v[u^q.p])!=0;
            }
            for(int bit=1;bit<size*size;bit*=2)
                for(int i=0;i<size*size;i++)if(!(bit&i)){
                    int l=w[i],r=w[i+bit];
                    w[i]=l+r;w[i+bit]=l-r;
                }
            for(int i=1;i<size*size;i++){
                int u=q.labels[i];
                if(abs(v[u]+s*q.phase[i]*v[u^q.p])!=abs(x-y))continue;
                int j=(i%size)*size+i/size;
                if(w[0]+w[j]==2*checks*(2*d-3+(x!=y)))return true;
            }
        }
    }
    if(num+(hist[0]>0)>4)return false;
    int R=(d-1)*(d/2-1),J=(d-1)*d/2;
    for(int a=0;a<=num;a++)if(hist[a]>=R)
    for(int b=0;b<=num;b++){
        if(hist[b]<J+(a==b?R:0))continue;
        int left[2],k=0;
        for(int j=0;j<=num;j++){
            int x=hist[j]-R*(a==j)-J*(b==j);
            if(x%(d-1)) {k=3;break;}
            for(int t=0;t<x/(d-1);t++) left[k++]=vals[j];
        }
        if(k!=2)continue;
        for(int c:{left[0],-left[0]})for(int e:{left[1],-left[1]}){
            int f=c+e-norm;
            if(abs(f)==vals[a]&&1LL*d*(f*f+vals[b]*vals[b])==4LL*(c-f)*(e-f))return true;
        }
    }
    return false;
}
int cat(int p){
    int x=p%1024,z=p>>10;
    if(parity(x))return 0;
    int u=(~x)&1023;
    if((z&u)!=0&&(z&u)!=u)return 0;
    int k=__builtin_popcount(x);
    int a=32>>(k/2);
    int t=__builtin_popcount(x&z);
    int sign=((t-k/2)&1)?-1:1;
    return a*(((z&u)==0?1:0)+((z&u)==u?sign:0))/2;
}
void build(int a,int b,I* out){
    // Restrict Pauli labels to the common eigenspace of parity, a, b.
    // Eliminate three symplectic pairs of coordinates.
    vector<int> gen;
    for(int j=0;j<20;j++)gen.push_back(1<<j);
    int p=abs(a),q=abs(b),D=1023<<10;
    for(int step=0;step<3;step++){
        int t=step==0?D:step==1?p:q;
        int i=0;
        while(!sym<10>(gen[i],t))i++;
        int j=(i+gen.size()/2)%gen.size();
        int u=gen[i];
        vector<int> next;
        for(int k=0;k<int(gen.size());k++)if(k!=i&&k!=j)
            next.push_back(gen[k]^(sym<10>(gen[k],t)?u:0));
        gen=next;
        if(t!=p&&sym<10>(p,u))p^=t;
        if(t!=q&&sym<10>(q,u))q^=t;
    }
    assert(gen.size()==14);
    p=abs(a);q=abs(b);
    assert(!sym<10>(p,q));
    int A=(a>0?1:-1),B=(b>0?1:-1);
    int v[16384],phase[16384];
    v[0]=phase[0]=0;
    for(int j=0;j<14;j++){
        int u=gen[j];
        assert(!sym<10>(u,p)&&!sym<10>(u,q)&&!sym<10>(u,D));
        for(int i=0;i<1<<j;i++){
            int k=i+(1<<j);
            v[k]=v[i]^u;
            phase[k]=phase[i]+h<10>(u)+2*parity((v[i]>>10)&u);
        }
    }
    for(int i=0;i<16384;i++){
        int x=v[i],e=phase[i]+h<7>(i)-h<10>(x);
        assert(!(e&1));
        out[i]=(e&2?-1:1)*(cat(x)+A*mul<10>(x,p)*cat(x^p)+B*mul<10>(x,q)*cat(x^q)+
              A*B*mul<10>(p,q)*mul<10>(x,p^q)*cat(x^p^q));
    }
    long long sum=0;
    for(int i=0;i<16384;i++) sum+=1LL*out[i]*out[i];
    assert(sum==128LL*out[0]*out[0]);
}
int scan(const I* v){
    if(!v[0])return 0;
    for(int p=1;p<16384;p++) for(int s:{-1,1}){
        int N=v[0]+s*v[p];
        if(!N)return s*p;
        assert(N>0&&N<=256);
        auto& S=spectra[N];
        if(!S.done.load(memory_order_acquire))S.init(N);
        unsigned long long m=~0ULL;
        unsigned int seed=p+313;
        for(int j=0;j<40&&m;j++){
            seed=seed*1664525u+1013904223u;
            int b=seed>>18;
            if(sym<7>(b,p))continue;
            m&=S.accept[abs(v[b]+s*mul<7>(b,p)*v[b^p])];
        }
        if(!m)continue;
        Probe<7> q;q.init(p);
        if(two(q,v,s))return s*p;
    }
    return 0;
}
