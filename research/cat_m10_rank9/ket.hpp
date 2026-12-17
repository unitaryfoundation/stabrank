// Integer amplitudes in the Gaussian basis. A scalar common to the whole ket can be omitted.
#pragma once
#ifdef NDEBUG
#error "Enable assertions for the proof calculation."
#endif
static_assert(sizeof(int)==4 && sizeof(short)==2);
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <compare>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <cstdint>
#include <vector>
#include <numeric>
#include <set>
#include <map>
#include <span>
#include <string>
using namespace std;
namespace amp {
struct Z {
    int r=0,i=0;
    constexpr auto operator<=>(const Z&)const=default;
    constexpr Z operator+(Z a)const{return {r+a.r,i+a.i};}
    constexpr Z operator-(Z a)const{return {r-a.r,i-a.i};}
    constexpr Z operator-()const{return {-r,-i};}
    constexpr Z operator*(int t)const{return {r*t,i*t};}
    constexpr Z operator*(Z a)const{return {r*a.r-i*a.i,r*a.i+i*a.r};}
    constexpr Z conj()const{return {r,-i};}
    constexpr int norm()const{return r*r+i*i;}
    constexpr Z rot(int e)const{
        switch(e&3){case 0:return *this;case 1:return {-i,r};case 2:return {-r,-i};default:return {i,-r};}
    }
    constexpr explicit operator bool()const{return r||i;}
    constexpr Z canonical()const{
        if(r>0&&i>=0)return *this;
        if(i>0&&r<=0)return {i,-r};
        if(r<0&&i<=0)return {-r,-i};
        return {-i,r};
    }
};
using V=vector<Z>;
inline int wt(int x){return __builtin_popcount(x);}
inline int par(int x){return __builtin_parity(x);}
inline int lg(int x){assert(x>0&&(x&(x-1))==0);return __builtin_ctz(x);}
inline int exponent(int p,int d){return wt((abs(p)%d)&(abs(p)/d))+2*(p<0);}
inline int pmul(int p,int q,int d){
    int t=abs(p)^abs(q);
    int k=(exponent(p,d)+exponent(q,d)-exponent(t,d)+2*par(abs(p)/d&abs(q)))&3;
    assert(!(k&1));return k?-t:t;
}
inline bool commute(int p,int q,int d){
    return !par((abs(p)/d&abs(q))^(abs(q)/d&abs(p)));
}
inline V apply_p(int p,const V& a){
    int d=a.size(),x=abs(p)%d,z=abs(p)/d,h=exponent(p,d);
    V b(d);
    for(int j=0;j<d;++j)b[j^x]=a[j].rot(h+2*par(j&z));
    return b;
}
inline V add(const V&a,const V&b,int s=1){
    assert(a.size()==b.size());V v(a.size());
    for(size_t j=0;j<a.size();j++)v[j]=a[j]+b[j]*s;
    return v;
}
inline V scale(V v,int t){for(auto& x:v)x=x*t;return v;}
inline Z dot(const V&a,const V&b){
    assert(a.size()==b.size());Z c;for(size_t j=0;j<a.size();++j)c=c+a[j].conj()*b[j];return c;
}
inline int norm(const V&a){return dot(a,a).r;}
inline int simplify(V& v){
    int d=0;for(Z a:v)d=gcd(d,gcd(a.r,a.i));
    if(d>1)for(Z& a:v){a.r/=d;a.i/=d;}
    return d;
}
inline void print(const V& a){
    for(auto z:a)printf(" %d,%d",z.r,z.i);puts("");
}
inline V catket(int n){
    V a(1<<n);
    for(int i=0;i<1<<n;i++)if(!par(i))a[i]=Z{1,0}.rot(wt(i)/2);
    return a;
}
// The first half has eigenvalue +1 for p. Both halves use the same logical coordinates.
struct Split{
    int d,p,pivot,x,z,h;
    vector<int> y,e;
    Split(int d,int p):d(d),p(p),x(abs(p)%d),z(abs(p)/d),h(exponent(p,d)){
        assert(p&&abs(p)<d*d);
        pivot=1<<__builtin_ctz(x?x:z);
        y.resize(d/2);e.resize(d/2);
        for(int j=0;j<d/2;j++){
            int b=j+(j&-pivot);
            if(!x)b|=(par(b&z)^(p<0))*pivot;
            y[j]=b;e[j]=(h+2*par(b&z))&3;
        }
    }
    pair<V,V> halves(const V& v)const{
        assert(v.size()==size_t(d));
        V a(d/2),b(d/2);
        for(int j=0;j<d/2;j++){
            int k=y[j];
            if(x){
                Z t=v[k^x].rot(-e[j]);
                a[j]=v[k]+t;b[j]=v[k]-t;
            }else{
                a[j]=v[k];b[j]=v[k^pivot];
            }
        }
        return {a,b};
    }
    // This maps both halves back to twice the original ket.
    V join(const V&a,const V&b)const{
        assert(a.size()==size_t(d/2)&&b.size()==size_t(d/2));
        V v(d);
        for(int j=0;j<d/2;++j){
            int k=y[j];
            if(x){v[k]=a[j]+b[j];v[k^x]=(a[j]-b[j]).rot(e[j]);}
            else {v[k]=a[j]*2;v[k^pivot]=b[j]*2;}
        }
        return v;
    }
    // Conjugate a commuting Hermitian Pauli to the first half.
    int restrict_p(int q)const{
        assert(commute(p,q,d));
        int u=abs(q)%d,w=abs(q)/d;
        int t=x&&(u&pivot);
        int g=u^(t?x:0);
        assert(!x||!(g&pivot));
        int f=(g&(pivot-1))|((g>>1)&-pivot);
        auto phase=[&](int j){
            return (exponent(q,d)+2*par(w&y[j])-(t?e[j^f]:0))&3;
        };
        int e0=phase(0),l=0;
        for(int j=1;j<d/2;j<<=1)l|=j*((phase(j)^e0)>>1);
        int r=f+(d/2)*l;
        int s=(e0-exponent(r,d/2))&3;assert(!(s&1));
        return s?-r:r;
    }
};
inline V project10(int a,int b=0){
    V v=catket(10);
    Split par0(1024,1023*1024);
    v=par0.halves(v).first;
    int p=par0.restrict_p(a);
    Split A(512,p);
    v=A.halves(v).first;
    if(b){
        int q=A.restrict_p(par0.restrict_p(b));assert(q);
        v=Split(256,q).halves(v).first;
    }
    simplify(v);return v;
}
inline vector<int> expectations(const V& a){
    int d=a.size();
    vector<int>w(d*d);vector<Z>b(d);
    for(int x=0;x<d;x++){
        for(int j=0;j<d;j++)b[j]=a[j^x].conj()*a[j];
        for(int u=1;u<d;u*=2)
            for(int j=0;j<d;j+=2*u)for(int i=j;i<j+u;i++){
                Z h=b[i],k=b[i+u];b[i]=h+k;b[i+u]=h-k;
            }
        for(int z=0;z<d;z++){
            Z c=b[z].rot(wt(x&z));assert(!c.i);
            w[x+z*d]=c.r;
        }
    }
    return w;
}
inline vector<int> primitive(const V&v){
    auto w=expectations(v);int d=0;
    for(int x:w)d=gcd(d,x);
    if(d>1)for(int&x:w)x/=d;
    return w;
}
inline vector<int> checks(const vector<int>& w){
    vector<int> g;
    assert(w[0]>0);
    for(int p=1;p<(int)w.size();p++)if(abs(w[p])==w[0])g.push_back(w[p]>0?p:-p);
    return g;
}
inline V compress(V v,vector<Split>& list){
    while(v.size()>1){
        auto g=checks(expectations(v));if(g.empty())break;
        list.emplace_back(v.size(),g[0]);v=list.back().halves(v).first;
    }
    return v;
}
// Test affine support and a quadratic phase by its first differences.
inline bool ray(const V&v){
    int d=v.size(),base=-1,n=0;
    Z mag;
    for(int i=0;i<d;++i)if(v[i]){
        if(base<0){base=i;mag=v[i].canonical();}
        else if(v[i].canonical()!=mag)return false;
        ++n;
    }
    if(!n||(n&(n-1)))return false;
    int a[1024],b[10],sz=1,k=0;
    a[0]=base;
    // The least point outside the current span increases the binary pivot.
    int last=0;
    for(int i=1;i<d&&sz<n;++i)if(v[i^base]&&i>=last){
        b[k++]=i;
        for(int j=0;j<sz;++j){
            a[j+sz]=a[j]^i;
            if(!v[a[j+sz]])return false;
        }
        sz*=2;last=1<<(32-__builtin_clz(i));
    }
    if(sz!=n)return false;
    for(int j=0;j<k;j++){
        Z p=v[base].conj()*v[base^b[j]];
        int mask=0;
        for(int l=0;l<k;l++){
            int y=base^b[l];Z q=v[y].conj()*v[y^b[j]];
            if(q==-p)mask|=1<<l;
            else if(q!=p)return false;
        }
        for(int t=0;t<sz;++t){
            int y=a[t];if(v[y].conj()*v[y^b[j]]!=(par(mask&t)?-p:p))return false;
        }
    }
    return true;
}
inline vector<V> shifts(const V&v){
    int d=v.size();assert(ray(v));
    auto g=checks(expectations(v));assert(g.size()==size_t(d-1));
    vector<bool> used(d*d);
    vector<V> a={V(d)};a.reserve(4*d+1);
    for(int j=0;j<d*d;++j)if(!used[j]){
        for(int p:g)used[abs(p)^j]=true;
        auto t=apply_p(j,v);
        for(int k=0;k<4;++k){a.push_back(t);for(auto&x:t)x=x.rot(1);}
    }
    assert(a.size()==size_t(4*d+1));return a;
}
// Return all pairs whose sum is 2 v. The input must have rank at least two.
inline vector<pair<V,V>> pairs(const V&v,bool first=false){
    int d=v.size();assert(!ray(v)&&norm(v));
    set<pair<V,V>> out;
    auto g=checks(expectations(v));
    // Use a binary subspace of dimension n+1 disjoint from all target checks.
    vector<int> span={0};
    vector<char> bad(d*d);
    for(int x:g)bad[abs(x)]=1;
    for(int j=1;j<d*d&&span.size()<size_t(2*d);j++){
        if(bad[j]||find(span.begin(),span.end(),j)!=span.end())continue;
        for(int k=span.size()-1;k>=0;--k){int x=span[k]^j;span.push_back(x);
            for(int z:g)bad[abs(z)^x]=1;}
    }
    assert(span.size()==size_t(2*d));
    for(int j:span)if(j)for(int p:{j,-j}){
        Split S(d,p);auto [a,b]=S.halves(v);
        if(!ray(a))continue;
        for(const auto& t:shifts(a)){
            auto c=add(b,t,-1);
            if(!ray(c))continue;
            auto u=S.join(a,t),w=S.join(V(d/2),c);
            assert(ray(u)&&ray(w)&&add(u,w)==scale(v,2));
            if(u>w)swap(u,w);
            out.emplace(u,w);if(first)return {out.begin(),out.end()};
        }
    }
    return {out.begin(),out.end()};
}
}
