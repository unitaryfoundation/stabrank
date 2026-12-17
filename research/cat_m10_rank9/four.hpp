#include "ket.hpp"
#include "exact2.hpp"
#include <sstream>
using namespace amp;
template<int n> vector<int> accepts(const V&v){
    assert(v.size()==(1<<n));
    auto w=primitive(v);auto e=w.data();
    vector<int> out;
    for(int p=1;p<(1<<(2*n));p++){
        for(int s:{-1,1}){
            int N=e[0]+s*e[p];assert(N>0&&N<=256);
            auto& H=spectra[N];if(!H.done)H.init(N);
            unsigned long long m=~0ULL;
            unsigned seed=p+313;
            for(int j=0;j<88&&m;j++){
                seed=seed*1664525u+1013904223u;
                int b=seed>>(32-2*n);if(sym<n>(b,p))continue;
                m&=H.accept[abs(e[b]+s*mul<n>(b,p)*e[b^p])];
            }
            if(!m)continue;
            Probe<n> q;q.init(p);
            if(two(q,e,s))out.push_back(p*s);
        }
    }
    return out;
}
struct Entry{
    int p;
    V a,b;
    vector<pair<V,V>> L;
    int e;
    vector<int> good;
};
struct Learn{
    V v;
    int d;
    map<int,Entry> row;
    int ct=0,yes=0;
    Learn(const V&in):v(in),d(v.size()){
        auto t=d==128?accepts<7>(v):accepts<6>(v);
        for(int p:t){
            Split S(d,p);auto [a,b]=S.halves(v);
            assert(!ray(a));
            auto L=pairs(a);
            ct++;if(L.empty())continue;
            yes++;int e=lg(1+checks(expectations(a)).size());
            for(auto&[x,y]:L){
                auto gx=checks(expectations(x)),gy=checks(expectations(y));
                int k=0;for(int r:gx)k+=find(gy.begin(),gy.end(),r)!=gy.end();
                assert(lg(k+1)==e);
            }
            row[p]={p,a,b,L,e,{}};
        }
        prune();
    }
    void prune(){
        for(;;){
            bool done=true;
            for(auto it=row.begin();it!=row.end();){
                auto& [p,E]=*it;
                E.good.clear();
                if(E.e){
                    Split S(d,p);
                    auto ea=expectations(E.a);
                    for(auto&[q,T]:row)if(abs(q)!=abs(p)&&commute(p,q,d)){
                        int z=S.restrict_p(q);
                        if(ea[abs(z)]==(z<0?ea[0]:-ea[0]))E.good.push_back(q);
                    }
                }
                if(E.e>1&&E.good.size()+1<(1<<(E.e-1))){it=row.erase(it);done=false;}
                else ++it;
            }
            if(done)break;
        }
    }
};

#pragma once
#include <unordered_map>
#include <unordered_set>
#include <functional>
#include <tuple>
namespace lift4 {
using U=uint64_t;
using List=vector<V>;
using Decomp=set<List>;
inline U hash_v(const V&v){
    U h=0;
    for(auto z:v)h=(h*UINT64_C(0x2545f4914f6cdd1d)+z.r)*UINT64_C(0x2545f4914f6cdd1d)+z.i;
    return h;
}
struct Rec{
    long long joins=0,unpaired=0,alphabet=0,exact=0,meet=0;
    bool triple=false;
    Decomp sol;
    bool first=false;
    bool done()const{return first&&!sol.empty();}
    void accept(const V& v,List a){
        V w(v.size());
        for(const auto& t:a){assert(ray(t));w=add(w,t);}
        assert(scale(v,8)==w);
        sort(a.begin(),a.end());sol.insert(a);
    }
};
// Each amplitude modulo a unit must occur in the same six-element set.
// Two distinct nonzero amplitude classes determine at most 21 such sets.
struct Alphabet{
    using M=uint32_t;
    struct Choices{
        array<array<Z,6>,21> sets;
        array<int,21> mult;
        int n=0;
        void add(Z a,Z b,int k=1){
            assert(n<21);
            sets[n]={a.canonical(),b.canonical(),(a+b).canonical(),(a-b).canonical(),(a+b.rot(1)).canonical(),(a-b.rot(1)).canonical()};
            mult[n++]=k;
        }
        Choices(Z x,Z y){
            add(x,y);
            for(int k=0;k<4;k++){
                Z t=y.rot(k);
                add(x,t-x);add(t,t-x);
                for(int j=1;j<4;j++){
                    Z f=Z{1,0}.rot(j)-Z{1,0};
                    Z b=(t-x)*f.conj();add(x*f.norm()-b,b,f.norm());
                }
            }
        }
        M mask(Z z)const{
            M m=0;
            for(int j=0;j<n;j++){
                auto& a=sets[j];
                Z t=z*mult[j];if(find(a.begin(),a.end(),t)!=a.end())m|=M(1)<<j;
            }
            return m;
        }
    };
    vector<Z> values;
    unordered_map<U,int> id;
    unordered_map<uint32_t,vector<M>> cache;
    int code(Z a){
        a=a.canonical();
        if(!a)return 0;
        U x=(U(a.r)<<32)+a.i;
        auto [it,ok]=id.try_emplace(x,(int)values.size()+1);
        if(ok)values.push_back(a);
        return it->second;
    }
    const M* table(int x,int y){
        assert(x>0&&y>0&&x!=y&&values.size()<65536);
        uint32_t t=uint32_t(x)*65536u+uint32_t(y);
        auto [it,ok]=cache.try_emplace(t);
        if(ok){
            vector<M>&r=it->second;r.resize(values.size()+1);
            Choices c(values[x-1],values[y-1]);
            r[0]=~M(0);
            for(int i=0;i<(int)values.size();i++)r[i+1]=c.mask(values[i]);
        }
        return it->second.data();
    }
};
struct Frame{
    static constexpr int maxSample=24;
    int k=0,A=0,B=0;
    vector<uint16_t> codes;
    Alphabet alpha;
    static void change(V& v,U seed){
        int d=v.size();
        mt19937_64 rng(seed);
        for(int step=0;step<2;++step){
            for(int u=1;u<d;u*=2){
                int b=rng()%(u*2);
                for(int i=0;i<d;i++)if(i&u)v[i]=v[i].rot(2*par(b&i)+(b>=u));
            }
            for(int u=1;u<d;u*=2)for(int i=0;i<d;i++)if(!(i&u)){
                Z a=v[i],b=v[i+u];v[i]=a+b;v[i+u]=a-b;
            }
        }
    }
    Frame(const V&tar,List a,List b,U seed){
        V t=tar;
        if(seed){change(t,seed);for(auto& x:a)change(x,seed);for(auto& x:b)change(x,seed);}
        k=min(maxSample,(int)t.size());A=a.size();B=b.size();
        codes.resize(A*B*k);
        for(int i=0;i<A;i++)for(int j=0;j<B;j++)for(int r=0;r<k;++r){
            int v=alpha.code(t[r]-a[i][r]-b[j][r]);
            assert(v<65536);codes[(i*B+j)*k+r]=v;
        }
    }
    bool possible(int i,int j){
        const auto *p=&codes[(i*B+j)*k];int a=0,b=0,l=0;
        for(;l<k&&!a;l++)a=p[l];
        for(;l<k&&!b;l++)if(a!=p[l])b=p[l];
        if(!b)return true;
        const auto *m=alpha.table(a,b);
        uint32_t mask=~0u;
        for(;l<k&&mask;l++)mask&=m[p[l]];
        return mask;
    }
};
struct Arm {
    List col;
    vector<U> hh;
    Arm(const V&v,const Split&S,int q){
        assert(q);
        int z=Split(S.d,-S.p).restrict_p(q);
        assert(z);
        // Select shifts in the opposite half with the required eigenvalue.
        // When x!=0 both halves have the same coordinates. A diagonal p can
        // change the reference point. The direct full-space test covers both.
        for(auto&t:shifts(v)){
            V u=S.join(v,t);
            if(apply_p(-q,u)==u){hh.push_back(hash_v(u));col.push_back(std::move(u));}
        }
        assert(col.size()==size_t(S.d+1));
    }
};
struct Table{
    vector<pair<Arm,Arm>> sets;
    Table(int d,const Entry&E,int q){
        Split S(d,E.p);
        for(auto&[a,b]:E.L)sets.emplace_back(Arm(a,S,q),Arm(b,S,q));
    }
};
inline void cross(Rec&r,const V&v,const Entry&E,const Entry&G){
    int d=v.size();assert(E.p!=G.p);
    if(E.L.size()>G.L.size()){cross(r,v,G,E);return;}
    Table a(d,E,G.p),b(d,G,E.p);
    U t=4*hash_v(v);
    unordered_multimap<U,array<int,3>> h;
    h.reserve(E.L.size()*(d+1)*(d+1));
    int l=0;
    for(const auto&[A,B]:a.sets){
        for(int i=0;i<=d;i++)for(int j=0;j<=d;j++)h.emplace(A.hh[i]+B.hh[j],array<int,3>{l,i,j});
        ++l;
    }
    r.joins++;
    for(const auto&[C,D]:b.sets)for(int i=0;i<=d;i++)for(int j=0;j<=d;j++){
        auto [it,last]=h.equal_range(t-C.hh[i]-D.hh[j]);
        for(;it!=last;++it){
            auto [l0,i0,j0]=it->second;
            auto&[A,B]=a.sets[l0];r.meet++;
            if(add(add(A.col[i0],B.col[j0]),add(C.col[i],D.col[j]))!=scale(v,4))continue;
            r.accept(v,{scale(A.col[i0],2),scale(B.col[j0],2),scale(C.col[i],2),scale(D.col[j],2)});
            if(r.done())return;
        }
    }
}
inline void single(Rec&r,const V&v,const Entry&E){
    int d=v.size();
    Split S(d,E.p);V zero(d/2);
    for(const auto&[a,b]:E.L){
        auto C=shifts(a),D=shifts(b);
        V T=scale(E.b,2);
        Frame A(T,C,D,47);
        vector<int> sC,sD;
        if(E.e==1){
            int z=checks(expectations(E.a))[0];
            for(auto&t:C)sC.push_back(apply_p(z,t)==t);
            for(auto&t:D)sD.push_back(apply_p(z,t)==t);
        }
        vector<pair<int,int>> cand;
        for(int i=0;i<(int)C.size();i++)for(int j=0;j<(int)D.size();j++){
            if(E.e==1){
                // This call only needs the lifts with no common check.
                if(i==0||j==0)continue;
                if(sC[i]==sD[j])continue;
            }
            ++r.unpaired;
            if(A.possible(i,j))cand.push_back({i,j});
        }
        r.alphabet+=cand.size();
        if(cand.empty())continue;
        for(int s:{198,1799,310,7712,543,1111})if(cand.size()>24){
            Frame F(T,C,D,s);
            erase_if(cand,[&](auto k){return !F.possible(k.first,k.second);});
        }
        for(auto[i,j]:cand){
            V h=add(add(T,C[i],-1),D[j],-1);
            if(!norm(h)||ray(h)){r.triple=true;continue;}
            ++r.exact;
            for(auto&[u,w]:pairs(h,r.first)){
                r.accept(v,{scale(S.join(a,C[i]),2),scale(S.join(b,D[j]),2),S.join(zero,u),S.join(zero,w)});
                if(r.done())return;
            }
        }
    }
}
inline Rec search(Learn& L,bool stop){
    Rec r;r.first=stop;
    for(auto&[p,E]:L.row){
        if(E.e<=1){single(r,L.v,E);if(r.done())return r;}
        for(int q:E.good)if(q>p){cross(r,L.v,E,L.row.at(q));if(r.done())return r;}
    }
    return r;
}
}

#pragma once
namespace lift4 {
// Record the possible scalar values of each transformed component.
// Each list is the orbit of one stabilizer column under phased translations.
struct Gate3 {
    static constexpr int k=22;
    using Code=array<unsigned char,k>;
    array<vector<Code>,3> code;
    array<array<uint16_t,125>,k> triples={};
    Alphabet alphabet;
    Gate3(V v,const array<List,3>&sets,U seed){
        Frame::change(v,seed);
        array<array<vector<Z>,k>,3> values;
        for(int j=0;j<3;j++)for(auto t:sets[j]){
            Frame::change(t,seed);
            Code c;
            for(int i=0;i<k;i++){
                auto&z=values[j][i];
                auto w=find(z.begin(),z.end(),t[i]);
                int idx=w-z.begin();
                assert(idx<5);
                if(w==z.end())z.push_back(t[i]);
                c[i]=idx*(j==0?25:j==1?5:1);
            }
            code[j].push_back(c);
        }
        for(int i=0;i<k;i++){
            auto&a=values[0][i];auto&b=values[1][i];auto&c=values[2][i];
            for(int x=0;x<(int)a.size();++x)for(int y=0;y<(int)b.size();++y)for(int z=0;z<(int)c.size();++z){
                int w=alphabet.code(v[i]-a[x]-b[y]-c[z]);
                assert(w>=0&&w<65536);
                triples[i][25*x+5*y+z]=w;
            }
        }
    }
    bool pass(int a,int b,int c){
        auto&x=code[0][a];auto&y=code[1][b];auto&z=code[2][c];
        auto u=[&](int j){return triples[j][x[j]+y[j]+z[j]];};
        int j=0,h=0,r=0;
        for(;j<k&&!h;++j)h=u(j);
        for(;j<k&&!r;++j)if(u(j)!=h)r=u(j);
        if(!r)return true;
        const auto*m=alphabet.table(h,r);
        uint32_t mask=~0u;
        for(;j<k&&mask;++j)mask&=m[u(j)];
        return mask;
    }
};
}
