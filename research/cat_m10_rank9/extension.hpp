#pragma once
#include "ket.hpp"
#include <filesystem>
#include <fstream>
#include <memory>
#include <iostream>
#include <unordered_map>
#include <functional>
using namespace amp;
namespace geom {
inline int signed_at(const vector<int>&a,int u){return u<0?-a[-u]:a[u];}
struct Decode{
    Split S;
    vector<int> raw;
    Decode(int dim,int p):S(dim,p),raw(dim*dim/4){
        Split T(dim,-p);
        for(int j=1;j<dim*dim;j++)if(j!=abs(p)&&commute(j,p,dim)){
            int a=S.restrict_p(j);if(T.restrict_p(j)!=a)continue;
            assert(!raw[abs(a)]);raw[abs(a)]=a>0?j:-j;
        }
        for(int j=1;j<(int)raw.size();j++)assert(raw[j]);
    }
    int up(int u)const{return signed_at(raw,u);}
    int down(int u)const{return S.restrict_p(u);}
};
constexpr int D=1023<<10;
inline const Decode& parity_map(){static Decode P(1024,D);return P;}
// Return a canonical label of the first selected projection under the cat symmetries.
inline int primary(int a){
    int u=abs(a),x=u&1023,z=u>>10;
    int k=wt(x),l=wt(z&~x),n=10-k;assert(!(k&1));
    if(n&&l==n){a=pmul(D,a,1024);l=0;}
    l=min(l,n-l);
    int sigma=l?1:(a<0?-1:1);
    return sigma*((1<<k)-1+(((1<<l)-1)<<(10+k)));
}
inline bool eligible(int t,bool reduced){
    if(wt(abs(t)&1023)>=8)return true;
    int p=primary(t);
    if(p==15360||abs(p)==15||p==12291)return true;
    return !reduced&&(p==61443||p==49167||abs(p)==63||p==196671);
}
struct Root{
    int p,pp;
    Decode P;
    map<int,int> A;
    map<int,int> orig;
    map<int,pair<int,int>> refs;
    Root(int p):p(p),pp(parity_map().down(p)),P(512,pp){
        ifstream in("permits.txt");int u,v,n,a,b;
        while(in>>u>>v>>n>>a>>b)if(p==u){
            int c=P.down(parity_map().down(v));assert(c);
            if(A.count(c))assert(A[c]==n);
            A[c]=n;orig[c]=v;refs[c]={a,b};
        }
    }
    int up(int c)const{return parity_map().up(P.up(c));}
    int down(int c)const{return P.down(parity_map().down(c));}
    pair<int,int> twins(int t)const{
        int a=up(t);return {a,pmul(a,p,1024)};
    }
};
using L=vector<int>;
using Four=array<L,4>;
using Kets=array<V,4>;
inline string path(int p,int q){
    return "catalog/"+to_string(p)+"_"+to_string(q)+".bin";
}
inline L groupof(const V&v){
    auto g=checks(expectations(v));assert(g.size()+1==v.size());return g;
}
template<class Fun>void catalog(int p,int q,Fun f){
    ifstream in(path(p,q),ios::binary);
    assert(in);
    Kets k;int idx=0;
    for(auto&v:k)v.resize(128);
    while(true){
        array<short,1024> data;
        in.read((char*)data.data(),sizeof(data));
        if(!in.gcount())break;
        assert(in.gcount()==sizeof(data));
        int i=0;
        for(auto&v:k)for(auto&x:v){x={data[i],data[i+1]};i+=2;}
        f(k,idx++);
    }
    assert(idx>0);
}
inline L common(const L&a,const L&b){
    L g={0};int j=0;
    for(int i:a){
        while(j<(int)b.size()&&abs(b[j])<abs(i))++j;
        if(j<(int)b.size()&&b[j]==i)g.push_back(i);
    }
    return g;
}
// Put an abelian signed group in binary coordinate order, including identity.
inline L binary(const L&X,int d){
    L g={0};
    for(int r:X)if(abs(r)>abs(g.back())){
        int j=g.size();for(int k=0;k<j;k++)g.push_back(pmul(g[k],r,d));
    }
    assert(X.size()==g.size());return g;
}
inline bool feasible_bits(int m,const L&allowed){
    // Each variable is a bit. Equal choices force a shared check.
    for(int x=0;x<m;x++)for(int y=x;y<m;y++){
        bool ok=true;
        for(int j=1;j<m;j++)if(!par(j&(x^y))&&!(allowed[j]>>par(j&x)&1)){ok=false;break;}
        if(ok)return true;
    }
    return false;
}
}

#pragma once
#include <unordered_map>
#include <bitset>
#include <optional>
#include <tuple>
namespace glue{
using namespace geom;
using U=uint64_t;
using Quad=array<V,4>;
using Tuple=array<int,4>;
using Key=array<Tuple,2>;
struct Action{
    int p,w,h,t;array<int,10> f;
    array<int,1024> index,e;
    int permute(int x)const{
        int y=0;for(int j=0;j<10;j++)y|=((x>>f[j])&1)<<j;
        return y;
    }
    void init(){
        for(int j=0;j<1024;j++){
            int k=permute(j);index[j]=k^t;e[j]=(wt(t)/2-wt(k&t))&3;
        }
    }
    V act(const V&v)const{
        V w(1024);
        for(int j=0;j<1024;j++)w[index[j]]=v[j].rot(e[j]);
        return w;
    }
    V down(const V& v,const Root&R)const{
        // The decoder and inverse decoder have product four.
        auto z=parity_map().S.join(R.P.S.join(v,V(256)),V(512));
        auto w=act(z);
        return R.P.S.halves(parity_map().S.halves(w).first).first;
    }
};
map<int,Action> read_actions(int p){
    ifstream fp("actions.txt");Action a;map<int,Action> A;
    while(fp>>a.p>>a.w>>a.h>>a.t){
        for(int&x:a.f)fp>>x;
        if(a.p==p){a.init();A[a.w]=a;}
    }
    return A;
}
struct Coordinates{
    Split A,B,C;
    Coordinates(int d,int q,int r):A(d,q),B(d/2,A.restrict_p(r)),C(d/2,Split(d,-q).restrict_p(r)){
        assert(abs(B.p)==abs(C.p));
    }
    Quad decode(const V& v)const{
        auto [x,y]=A.halves(v);auto [a,b]=B.halves(x);auto [c,d]=C.halves(y);
        return {a,b,c,d};
    }
    // Returns four times the ket that produced the four sectors.
    V join(const Quad& u)const{return A.join(B.join(u[0],u[1]),C.join(u[2],u[3]));}
};
U vectorHash(const V&w){
    U h=0;for(auto z:w)h=(h*UINT64_C(0x9e3779b97f4a7c15)+z.r)*UINT64_C(0x4b2d4ea8ce67e30b)+z.i;return h;
}
struct Intern{
    vector<V> list;
    unordered_multimap<U,int> ids;
    int add(const V&w){
        U h=vectorHash(w);auto [it,last]=ids.equal_range(h);
        for(;it!=last;++it)if(w==list[it->second])return it->second;
        int a=list.size();ids.emplace(h,a);list.push_back(w);return a;
    }
    explicit Intern(int n){assert(!add(V(n)));}
};
Tuple ordered(Tuple a){sort(a.begin(),a.end());return a;}
Key edge(const Key&k){return {ordered(k[0]),ordered(k[1])};}
struct Plane{
    Root& R;int p,q,r,s;
    Coordinates X;
    Quad goal;
    Intern L;
    int factor;
    V direct(int t)const{
        auto f=R.P.S.halves(parity_map().S.halves(catket(10)).first).first;
        return scale(add(f,apply_p(R.down(t),f)),64);
    }
    Plane(Root&R,int q,int r,int s):R(R),p(R.p),q(q),r(r),s(s),X(256,R.down(q),R.down(r)),L(64){
        assert(R.down(s)==-pmul(R.down(q),R.down(r),256));
        auto f=R.P.S.halves(parity_map().S.halves(catket(10)).first).first;
        goal=X.decode(scale(f,128));
        factor=0;
        for(auto&v:goal)for(Z x:v)factor=gcd(factor,gcd(x.r,x.i));
    }
    vector<Key> load(const Action&g,int first,int second){
        vector<Key> rows;
        assert(g.w==(first==0?(second==1?q:r):s));
        V base=R.P.S.halves(parity_map().S.halves(catket(10)).first).first;
        Split H(256,R.down(g.h));
        auto z=H.halves(base).first;int f=simplify(z);assert(z==project10(p,g.h));
        // Compile the restricted Clifford transformation once per panel.
        vector<vector<pair<int,Z>>> columns;
        for(int i=0;i<128;i++){
            V b(128);b[i]={1};
            auto w=g.down(H.join(b,V(128)),R);
            auto y=X.decode(w);
            vector<pair<int,Z>> row;
            for(int a=0;a<4;a++)for(int j=0;j<64;j++)if(y[a][j]){
                assert(a==first||a==second);row.emplace_back((a==first?0:64)+j,y[a][j]*f);
            }
            columns.push_back(row);
        }
        auto apply=[&](const V&v){
            V a(64),b(64);
            for(int i=0;i<128;i++)if(v[i])for(auto [j,z]:columns[i]){
                auto&t=j<64?a[j]:b[j-64];t=t+z*v[i];
            }
            return pair<V,V>{a,b};
        };
        auto [ta,tb]=apply(scale(z,16));
        assert(ta==goal[first]&&tb==goal[second]);
        unordered_map<U,pair<int,int>> dummy;
        catalog(p,g.h,[&](const Kets&k,int){
            Key z;
            for(int j=0;j<4;j++){
                auto [a,b]=apply(k[j]);z[0][j]=L.add(a);z[1][j]=L.add(b);
            }
            rows.push_back(z);
        });
        return rows;
    }
};
struct Stats{
    long long matches=0,closures=0,triangles=0,poss=0,candidates=0,pairs=0,solutions=0;
};
template<class F>void matches(const vector<Key>&A,const vector<Key>&B,const vector<Key>&C,bool triple,Stats&st,F func){
    map<Tuple,vector<int>> by;
    set<Key> tail;
    for(int j=0;j<(int)B.size();++j)by[ordered(B[j][0])].push_back(j);
    for(auto&c:C)tail.insert(edge(c));
    for(const auto&a:A){
        auto search=by.find(ordered(a[0]));if(search==by.end())continue;
        for(int j:search->second){
            auto&b=B[j];++st.matches;
            if(triple&&!tail.count({ordered(a[1]),ordered(b[1])}))continue;
            ++st.closures;func(a,b);
        }
    }
}
}

#pragma once
namespace glue {
using Answer=vector<V>;
// All components are weighted. Each completed list has sum 1024 times F.
struct Triangles{
    Plane& P;
    Stats stat;
    map<pair<int,int>,int> transport;
    map<array<int,3>,L> fourth;
    map<Key,vector<Key>> tail;
    map<V,vector<pair<V,V>>> pair_cache;
    map<int,L> free_orbits;
    Triangles(Plane& p):P(p){}
    int shift(int a,int b){
        auto [it,ins]=transport.try_emplace({a,b},-1);
        if(!ins)return it->second;
        const V&v=P.L.list[a];const V&w=P.L.list[b];
        int d=v.size(),j0=0;while(j0<d&&!v[j0])++j0;assert(j0<d);
        for(int x=0;x<d;x++)if(w[j0^x]){
            for(int k=0;k<4;k++)if(v[j0].rot(k)==w[j0^x]){
                for(int z=0;z<d;z++){
                    bool ok=true;int t=k^2*par(z&j0);
                    for(int j=0;j<d;j++)if(v[j].rot(t+2*par(z&j))!=w[j^x]){ok=false;break;}
                    if(ok)return it->second=(z*d+x)*4+t;
                }
            }
        }
        return -1;
    }
    L completions(int a,int b,int c){
        // Every matched quartet term is nonzero in both +q (sectors 0,1) and +r (sectors 0,2).
        assert((a||b)&&(a||c));
        auto [it,ins]=fourth.try_emplace({a,b,c});
        if(!ins)return it->second;
        L &z=it->second;
        int k=!!a+!!b+!!c;
        if(k==3){
            int p=shift(a,b);if(p<0||shift(a,c)<0)return z;
            V d=apply_p(p>>2,P.L.list[c]);
            for(auto&x:d)x=x.rot((p&3)-exponent(p>>2,d.size()));
            z.push_back(P.L.add(d));z.push_back(P.L.add(scale(d,-1)));
        }else if(k==2){
            if(shift(a?a:b,c?c:b)>=0)z.push_back(0);
        }else if(k==1&&a){
            for(auto &w:shifts(P.L.list[a]))z.push_back(P.L.add(w));
        }
        return z;
    }
    template<class Callback>void complete(const Key&A,const Key&B,const Tuple&t,Callback&result){
        Tuple c={B[1][t[0]],B[1][t[1]],B[1][t[2]],B[1][t[3]]};
        Tuple a=A[0],b=A[1];
        array<L,4> opt;
        long long count=1;
        for(int i=0;i<4;i++){
            opt[i]=completions(a[i],b[i],c[i]);
            if(opt[i].empty())return;
            count*=opt[i].size();
        }
        ++stat.poss;assert(count<=257*8);
        auto&v=P.L.list;
        Tuple d;
        for(auto w:opt[0])for(auto x:opt[1])for(auto y:opt[2])for(auto z:opt[3]){
            ++stat.candidates;d={w,x,y,z};
            V h=P.goal[3];
            for(int ix:d)for(int j=0;j<64;j++)h[j]=h[j]-v[ix][j];
            int f=simplify(h);
            // A rank-one residual would imply that F has rank at most five.
            if(!f||ray(h))continue;
            if(pair_cache.size()>5000)pair_cache.clear();
            auto [it,ins]=pair_cache.try_emplace(h);
            if(ins){
                assert(norm(h)<1000000);
                it->second=pairs(h);
            }
            auto& solutions=it->second;
            if(solutions.empty())continue;
            stat.pairs+=solutions.size();
            Answer a4;bool ok=true;
            for(int i=0;i<4;i++){
                auto u=P.X.join({v[a[i]],v[b[i]],v[c[i]],v[d[i]]});
                if(!ray(u)){ok=false;break;}
                a4.push_back(scale(u,2));
            }
            if(!ok)continue;
            auto make=[&](const V&u){return P.X.join({V(64),V(64),V(64),scale(u,f)});};
            for(auto&[e,g]:solutions){
                Answer a6=a4;
                a6.push_back(make(e));a6.push_back(make(g));
                assert(ray(a6[4])&&ray(a6[5]));
                auto acc=V(256);for(const auto& u:a6)acc=add(acc,u);
                assert(acc==scale(P.X.join(P.goal),2));
                ++stat.solutions;result(a6);
            }
        }
    }
    template<class Callback>void run(const vector<Key>&A,const vector<Key>&B,const vector<Key>&C,bool triple,Callback result){
        for(auto&c:C)tail[edge(c)].push_back(c);
        matches(A,B,C,triple,stat,[&](const Key&a,const Key&b){
            Tuple t={0,1,2,3};
            do{
                bool ok=true;
                for(int i=0;i<4;i++)if(a[0][i]!=b[0][t[i]]){ok=false;break;}
                if(!ok)continue;
                if(triple){
                    array<pair<int,int>,4> desired{};
                    for(int i=0;i<4;i++)desired[i]={a[1][i],b[1][t[i]]};
                    sort(desired.begin(),desired.end());
                    bool found=false;
                    for(const Key&c:tail.at({ordered(a[1]),ordered(b[1])})){
                        array<pair<int,int>,4> z;
                        for(int i=0;i<4;i++)z[i]={c[0][i],c[1][i]};
                        sort(z.begin(),z.end());
                        if(z==desired){found=true;break;}
                    }
                    if(!found)continue;
                }
                ++stat.triangles;
                complete(a,b,t,result);
            }while(next_permutation(t.begin(),t.end()));
        });
    }
};
// Memoize exact signed groups. The key contains every amplitude.
struct LiftTest {
    const Root& root;
    map<V,L> memo;
    const L& group(V w){
        simplify(w);
        auto [it,first]=memo.try_emplace(w);
        if(first)it->second=groupof(w);
        return it->second;
    }
    bool feasible(const L&g,bool reduced)const{
        if(g.size()<=2)return true;
        L a=binary(g,256),mask(a.size());
        for(int j=1;j<(int)a.size();j++){
            auto [x,y]=root.twins(-a[j]);
            assert(root.A.count(-a[j]));
            mask[j]=eligible(x,reduced)+2*eligible(y,reduced);
        }
        return feasible_bits(a.size(),mask);
    }
    L evidence;
    int classify(const Answer&sol,array<int,15>&prof){
        vector<const L*> checks;
        for(auto&v:sol)checks.push_back(&group(v));
        vector<L> pairs;
        for(int i=0;i<6;i++)for(int j=0;j<i;j++){
            L g=common(*checks[i],*checks[j]);
            prof[pairs.size()]=lg(g.size());
            pairs.push_back(std::move(g));
        }
        sort(prof.begin(),prof.end(),greater<int>());
        for(int i=0;i<6;i++)for(int j=0;j<i;j++){
            const auto&g=pairs[i*(i-1)/2+j];
            for(int k=0;k<j;k++){
                L t=common(g,*checks[k]);
                if(t.size()>=8){evidence=std::move(t);return 0;}
            }
        }
        for(auto&g:pairs)if(!feasible(g,false)){evidence=g;return 1;}
        // Apply the stronger condition only to the four remaining first outcomes.
        if(eligible(root.p,true))for(auto&g:pairs)if(!feasible(g,true)){evidence=g;return 2;}
        return 3;
    }
};
}
