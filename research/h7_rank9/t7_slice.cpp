#include "t7_slice_base.hpp"
struct Transform{
    int x,z,eps,delta;
    Term operator()(const Term&t)const{
        Term v;
        for(int j=0;j<64;j++){
            int r=eps*(__builtin_parity(j&z)?-1:1);
            int d=r*((j&delta)?-1:1);
            Z f(1,delta?-1:1);
            v[j]=f*((j&1)?r*t[j^x]-I*(r*d)*t[j]:t[j]-I*d*t[j^x]);
        }
        return v; // twice M t
    }
};
vector<vector<int>> postings;
struct Choices{
    int anchor=-1;
    vector<int> ids;
};
Choices options(const Term&v){
    Choices out;
    auto add=[&](Term &w,bool anchor){
        for(Z &r:w){
            if((r.real()|r.imag())&1)return;
            r=Z(r.real()/2,r.imag()/2);
        }
        auto it=ids.find(w);
        if(it==ids.end())return;
        if(anchor)out.anchor=it->second;
        out.ids.push_back(it->second);
    };
    Term w=v;
    add(w,true);
    unsigned mask=0;
    for(int i=0;i<32;i++)if(v[i]!=Z(0)||v[i+32]!=Z(0))mask|=1u<<i;
    assert(mask);
    unsigned covered=0;
    vector<unsigned> signs;
    for(int z=0;z<32;z++){
        unsigned m=0;
        for(int i=0;i<32;i++)if(__builtin_parity(z&i))m|=1u<<i;
        m&=mask;
        m=min(m,mask^m);
        if(find(signs.begin(),signs.end(),m)==signs.end())signs.push_back(m);
    }
    assert(signs.size()==size_t(__builtin_popcount(mask)));
    for(int x=0;x<32;x++){
        if((covered>>x)&1)continue;
        for(unsigned m=mask;m;m&=m-1)covered|=1u<<(x^__builtin_ctz(m)^__builtin_ctz(mask));
        for(unsigned m:signs)for(Z p:{Z(1),I,Z(-1),-I}){
            w=v;
            for(unsigned u=mask;u;u&=u-1){
                int j=__builtin_ctz(u);
                Z q=((m>>j)&1)?-p:p;
                w[x^j]+=q*v[j];
                w[32+(x^j)]+=q*v[j+32];
            }
            add(w,false);
        }
    }
    sort(out.ids.begin(),out.ids.end());
    return out;
}
#ifdef AUDIT
#include "t7_pauli_audit.hpp"
#endif
void run(int a,int nz,int eps){
    int delta=(a+nz==7);
    int x=(1<<(a-1))-2,z=((1<<(nz-delta))-1)<<(a-1);
    Transform M{x,z,eps,delta};
    vector<Choices> edges;
#ifdef AUDIT
    static Audit audit;
#endif
    long anchors=0,links=0;
    for(auto &t:terms){
        edges.push_back(options(M(t)));
#ifdef AUDIT
        audit.verify(M(t),edges.back());
#endif
        links+=edges.back().ids.size();
        anchors+=edges.back().anchor!=-1;
    }
    cerr<<"a="<<a<<" b="<<nz<<" delta="<<delta<<" eps="<<eps<<" links="<<links<<" anchors="<<anchors<<endl;
    long eligible=0,trials=0,hits=0,sol=0;
    array<long,7> hist{};
    vector<long> costs;
    for(auto&e:edges){
        long n=0;
        for(int j:e.ids)n+=postings[j].size();
        costs.push_back(n);
    }
    for(int b=0;b<int(bases.size());b++){
        auto B=bases[b];
        sort(B.begin(),B.end(),[&](int x,int y){return costs[x]<costs[y];});
        if(!costs[B[0]])continue;
        eligible++;
        for(int j:edges[B[0]].ids){
            for(int aidx:postings[j]){
                ++trials;
                auto &A=bases[aidx];
                Basis match;
                match[0]=j;
                auto rec=[&](auto&&self,int i,int used,int fixed)->void{
                    if(i==6){
                        ++sol;++hist[fixed];
                        if(sol<=2){
                            cerr<<"match "<<b<<" "<<aidx;
                            for(int k:match)cerr<<" "<<k;
                            cerr<<endl;
                        }
                        return;
                    }
                    auto &e=edges[B[i]];
                    for(int k=0;k<6;k++)if(!(used>>k&1)){
                        bool isfixed=A[k]==e.anchor;
                        if(!binary_search(e.ids.begin(),e.ids.end(),A[k]))continue;
                        match[i]=A[k];
                        self(self,i+1,used|(1<<k),fixed+isfixed);
                    }
                };
                long prev=sol;
                rec(rec,1,1<<(find(A.begin(),A.end(),j)-A.begin()),edges[B[0]].anchor==j);
                hits+=prev!=sol;
            }
        }
    }
    cerr<<"eligible "<<eligible<<" trials "<<trials<<" hits "<<hits<<" sol "<<sol<<" fixed";
    for(auto n:hist)cerr<<" "<<n;
    if(a==2 && !nz && eps==1)assert(sol==1488480 && hist[6]==sol);
    else if(a==4 && !nz && eps==1)assert(sol==256 && hist[3]==sol);
    else if(a%2==0)assert(sol==0);
    cerr<<endl;
}
int main(){
    ios::sync_with_stdio(false);
    expand();
    postings.resize(terms.size());
    for(int k=0;k<int(bases.size());k++){
        check(bases[k]);
        for(int i:bases[k])postings[i].push_back(k);
    }
    for(int a:{2,4,6}){
        for(int b=7-a;b>=1;b--)run(a,b,1);
        run(a,0,-1);
        run(a,0,1);
    }
    cerr<<"All fifteen commuting tests passed.\n";
    return 0;
}
