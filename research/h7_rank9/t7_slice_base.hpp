// T5 decompositions as unordered lists of six exact rank-one summands.
#undef NDEBUG
#include <algorithm>
#include <array>
#include <cassert>
#include <complex>
#include <fstream>
#include <iostream>
#include <unordered_set>
#include <unordered_map>
#include <vector>
using namespace std;
using Z=complex<int>;
const Z I(0,1);
using Term=array<Z,64>;
using Basis=array<int,6>;
struct Hash {
    size_t operator()(const Term &v) const {
        size_t h=753167;
        for(Z z:v)h=h*1000003+z.real()+z.imag()*257;
        return h;
    }
    size_t operator()(const Basis &v) const {
        size_t h=1;
        for(int x:v)h=h*1000003+x;
        return h;
    }
};
unordered_map<Term,int,Hash> ids;
vector<Term> terms;
vector<Basis> bases;
int id(const Term &t){
    auto p=ids.emplace(t,terms.size());
    if(p.second)terms.push_back(t);
    return p.first->second;
}
Term move_term(const Term &t,int k){
    Term v;
    for(int x=0;x<32;x++){
        if(k<4){
            int y=x^((((x>>k)^(x>>(k+1)))&1)*(3<<k));
            v[y]=t[x];v[y+32]=t[x+32];
        }else if(k==4){
            Z phase=(x&1)?-I:Z(1);
            v[x^1]=I*phase*t[x+32];
            v[(x^1)+32]=phase*t[x];
        }else{
            int s=__builtin_parity(x)?-1:1;
            v[x]=s*t[x];v[x+32]=-s*t[x+32];
        }
    }
    return v;
}
void check(const Basis &b){
    const Z phase[4]={1,I,-1,-I};
    for(int j=0;j<64;j++){
        Z total=0;
        for(int i:b)total+=terms[i][j];
        int w=__builtin_popcount(j%32);
        assert(total==((w%2==j/32)?8*phase[w/2]:Z(0)));
    }
}
void expand(){
    unordered_set<Basis,Hash> seen;
    vector<array<int,6>> perm;
    Basis b;
    int n=0,orbits=0;
    for(;;){
        for(int i=0;i<6;i++){
            Term t;
            for(int j=0;j<64;j++){
                int a,c;
                if(!(cin>>a>>c)){
                    assert(!i&&!j&&cin.eof()&&n==21967);
                    assert(orbits==1792 && terms.size()==196672 && bases.size()==1488480);
                    cerr<<n<<" inputs "<<orbits<<" orbits "<<terms.size()<<" terms "<<bases.size()<<" bases\n";
                    return;
                }
                t[j]=Z(a,c);
            }
            b[i]=id(t);
        }
        ++n;
        sort(b.begin(),b.end());
        check(b);
        if(!seen.insert(b).second)continue;
        ++orbits;
        size_t start=bases.size();
        bases.push_back(b);
        for(size_t k=start;k<bases.size();k++){
            Basis row=bases[k];
            for(int h=0;h<6;h++){
                Basis y;
                for(int j=0;j<6;j++){
                    int i=row[j];
                    if(i>=int(perm.size()))perm.resize(i+1);
                    if(!perm[i][h])perm[i][h]=1+id(move_term(terms[i],h));
                    y[j]=perm[i][h]-1;
                }
                sort(y.begin(),y.end());
                if(seen.insert(y).second)bases.push_back(y);
            }
        }
        if(orbits%100==0)cerr<<orbits<<" orbits "<<terms.size()<<" terms "<<bases.size()<<" bases\n";
        assert(bases.size()<22000000 && terms.size()<3000000);
    }
}
