// Opposite Z_j Z_k outcomes in the projection onto even parity in a block.
#include "t7_slice_base.hpp"

Term canonical(const Term&t){
    int k=0;
    while(k<64&&t[k]==Z(0))++k;
    assert(k<64);
    int x=k%32;
    Z f=1;
    while((f*t[k]).real()<=0||(f*t[k]).imag()<0)f*=I;
    Term w;
    int basis[5]={};
    int signs=0, rhs=0;
    for(int i=0;i<32;i++){
        Z u=f*t[x^i],v=f*t[32+(x^i)];
        Z r=u!=Z(0)?u:v;
        if(r==Z(0))continue;
        int a=i;
        bool neg=r.real()<0||(!r.real()&&r.imag()<0);
        while(a){
            int b=__builtin_ctz(a);
            if(!basis[b]){
                basis[b]=a;
                rhs|=int(neg)<<b;
                break;
            }
            a^=basis[b];
            neg^=(rhs>>b)&1;
        }
    }
    for(int b=4;b>=0;b--)if(((rhs>>b)&1)!=__builtin_parity(signs&basis[b]))signs^=1<<b;
    for(int i=0;i<64;i++)w[i]=(__builtin_parity(i&signs)?-f:f)*t[x^i];
    return w;
}
Term odd(const Term&t){
    Term y;
    for(int j=0;j<32;j++){y[j]=I*t[j+32];y[j+32]=t[j];}
    return y;
}
Term even(const Term&t,int b){
    Term y=t;
    for(int j=0;j<64;j++)if(__builtin_parity(j&((1<<(b-1))-1)))y[j]*=I;
    return y;
}
#include "t7_zprofile.inc"
int main(){
    ios::sync_with_stdio(false);
    expand();
    unordered_map<Term,int,Hash> classes;
    vector<int> codes;
    for(auto &t:terms){
        auto w=odd(t),v=canonical(w);
        codes.push_back(classes.emplace(v,classes.size()).first->second);
        for(int k=0;k<5;k++){
            Term r;
            for(int j=0;j<64;j++)r[j]=((j>>k)&1?-I:I)*w[j^(1<<k)];
            assert(canonical(r)==v);
        }
    }
    unordered_map<Basis,vector<int>,Hash> index;
    for(int i=0;i<int(bases.size());i++){
        Basis b=bases[i];
        for(auto &j:b)j=codes[j];
        sort(b.begin(),b.end());
        index[b].push_back(i);
    }
    cerr<<"classes "<<classes.size()<<" profiles "<<index.size()<<endl;
    assert(classes.size()==36786 && index.size()==bases.size());
    const int expected[]={0,0,1488480,0,62304,0,46560};
    for(int m=1;m<=6;m++){
        ZProfile profile(m);
        vector<int> src;
        for(auto&t:terms){
            auto it=classes.find(canonical(even(t,m)));
            src.push_back(it==classes.end()?-1:it->second);
        }
        long count=0,hits=0,perms=0;
        for(int i=0;i<int(bases.size());i++){
            Basis b=bases[i];
            for(int &j:b)j=src[j];
            sort(b.begin(),b.end());
            if(b[0]==-1)continue;
            count++;
            auto it=index.find(b);
            if(it==index.end())continue;
            hits++;
            int f=1,n=1;
            for(int j=1;j<6;j++){
                n=(b[j]==b[j-1])?n+1:1;
                f*=n;
            }
            perms+=f*it->second.size();
            assert(f==1 && it->second.size()==1);
            if(m==2){
                Basis product=bases[i];
                for(auto &j:product)j=ids.at(move_term(terms[j],4));
                sort(product.begin(),product.end());
                assert(product==bases[it->second[0]]);
            }
            if(m==4 || m==6){
                Basis U=bases[i],V=bases[it->second[0]];
                sort(U.begin(),U.end(),[&](int x,int y){return src[x]<src[y];});
                sort(V.begin(),V.end(),[&](int x,int y){return codes[x]<codes[y];});
                profile.record(U,V);
            }
        }
        cerr<<"block "<<m<<" eligible "<<count<<" hits "<<hits<<" permutations "<<perms<<endl;
        assert(hits==expected[m] && perms==hits);
        profile.report();
    }
}
