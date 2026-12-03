// Complete fixed-anchor clique search with up to two computational-basis corrections.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <set>
#include <vector>

using namespace std;
constexpr int P=65537;
using Phase=array<uint8_t,128>;
using Small=array<int,7>;
using Keep=array<uint64_t,2>;
using Mask=vector<uint64_t>;
int ncol,words,invv[P];
const int units[5]={1,256,65536,65281,0};
vector<Phase> phases;
vector<Mask> adjacency;
vector<Keep> support;
vector<int> chosen;
uint64_t limit,seen=0,cliques[7]{},fits=0,found=0;
bool capped=false;
FILE *report;
int red(long long x){int r=x%P;return r<0?r+P:r;}
bool has(Keep m,int j){return (m[j>>6]>>(j&63))&1;}
void set_bit(Keep &m,int j){m[j>>6]|=1ull<<(j&63);}
struct Solution {Small c{};array<int,7> witness{};int nw=0,rank=0;bool consistent=true;};
Solution solve(Keep omit){
    ++fits;const int k=chosen.size();array<Small,6> b{};Small piv{};piv.fill(-1);
    Solution ans;
    for(int i=0;i<128;++i)if(!has(omit,i)){
        Small r{};for(int j=0;j<k;++j)r[j]=units[phases[chosen[j]][i]];r[k]=1;
        bool inserted=false;
        for(int j=0;j<k;++j){
            if(!r[j])continue;
            if(piv[j]<0){
                int scale=invv[r[j]];for(int u=j;u<=k;++u)b[j][u]=red(1ll*r[u]*scale);
                piv[j]=i;++ans.rank;inserted=true;break;
            }
            int s=r[j];
            for(int u=j+1;u<=k;++u)r[u]=red(r[u]-1ll*s*b[j][u]);
            r[j]=0;
        }
        if(!inserted && r[k]){
            for(int j=0;j<k;++j)if(piv[j]>=0)ans.witness[ans.nw++]=piv[j];
            ans.witness[ans.nw++]=i;ans.consistent=false;return ans;
        }
    }
    if(ans.rank<k)return ans;
    for(int j=k-1;j>=0;--j){
        long long t=b[j][k];for(int v=j+1;v<k;++v)t-=1ll*b[j][v]*ans.c[v];
        ans.c[j]=red(t);ans.witness[ans.nw++]=piv[j];
    }
    return ans;
}
void test_all(Keep omit,int remaining,set<Small> &solutions){
    Solution s=solve(omit);
    if(s.consistent){
        if(s.rank<(int)chosen.size())return;
        solutions.insert(s.c);
    }
    if(!remaining)return;
    for(int i=0;i<s.nw;++i){
        int x=s.witness[i];assert(!has(omit,x));Keep m=omit;set_bit(m,x);
        test_all(m,remaining-1,solutions);
    }
}
void sparse_fit(Keep covered){
    int k=chosen.size(),budget=6-k;
    int uncovered=128-__builtin_popcountll(covered[0])-__builtin_popcountll(covered[1]);
    if(uncovered>budget)return;
    Keep omit{~covered[0],~covered[1]};
    set<Small> solutions;test_all(omit,budget-uncovered,solutions);
    for(auto coeff:solutions){
        bool all=true;for(int j=0;j<k;++j)if(!coeff[j])all=false;
        if(!all)continue;
        vector<int> errors;
        for(int i=0;i<128;++i){
            long long z=0;for(int j=0;j<k;++j)z+=1ll*coeff[j]*units[phases[chosen[j]][i]];
            if(red(z)!=1)errors.push_back(i);
        }
        assert((int)errors.size()<=budget);
        fprintf(report,"{\"indices\":[");
        for(int j=0;j<k;++j)fprintf(report,j?",%d":"%d",chosen[j]);
        fputs("],\"coefficients_mod_65537\":[",report);
        for(int j=0;j<k;++j)fprintf(report,j?",%d":"%d",coeff[j]);
        fputs("],\"computational_exception_coordinates\":[",report);
        for(size_t j=0;j<errors.size();++j)fprintf(report,j?",%d":"%d",errors[j]);
        fputs("]}\n",report);++found;
    }
}
int popcount(const Mask &v){int n=0;for(auto w:v)n+=__builtin_popcountll(w);return n;}
void search(Mask live,Keep covered){
    int m=chosen.size();++cliques[m];
    if(m>=4){
        if(++seen>limit){capped=true;return;}
        sparse_fit(covered);
    }
    if(m==6 || m+popcount(live)<4)return;
    for(int w=0;w<words;++w)while(live[w]){
        int j=64*w+__builtin_ctzll(live[w]);live[w]&=live[w]-1;
        Mask next(words);for(int p=w;p<words;++p)next[p]=live[p]&adjacency[j][p];
        Keep c{covered[0]|support[j][0],covered[1]|support[j][1]};
        chosen.push_back(j);search(std::move(next),c);chosen.pop_back();if(capped)return;
    }
}
int main(int argc,char**argv){
    if(argc!=4&&argc!=5)return 2;
    int fixed=argc==5?atoi(argv[4]):1;if(fixed<1||fixed>3)return 2;
    FILE *f=fopen(argv[1],"rb");assert(f && fread(&ncol,4,1,f)==1 && ncol>0);
    words=(ncol+63)/64;phases.resize(ncol);support.resize(ncol);
    assert(fread(phases.data(),sizeof(Phase),ncol,f)==static_cast<size_t>(ncol));
    Phase targ{};assert(fread(targ.data(),1,128,f)==128);
    adjacency.assign(ncol,Mask(words));
    for(auto &r:adjacency)assert(fread(r.data(),8,words,f)==static_cast<size_t>(words));
    assert(fgetc(f)==EOF);fclose(f);
    for(int i=0;i<ncol;++i)for(int j=0;j<128;++j){
        int x=phases[i][j];assert(x<=4&&targ[j]<4);
        if(x<4){phases[i][j]=(x+4-targ[j])&3;set_bit(support[i],j);}
    }
    invv[1]=1;for(int i=2;i<P;++i)invv[i]=P-1ll*(P/i)*invv[P%i]%P;
    limit=strtoull(argv[3],nullptr,10);report=fopen(argv[2],"w");assert(report);
    chosen.push_back(0);auto live=adjacency[0];auto cov=support[0];
    for(int v=1;v<fixed;++v){
        assert(ncol>v && (live[0]&(1ull<<v)));chosen.push_back(v);
        for(int w=0;w<words;++w)live[w]&=adjacency[v][w];
        cov[0]|=support[v][0];cov[1]|=support[v][1];
    }
    search(live,cov);fclose(report);
    cout<<"{\"capped\":"<<(capped?"true":"false")<<",\"cliques\":[";
    for(int j=0;j<7;++j)cout<<(j?",":"")<<cliques[j];
    cout<<"],\"field_fits\":"<<fits<<",\"hits\":"<<found<<"}\n";
}
