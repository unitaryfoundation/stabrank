// Build each fixed anchor's graph with both five-rank pair and four-rank triple bans.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace std;
using Mask=array<uint64_t,512>;
using Group=array<uint16_t,127>;
vector<Mask> two(32768),three(32768);
int pc(int i){return __builtin_popcount(static_cast<unsigned>(i));}
int third(int p,int q){
    int x=(p>>7)&127,z=p&127,u=(q>>7)&127,v=q&127;
    int e=pc(x&z)+pc(u&v)+2*pc(z&u)-pc((x^u)&(z^v));
    assert(!(e&1));return (p^q)^((((e>>1)&1)^1)<<14);
}
void mark(Mask &b,int p){b[p>>6]|=1ull<<(p&63);}
bool present(const Mask &b,int p){return (b[p>>6]>>(p&63))&1;}
void load(const char*path,vector<Mask>&m){
    FILE*f=fopen(path,"rb");assert(f && fread(m.data(),sizeof(Mask),32768,f)==32768);fclose(f);
}
int degree[32768]{};
vector<uint64_t> build(vector<Group> &groups,int fixed){
    int n=groups.size();
    for(auto &g:groups)sort(g.begin(),g.end(),[&](int a,int b){return degree[a]>degree[b];});
    int words=(n+63)/64;
    vector<uint64_t> graph(size_t(n)*words);
    for(int i=0;i<n;++i){
        Mask bad{};
        for(int q:groups[i])for(int w=0;w<512;++w)bad[w]|=two[q][w];
        for(int a=0;a<min(i,fixed);++a){
            for(int p:groups[a])for(int q:groups[i])if(present(three[p],q)){
                if(p==q){
                    for(int w=0;w<512;++w)bad[w]|=three[p][w];
                }else{
                    assert((p&16383)!=(q&16383));
                    mark(bad,p);mark(bad,q);mark(bad,third(p,q));
                }
            }
        }
        for(int j=i+1;j<n;++j){
            bool ok=true;
            for(int p:groups[j])if(present(bad,p)){ok=false;break;}
            if(ok){
                graph[size_t(i)*words+(j>>6)]|=1ull<<(j&63);
                graph[size_t(j)*words+(i>>6)]|=1ull<<(i&63);
            }
        }
    }
    return graph;
}
int main(int argc,char**argv){
    if(argc!=4&&argc!=5&&argc!=6)return 2;
    bool pipe_three=argc==4 && !strcmp(argv[3],"--fixed-three-pipe");
    bool pipe_mode=pipe_three||(argc==4 && !strcmp(argv[3],"--fixed-two-pipe"));
    if(argc==4&&!pipe_mode)return 2;
    int fixed=pipe_mode?(pipe_three?3:2):argc==6?atoi(argv[5]):1;if(fixed<1||fixed>3)return 2;
    load(argv[1],two);load(argv[2],three);
    for(int p=1;p<32768;++p)for(auto v:two[p])degree[p]+=__builtin_popcountll(v);
    FILE*in=pipe_mode?stdin:fopen(argv[3],"rb");assert(in);
    FILE*out=pipe_mode?stdout:fopen(argv[4],"wb");assert(out);
    int n;
    while(fread(&n,4,1,in)==1){
        assert(n>0);vector<Group> groups(n);
        assert(fread(groups.data(),sizeof(Group),n,in)==static_cast<size_t>(n));
        auto graph=build(groups,fixed);
        assert(fwrite(graph.data(),8,graph.size(),out)==graph.size());fflush(out);
        if(!pipe_mode)break;
    }
    if(!pipe_mode){fclose(in);fclose(out);}
}
