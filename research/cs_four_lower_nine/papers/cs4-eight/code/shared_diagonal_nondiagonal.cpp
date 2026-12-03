// Exact non-computational stabilizer partners in an allowed signed Pauli table.
// Stratify the output rays by their support translation subspace W, then test
// every Gaussian phase polynomial on each admissible affine support.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <vector>

using namespace std;
using Mask=array<uint64_t,512>;
using Word=uint16_t;
using Gen=array<Word,7>;
using Group=array<Word,128>;
using Small=array<uint8_t,7>;
vector<Mask> pair_table(32768);
vector<Mask> triple_table;
Mask single{};
int expectation[32768];
int target_phase[128];
int wt(int x){return __builtin_popcount(static_cast<unsigned>(x));}
Word multiply(Word p,Word q){
    int x=(p>>7)&127,z=p&127,u=(q>>7)&127,v=q&127;
    int e=wt(x&z)+wt(u&v)+2*wt(z&u)-wt((x^u)&(z^v));
    assert(!(e&1));return p^q^(((e>>1)&1)<<14);
}
struct Space {
    array<uint64_t,2> bits{};
    Small rows{},dual{},zeros{};
    array<uint8_t,128> translate_z{},directions{};
    uint8_t k=0;
};
vector<Space> spaces[8];
void add_space(const Small &basis,int k){
    Space w{};w.rows=basis;w.k=k;
    bool span_z[128]{};span_z[0]=true;int zz=0;
    for(int z=1;z<128;++z){
        int e=0;for(int j=0;j<k;++j)e|=(wt(z&basis[j])&1)<<j;
        if(e && !(e&(e-1)) && !w.dual[__builtin_ctz(e)])w.dual[__builtin_ctz(e)]=z;
        if(!e&&!span_z[z]){
            w.zeros[zz++]=z;
            bool t[128]{};for(int x=0;x<128;++x)if(span_z[x])t[x^z]=true;
            for(int x=0;x<128;++x)span_z[x]|=t[x];
        }
    }
    assert(zz==7-k);
    for(int j=0;j<k;++j){
        assert(w.dual[j]);
        for(int i=0;i<(1<<j);++i){
            w.translate_z[i+(1<<j)]=w.translate_z[i]^w.dual[j];
            w.directions[i+(1<<j)]=w.directions[i]^basis[j];
        }
    }
    for(int i=1;i<(1<<k);++i){int x=w.directions[i];w.bits[x>>6]|=1ull<<(x&63);}
    spaces[k].push_back(w);
}
void subspaces(int n,int k,int pivots,int last,Small &g){
    if(n==k){add_space(g,k);return;}
    for(int idx=last+1;idx<=7-(k-n);++idx){
        for(int v=1<<idx;v<(2<<idx);++v)if(!(v&pivots)){
            g[n]=v;subspaces(n+1,k,pivots|(1<<idx),idx,g);
        }
    }
}
struct Find {
    Mask ban;
    uint64_t limit,found=0,nodes=0,affine_passes=0,spatial_passes=0;
    int used=0;size_t store_limit;vector<Gen> examples;
    array<array<uint64_t,2>,8> exposed{};
    Group group{};Gen generators{};
    array<int,7> columns{};
    array<int,8> profile{};
    bool ranked;int anchor_k=0,anchor_score=0;int min_dim=1;Mask anchor{},prior_mask{};
    Find(const Gen &g,uint64_t max_count,size_t store,bool max_anchor,bool second_only=false,const Gen *prior=nullptr):ban(single),limit(max_count),store_limit(store),ranked(max_anchor){
        Group a{};
        for(int j=0;j<7;++j)for(int i=0;i<(1<<j);++i)a[i+(1<<j)]=multiply(a[i],g[j]);
        array<bool,128> xs{};
        for(int p:a){
            xs[(p>>7)&127]=true;anchor_score+=expectation[p];anchor[p>>6]|=1ull<<(p&63);
            if(!(p&16383))continue;
            for(int j=0;j<512;++j)ban[j]|=pair_table[p][j];
        }
        int volume=count(xs.begin(),xs.end(),true);anchor_k=__builtin_ctz(volume);assert(volume==(1<<anchor_k));
        if(second_only){
            int off=0;
            while(off<128){
                bool ok=true;for(int p:a)if(!(p&16256)&&((wt(off&p&127)^(p>>14))&1)){ok=false;break;}
                if(ok)break;++off;
            }
            assert(off<128);array<bool,128> seen{};int cnt[4]{};
            for(int p:a){
                int x=(p>>7)&127,z=p&127;if(seen[x])continue;seen[x]=true;
                int ratio=(target_phase[off^x]-wt(x&z)-2*wt(z&off)-2*(p>>14))&3;
                ++cnt[ratio];
            }
            int residual=128-*max_element(cnt,cnt+4);
            while(5*(1<<min_dim)<residual)++min_dim;
        }
        if(prior){
            Group first{};
            for(int k=0;k<7;++k)for(int i=0;i<(1<<k);++i)first[i+(1<<k)]=multiply(first[i],(*prior)[k]);
            for(int p:first){
                if(!p)continue;
                prior_mask[p>>6]|=1ull<<(p&63);
                for(int j=0;j<512;++j)ban[j]|=pair_table[p][j];
                for(int q:a)if(q&&((triple_table[p][q>>6]>>(q&63))&1)){
                    if(p==q){for(int j=0;j<512;++j)ban[j]|=triple_table[p][j];}
                    else{
                        int u=multiply(p,q)^16384;
                        ban[p>>6]|=1ull<<(p&63);ban[q>>6]|=1ull<<(q&63);ban[u>>6]|=1ull<<(u&63);
                    }
                }
            }
            prior_mask[0]|=1;
        }
        for(int x=1;x<128;++x){
            int n=0;
            for(int a=0;a<2;++a){
                int j=2*x+a;
                n+=__builtin_popcountll(~(ban[j]&ban[256+j]));
            }
            for(int k=1;k<=7;++k)if(n>=(1<<(7-k)))exposed[k][x>>6]|=1ull<<(x&63);
        }
    }
    bool add(int size,Word g){
        for(int i=0;i<size;++i){
            int t=multiply(group[i],g);
            if((ban[t>>6]>>(t&63))&1)return false;
            group[size+i]=t;
        }
        return true;
    }
    void quadratic(const Space &w,int i){
        ++nodes;
        if(i==w.k){
            if(ranked && i==anchor_k){
                int score=0;bool same=true,was_prior=true;
                for(int p:group){
                    score+=expectation[p];if(!((anchor[p>>6]>>(p&63))&1))same=false;
                    if(!((prior_mask[p>>6]>>(p&63))&1))was_prior=false;
                }
                if(same||was_prior||score>anchor_score)return;
            }
            ++found;if(examples.size()<store_limit)examples.push_back(generators);return;
        }
        int k=w.k,low=0;
        for(int j=0;j<i;++j)if((columns[j]>>i)&1)low|=1<<j;
        int size=1<<(7-k+i);
        for(int hi=0;hi<(1<<(k-i));++hi){
            int a=low|(hi<<i),u=(w.rows[i]<<7)|w.translate_z[a];
            for(int s=0;s<=1;++s){
                int h=u|(s<<14);
                if(!add(size,h))continue;
                columns[i]=a;generators[7-k+i]=h;quadratic(w,i+1);
                if(found>=limit)return;
            }
        }
    }
    void dimension(int k){
            const auto &s=exposed[k];
            for(const auto &w:spaces[k]){
                if((w.bits[0]&~s[0])||(w.bits[1]&~s[1]))continue;
                ++spatial_passes;
                for(int b=0;b<(1<<(7-k));++b){
                    bool allowed=true;group[0]=0;
                    for(int j=0;j<7-k;++j){
                        Word h=w.zeros[j]|(((b>>j)&1)<<14);
                        if(!add(1<<j,h)){allowed=false;break;}
                        generators[j]=h;
                    }
                    if(allowed){++affine_passes;quadratic(w,0);}
                    if(found>=limit)return;
                }
            }
    }
    void run(bool profile_mode){
        const uint64_t total_cap=limit;int top=ranked?anchor_k:7;
        for(int k=top;k>=min_dim;--k){
            uint64_t before=found;
            if(profile_mode)limit=found+5;
            dimension(k);profile[k]=int(found-before);
            if(!profile_mode && found>=total_cap)return;
        }
    }
};
int main(int argc,char**argv){
    if(argc!=7&&argc!=8&&argc!=9)return 2;
    bool fixed_two=argc==9&&string(argv[7])=="two";
    bool second=argc==8&&string(argv[7])=="second";
    bool ranked=fixed_two||second||(argc==8 && (string(argv[7])=="maximal"||string(argv[7])=="profile"));
    bool profile_mode=argc==8 && string(argv[7])=="profile";
    if(argc>=8&&!ranked)return 2;
    FILE*f=fopen(argv[1],"rb");assert(f && fread(pair_table.data(),sizeof(Mask),32768,f)==32768);fclose(f);
    if(fixed_two){
        triple_table.resize(32768);f=fopen(argv[8],"rb");
        assert(f && fread(triple_table.data(),sizeof(Mask),32768,f)==32768);fclose(f);
    }
    f=fopen(argv[2],"rb");assert(f);
    for(int j=0;j<32768;++j){int s=fgetc(f);assert(s==0||s==1);if(s)single[j>>6]|=1ull<<(j&63);}
    assert(fgetc(f)==EOF);fclose(f);
    Small h{};const int expected[8]={1,127,2667,11811,11811,2667,127,1};
    for(int i=1;i<=7;++i){subspaces(0,i,0,-1,h);assert(static_cast<int>(spaces[i].size())==expected[i]);}
    if(ranked){
        for(int j=0;j<128;++j)target_phase[j]=2*((j&7)==7)+(((j>>3)&3)==3)+((j>>5)==3);
        const int re[4]={1,0,-1,0},im[4]={0,1,0,-1};
        for(int p=0;p<16384;++p){
            int x=p>>7,z=p&127,a=0,b=0;
            for(int j=0;j<128;++j){
                int e=(target_phase[j]-target_phase[j^x]+wt(x&z)+2*wt(j&z))&3;
                a+=re[e];b+=im[e];
            }
            assert(!b);expectation[p]=a;expectation[p|16384]=-a;
        }
    }
    f=fopen(argv[3],"rb");assert(f);FILE*out=fopen(argv[4],"w");assert(out);
    uint64_t cap=strtoull(argv[5],nullptr,10);size_t store=strtoull(argv[6],nullptr,10);
    uint32_t idx;Gen g{},prior{};
    while(fread(&idx,4,1,f)==1){
        if(fixed_two)assert(fread(prior.data(),2,7,f)==7);
        assert(fread(g.data(),2,7,f)==7);
        Find find(g,cap,store,ranked,second,fixed_two?&prior:nullptr);find.run(profile_mode);
        int slots=5,volume=1<<find.anchor_k,nonbasis=0;
        for(int k=7;k>=1;--k){
            int a=min(slots,find.profile[k]);volume+=a*(1<<k);slots-=a;nonbasis+=a;
        }
        volume+=slots;
        fprintf(out,"{\"cover_index\":%u,\"nonbasis_partners\":%llu,\"capped\":%s,\"support_spaces_examined\":%llu,\"affine_supports_examined\":%llu,\"nodes\":%llu,\"maximal_anchor\":%s,\"anchor_k\":%d,\"capacity_profile\":[",
                idx,(unsigned long long)find.found,(find.found>=cap?"true":"false"),
                (unsigned long long)find.spatial_passes,(unsigned long long)find.affine_passes,
                (unsigned long long)find.nodes,ranked?"true":"false",find.anchor_k);
        for(int k=0;k<=7;++k)fprintf(out,k?",%d":"%d",find.profile[k]);
        fprintf(out,"],\"support_volume_feasible\":%s,\"examples\":[",(nonbasis>=3&&volume>=128?"true":"false"));
        for(size_t i=0;i<find.examples.size();++i){
            if(i)fputc(',',out);fputc('[',out);
            for(int j=0;j<7;++j)fprintf(out,j?",%u":"%u",find.examples[i][j]);
            fputc(']',out);
        }
        fputs("]}\n",out);fflush(out);
    }
    fclose(out);fclose(f);
}
