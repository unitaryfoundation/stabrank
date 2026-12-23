// Compute the diagonal stabilizer directly from the union of the two
// supports. Low five bits are the remaining sites, high bit is physical k.
#include <cstdint>
#include <map>
using Masks=array<unsigned long long,2>;
#include "t7_zphysical.hpp"
struct ZProfile{
    map<array<int,6>,long> capacities;
    map<int,long> maximum;
    int block;
    unsigned long long even=0,eligible=0;
    unsigned flip=0;
    vector<unsigned> supports;
    ZProfile(int m):block(m){
        if(m!=4 && m!=6)return;
        int p=64|((1<<(m-1))-1);
        for(int x=0;x<32;x++)if(__builtin_parity(x&p))flip|=1u<<x;
        for(int t=1;t<64;t++)if(!__builtin_parity(t)){
            even|=1ULL<<t;
            if(max(__builtin_popcount(t),__builtin_popcount(t^p))>=4)
                eligible|=1ULL<<t;
        }
        for(auto &t:terms){
            unsigned s=0;
            for(int j=0;j<32;j++)if(t[j]!=Z(0)||t[j+32]!=Z(0))s|=1u<<j;
            assert(s);
            supports.push_back(s);
        }
    }
    void record(const Basis &a,const Basis &b){
        array<int,6> c{};
        int best=0;
        Masks checks[6]{};
        for(int i=0;i<6;i++){
            // The decoded high bit is j xor k. Restore k using j=q(rest).
            unsigned u=supports[a[i]],v=supports[b[i]];
            unsigned swap=(u^v)&flip;
            auto s=(u^swap)|(uint64_t(v^swap)<<32);
            auto &r=checks[i];
            for(int z=0;z<64;z++){
                int signs=0;
                for(auto v=s;v;v&=v-1){
                    signs|=1<<__builtin_parity(z&__builtin_ctzll(v));
                    if(signs==3)break;
                }
                if(signs!=3)r[signs-1]|=1ULL<<z;
            }
            physical_check(u,v,block,r);
            c[i]=__builtin_popcountll((r[0]|r[1])&eligible);
            for(int j=0;j<i;j++){
                auto common=(r[0]&checks[j][0])|(r[1]&checks[j][1]);
                best=max(best,__builtin_popcountll(common&even));
            }
        }
        cout<<block;
        for(auto r:checks)cout<<" "<<r[0]<<" "<<r[1];
        cout<<"\n";
        sort(c.begin(),c.end());
        if(block==4){
            capacities[c]++;
        }else{
            maximum[best]++;
        }
    }
    void report(){
        for(auto &it:capacities){
            cerr<<"capacities ";
            for(int x:it.first)cerr<<x<<" ";
            cerr<<"count "<<it.second<<"\n";
        }
        for(auto &it:maximum)cerr<<"maximum "<<it.first<<" count "<<it.second<<"\n";
    }
};
