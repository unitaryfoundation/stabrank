#pragma once
#include "exact2.hpp"
#include <limits>
#include <cstdint>
#include <set>
#include <string>
using namespace std;
template<int n> struct Groups{
    static constexpr int d=1<<n,N=1<<(2*n);
    signed char A[N]={};
    int labels[d]={},signs[d]={1};
    vector<short> good;
    int cnt=0;
    int cap=0;
    vector<vector<int>>* keep=nullptr;
    bool gen(int k,int lo){
        if(k==n){
            if(keep){vector<int> L;for(int i=1;i<d;i++)L.push_back(labels[i]*signs[i]);keep->push_back(L);}
            ++cnt;return cnt>=cap;}
        int lim=1<<(n+1+k);
        auto it=lower_bound(good.begin(),good.end(),lo);
        for(;it!=good.end()&&*it<lim;++it){
            int a=*it;
            int m=1<<k;
            int ok=A[a];
            for(int j=1;j<m&&ok;++j){
                int b=labels[j],x=a^b;
                if(x<a||sym<n>(a,b)){ok=0;break;}
                int s=signs[j]*mul<n>(a,b);
                labels[j+m]=x;signs[j+m]=s;
                ok&=s>0?A[x]:((A[x]&1)<<1)|(A[x]>>1);
            }
            if(!ok)continue;
            labels[m]=a;signs[m]=1;
            int start=1<<(32-__builtin_clz(a));
            if((ok&1)&&gen(k+1,start))return true;
            if(ok&2){
                for(int j=m;j<2*m;j++)signs[j]*=-1;
                if(gen(k+1,start))return true;
            }
        }
        return false;
    }
    int count(int limit=1){
        for(int a=1;a<N;a++)if(A[a])good.push_back(a);
        cap=limit;cnt=0;
        if(good.size()>=d-1)gen(0,1);
        return cnt;
    }
};
template<int n> struct Book{
    static constexpr int d=1<<n,N=d*d;
    vector<Probe<n>> probes;
    void init(){
        if(!probes.empty())return;
        probes.resize(N);
        for(int i=1;i<N;i++)probes[i].init(i);
    }
};
Book<5> B5;
Book<6> B6;
template<int n> int three_test(int* v,Book<n>& B,int maxc,int& ok){
    constexpr int N=1<<(2*n);
    B.init();
    Groups<n> G;
    ok=0;
    for(int a=1;a<N;a++)for(int s:{1,-1}){
        if(two(B.probes[a],v,-s)){
            G.A[a]|=(s>0?1:2);++ok;
        }
    }
    return G.count(maxc);
}
