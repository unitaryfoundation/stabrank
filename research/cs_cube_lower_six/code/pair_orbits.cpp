// Complete ordered pair orbits and the common signed Pauli test.
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
using M=std::uint64_t;
using Perm=std::array<unsigned char,64>;
struct Ray{
    M s=0,l=0,h=0;
    bool operator==(const Ray& o)const{return s==o.s && l==o.l && h==o.h;}
};
struct Hash{
    size_t operator()(const Ray& r)const{return (r.s*UINT64_C(0xbf58476d1ce4e5b9))^(r.l*UINT64_C(0x94d049bb133111eb))^(r.h*UINT64_C(0x9e3779b97f4a7c15));}
};
void check(bool t){if(!t)throw std::runtime_error("pair certificate invariant failed");}
int ct(M v){return __builtin_ctzll(v);}
int wt(M v){return __builtin_popcountll(v);}
int angle(Ray r,int x){return ((r.l>>x)&1)+2*((r.h>>x)&1);}
int target(int x){return ((x&3)==3)+(((x>>2)&3)==3)+((x>>4)==3);}
Ray canonical(Ray r){
    int e=angle(r,ct(r.s));
    if(e&1){r.h^=r.s^r.l;r.l^=r.s;}
    if(e&2)r.h^=r.s;
    return r;
}
void put(Ray& r,int x,int e){
    M m=M(1)<<x;r.s|=m;if(e&1)r.l|=m;if(e&2)r.h|=m;
}
Ray ratio(Ray r){
    Ray v;
    for(M b=r.s;b;b&=b-1){int x=ct(b);put(v,x,angle(r,x)-target(x)+4);}
    return canonical(v);
}
Ray image(Ray ratio_ray,const Perm& p,bool anti){
    Ray r;
    for(M b=ratio_ray.s;b;b&=b-1){int x=ct(b);put(r,p[x],anti?4-angle(ratio_ray,x):angle(ratio_ray,x));}
    return canonical(r);
}
std::vector<Perm> permutations(){
    std::array<int,3> blocks={0,1,2};std::array<int,4> a={0,1,2,3};
    std::vector<std::array<int,4>> local;
    do {local.push_back(a);}while(std::next_permutation(a.begin(),a.end()));
    std::vector<Perm> group;
    do{
        for(auto &u:local)for(auto &v:local)for(auto &w:local){
            Perm p;
            for(int x=0;x<64;++x)p[x]=(u[x&3]<<(2*blocks[0])) | (v[(x>>2)&3]<<(2*blocks[1])) | (w[x>>4]<<(2*blocks[2]));
            group.push_back(p);
        }
    }while(std::next_permutation(blocks.begin(),blocks.end()));
    return group;
}
int eigen(Ray r,int a,int b){
    int result=0;
    for(M m=r.s;m;m&=m-1){
        int x=ct(m),y=x^a;
        if(!((r.s>>y)&1))return 0;
        int d=(angle(r,x)+wt(a&b)+2*wt(x&b)-angle(r,y)+4)&3;
        if(d&1)return 0;
        int sign=1-d;
        if(result && result!=sign)return 0;
        result=sign;
    }
    return result;
}
Ray read_ray(std::string s,std::string l,std::string h){return {std::stoull(s,nullptr,16),std::stoull(l,nullptr,16),std::stoull(h,nullptr,16)};}
struct Second{Ray ray;int score;};
int main(int argc,char** argv){
    check(argc==4);std::ifstream firsts(argv[1]),seconds(argv[2]);std::ofstream summary(argv[3]);
    check(bool(firsts)&&bool(seconds)&&bool(summary));std::string header,s,l,h,kind;
    std::getline(firsts,header);std::array<Ray,45> first{};std::array<int,45> orbit_sizes{};
    int fid,sz,score,first_score,sid,parity,q;
    while(firsts>>fid>>sz>>score>>s>>l>>h){first[fid]=read_ray(s,l,h);orbit_sizes[fid]=sz;}
    std::getline(seconds,header);std::array<std::vector<Second>,45> groups;
    while(seconds>>fid>>first_score>>sid>>parity>>q>>score>>kind>>s>>l>>h)groups[fid].push_back({read_ray(s,l,h),score});
    auto group=permutations();check(group.size()==82944);
    std::cout<<"first_orbit\tmultiplicity_under_first_stabilizer\tsecond_score\tsupport_hex\tlow_hex\thigh_hex\n";
    summary<<"first_orbit\tincoming\tall_pair_classes\tincoming_with_signed_overlap\tremaining_physical_seconds\tremaining_pair_classes\n";
    int total=0,reduced=0,logical=0;
    for(int i=1;i<=44;++i){
        const auto& pool=groups[i];if(pool.empty())continue;
        const auto f=ratio(first[i]);
        std::vector<int> subgroup;
        for(int id=0;id<int(group.size());++id)for(int anti=0;anti<2;++anti)
            if(image(f,group[id],anti)==f)subgroup.push_back(id*2+anti);
        check(subgroup.size()*orbit_sizes[i]==2*group.size());
        std::vector<std::array<int,3>> paulis;
        for(int a=0;a<64;++a)for(int b=0;b<64;++b)if(a||b){
            int sign=eigen(first[i],a,b);if(sign)paulis.push_back({a,b,sign});
        }
        check(paulis.size()==63);
        std::unordered_map<Ray,int,Hash> ids;std::vector<bool> seen(pool.size());
        for(int j=0;j<int(pool.size());++j)check(ids.emplace(ratio(pool[j].ray),j).second);
        int classes=0,blocked=0,passing=0,weights=0;
        for(int j=0;j<int(pool.size());++j)if(!seen[j]){
            ++classes;int weight=0;Ray r=pool[j].ray,relative=ratio(r);
            for(int h:subgroup){
                int k=ids.at(image(relative,group[h/2],h&1));check(pool[k].score==pool[j].score);
                if(!seen[k]){seen[k]=true;++weight;}
            }
            check(weight>0 && subgroup.size()%weight==0);weights+=weight;
            bool overlap=false;
            for(auto p:paulis)if(eigen(r,p[0],p[1])==p[2]){overlap=true;break;}
            if(overlap){blocked+=weight;continue;}
            ++passing;
            std::cout<<i<<'\t'<<weight<<'\t'<<pool[j].score<<'\t'<<std::hex<<r.s<<'\t'<<r.l<<'\t'<<r.h<<std::dec<<'\n';
        }
        check(weights==int(pool.size()));
        summary<<i<<'\t'<<weights<<'\t'<<classes<<'\t'<<blocked<<'\t'<<weights-blocked<<'\t'<<passing<<'\n';
        total+=weights;reduced+=passing;logical+=weights-blocked;
    }
    check(total==376001);
    std::cerr<<"ordered seconds "<<total<<" compatible "<<logical<<" compatible ordered pair classes "<<reduced<<'\n';
}
