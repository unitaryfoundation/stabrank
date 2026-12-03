// Exact necessary rank-two tests on affine restrictions and Pauli projections
// of a seven-qubit residual. All six Pauli-translation characters are varied.
#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace fs=std::filesystem;
using U8=std::uint8_t; using U16=std::uint16_t; using U32=std::uint32_t; using U64=std::uint64_t;
constexpr int prime=257;
constexpr std::array<int,5> roots{1,16,256,241,0};
int add(int a,int b){int v=a+b;return v>=prime?v-prime:v;}
int sub(int a,int b){int v=a-b;return v<0?v+prime:v;}
int parity(int x){return __builtin_parity(static_cast<unsigned>(x));}

struct Projector {
    std::array<U8,4> left,right;
    std::array<U16,4> phases;
};
struct RankTwo {
    std::array<int,prime> inverses{};
    std::vector<U64> table;
    std::vector<Projector> projections;
    U32 key(int a,int b,int c,int d) const {
        if(a){int r=inverses[a];return ((r*b%prime)*prime+r*c%prime)*prime+r*d%prime;}
        constexpr int offset=prime*prime*prime;
        if(b){int r=inverses[b];return offset+(r*c%prime)*prime+r*d%prime;}
        if(c)return offset+prime*prime+inverses[c]*d%prime;
        return offset+prime*prime+prime+(d==0);
    }
    bool okay(int a,int b,int c,int d) const {
        auto k=key(a,b,c,d);
        return table[k>>6]>>(k&63)&1;
    }
    RankTwo() {
        inverses[1]=1;
        for(int j=2;j<prime;++j)inverses[j]=prime-(prime/j*inverses[prime%j])%prime;
        table.resize((prime*prime*prime+prime*prime+prime+2+63)/64);
        std::vector<std::array<int,4>> rays;
        for(int i=0;i<4;++i){std::array<int,4>a{};a[i]=1;rays.push_back(a);}
        for(int i=0;i<4;++i)for(int j=i+1;j<4;++j)for(int p=0;p<4;++p){
            std::array<int,4>a{};a[i]=1;a[j]=roots[p];rays.push_back(a);}
        for(int a=0;a<4;++a)for(int b=0;b<4;++b)for(int c=0;c<2;++c)
            rays.push_back({1,roots[a],roots[b],roots[(a+b+2*c)%4]});
        auto mark=[&](int a,int b,int c,int d){auto k=key(a,b,c,d);table[k>>6]|=U64(1)<<(k&63);};
        mark(0,0,0,0);
        for(const auto&a:rays)mark(a[0],a[1],a[2],a[3]);
        for(size_t a=0;a<rays.size();++a)for(size_t b=a+1;b<rays.size();++b){
            std::array<int,4>v=rays[a];
            for(int t=1;t<prime;++t){
                for(int k=0;k<4;++k)v[k]=add(v[k],rays[b][k]);
                mark(v[0],v[1],v[2],v[3]);}}
        for(int x=1;x<8;++x)for(int z=0;z<8;++z)for(int sign: {1,-1}){
            int pivot=x&-x;
            Projector p{};int j=0;
            for(int u=0;u<8;++u)if(!(u&pivot)){
                p.left[j]=u;p.right[j]=u^x;
                int phase=(__builtin_popcount(x&z)+2*parity((u^x)&z)+(sign<0?2:0))%4;
                p.phases[j++]=roots[phase];
            }
            projections.push_back(p);
        }
        // Deterministically start with projections onto mixed X/Z outcomes.
        std::rotate(projections.begin(),projections.begin()+37,projections.end());
    }
    bool cube(const std::array<int,8>& v)const {
        // All fourteen diagonal affine two-flats are restrictions by a
        // computational Pauli. The remaining 112 effects project a Pauli
        // and choose the computational transversal x_pivot=0.
        for(int z=1;z<8;++z)for(int s=0;s<2;++s){
            std::array<int,4>a{};int j=0;
            for(int u=0;u<8;++u)if(parity(u&z)==s)a[j++]=v[u];
            if(!okay(a[0],a[1],a[2],a[3]))return false;}
        for(const auto&p:projections){
            std::array<int,4>a;
            for(int j=0;j<4;++j)a[j]=(v[p.left[j]]+p.phases[j]*v[p.right[j]])%prime;
            if(!okay(a[0],a[1],a[2],a[3]))return false;}
        return true;
    }
};

struct Half {
    std::array<U8,3> phase{},mask{};
    std::array<int,4> val{};
    int active=0;
};
struct Search {
    RankTwo test;
    U16 raw[7][128]{};
    int signed_term[6][5][128]{};
    std::vector<Half> left,right;
    std::array<U64,8> reach{},passes{};
    U64 solutions=0;
    std::ofstream endpoints;
    void setup(const fs::path& root,int first,int stop) {
        std::ifstream in(root/"grid.bin",std::ios::binary);
        if(!in.read(reinterpret_cast<char*>(raw),sizeof(raw)))throw std::runtime_error("grid");
        for(int i=0;i<6;++i)for(int g=0;g<5;++g)for(int z=0;z<128;++z)
            signed_term[i][g][z]=roots[g]*raw[i+1][z]%prime;
        for(int offset: {0,3}){
            auto& part=offset?right:left;
            for(int x=0;x<17;++x)for(int y=0;y<17;++y)for(int z=0;z<17;++z){
                std::array<int,3> specified{x,y,z};
                Half h;
                for(int i=0;i<3;++i) {
                    int d=specified[i];
                    h.phase[i]=d/4;h.mask[i]=d%4; h.active+=d<16;
                    for(int j=0;j<4;++j) {
                        int t=signed_term[offset+i][h.phase[i]][j];
                        h.val[j]=parity(j&h.mask[i])?sub(h.val[j],t):add(h.val[j],t);}}
                part.push_back(h);
            }
        }
        auto path=root/("endpoints-"+std::to_string(first)+"-"+std::to_string(stop)+".tsv");
        endpoints.open(path);
    }
    bool faces(int k,const std::array<int,128>& v) const {
        int half=1<<(k-1),total=2*half;
        // Check the newly added half first, using the first two axes.
        if(!test.okay(v[half],v[half+1],v[half+2],v[half+3]))return false;
        // Every axis-aligned three-cube is a stabilizer restriction. Cubes
        // wholly in the previously accepted lower half need not be retested.
        for(int c=2;c<k;++c)for(int b=1;b<c;++b)for(int a=0;a<b;++a){
            int aa=1<<a,bb=1<<b,cc=1<<c,axes=aa|bb|cc;
            for(int o=0;o<total;++o)if(!(o&axes) && ((o|axes)&half)){
                std::array<int,8> cube{v[o],v[o|aa],v[o|bb],v[o|aa|bb],
                    v[o|cc],v[o|cc|aa],v[o|cc|bb],v[o|axes]};
                if(!test.cube(cube))return false;
            }}
        return true;
    }
    void extend(int k,std::array<U8,6>& phase,std::array<U8,6>& mask,std::array<int,128>& v) {
        if(k==7){
            ++solutions;
            for(int i=0;i<6;++i)endpoints<<int(phase[i])<<'\t'<<int(mask[i])<<(i==5?'\n':'\t');
            return;
        }
        int n=1<<k;
        std::array<std::array<int,64>,6> twice{};
        std::array<int,6> active{};int h=0;
        for(int i=0;i<6;++i)if(phase[i]!=4)active[h++]=i;
        for(int x=0;x<n;++x){
            int y=x+n,u=raw[0][y];
            for(int j=0;j<h;++j){
                int i=active[j],t=signed_term[i][phase[i]][y];
                if(parity(x&mask[i]) && t)t=prime-t;
                twice[j][x]=add(t,t);u=add(u,t);
            }
            v[y]=u;
        }
        int previous=0;
        for(int code=0;code<(1<<h);++code){
            int gray=code^(code>>1);
            if(code){
                int j=__builtin_ctz(gray^previous);
                bool on=(gray>>j)&1;
                for(int x=0;x<n;++x)v[n+x]=on?sub(v[n+x],twice[j][x]):add(v[n+x],twice[j][x]);
                mask[active[j]]^=n;
            }
            previous=gray;
            ++reach[k+1];
            if(faces(k+1,v)){++passes[k+1];extend(k+1,phase,mask,v);}
        }
        for(int j=0;j<h;++j)mask[active[j]]&=U8(~n);
    }
    void run(int first,int stop) {
        for(int ix=first;ix<stop;++ix){
            const auto& a=left[ix];
            for(const auto& b:right){
                if(a.active+b.active<4)continue;
                std::array<int,128>v{};
                for(int x=0;x<4;++x)v[x]=add(raw[0][x],add(a.val[x],b.val[x]));
                ++reach[2];
                if(!test.okay(v[0],v[1],v[2],v[3]))continue;
                ++passes[2];
                std::array<U8,6>phase,mask;
                std::copy(a.phase.begin(),a.phase.end(),phase.begin());
                std::copy(b.phase.begin(),b.phase.end(),phase.begin()+3);
                std::copy(a.mask.begin(),a.mask.end(),mask.begin());
                std::copy(b.mask.begin(),b.mask.end(),mask.begin()+3);
                extend(2,phase,mask,v);
            }
        }
    }
};

int main(int argc,char**argv){
    if(argc==2 && std::string(argv[1])=="--probe"){
        RankTwo test;
        std::array<int,8>v{};
        while(std::cin>>v[0]){
            for(int j=1;j<8;++j)std::cin>>v[j];
            std::cout<<test.okay(v[0],v[1],v[2],v[3])<<' '<<test.cube(v)<<'\n';
        }
        return 0;
    }
    if(argc!=4)return 2;
    fs::path root=argv[1];
    int first=std::stoi(argv[2]),stop=std::stoi(argv[3]);
    if(first<0||stop>4913||stop<=first)return 2;
    Search s;s.setup(root,first,stop);s.run(first,stop);
    auto outpath=root/("face-counts-"+std::to_string(first)+"-"+std::to_string(stop)+".json");
    std::ofstream out(outpath);
    out<<"{\"first\":"<<first<<",\"stop\":"<<stop<<",\"tested\":[";
    for(int k=2;k<=7;++k)out<<s.reach[k]<<(k==7?"],\"passed\":[":",");
    for(int k=2;k<=7;++k)out<<s.passes[k]<<(k==7?"],\"endpoints\":" : ",");
    out<<s.solutions<<"}\n";
    std::cout<<first<<" "<<stop<<" passes";
    for(int k=2;k<=7;++k)std::cout<<" "<<s.passes[k];
    std::cout<<std::endl;
}
