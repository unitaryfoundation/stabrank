// Enumerate signed Lagrangians across a fixed bipartition by local codes
// and signed symplectic maps between their two nondegenerate quotients.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

using std::array;
using std::vector;
using U64=uint64_t;
int pc(unsigned x) { return __builtin_popcount(x); }

struct Pauli {
    int n, mask, sign;
    explicit Pauli(int n_) : n(n_), mask((1<<n)-1), sign(1<<(2*n)) {}
    int product(int a,int b) const {
        int x=(a>>n)&mask,z=a&mask,y=(b>>n)&mask,w=b&mask;
        int e=pc(x&z)+pc(y&w)-pc((x^y)&(z^w))+2*pc(z&y);
        return e&1?-1:a^b^((e&2)<<(2*n-1));
    }
    int symp(int a,int b) const { return pc((((a>>n)&b)^((b>>n)&a))&mask)&1; }
};

struct LocalCode {
    array<uint16_t,16> stabilizers{};
    array<uint8_t,6> quotient_basis{};
    array<uint8_t,64> representatives{};
};

struct Local {
    Pauli p;
    int level;
    vector<LocalCode> list;
    array<array<int,16>,5> work{};
    Local(int n,int ent):p(n),level(n-ent){walk(0,-1,0);}
    void walk(int k,int previous,int pivots){
        if(k==level){
            LocalCode c;array<bool,256> cover{};array<int,256> linear{};int size=1<<k;
            for(int j=0;j<size;j++){int u=work[k][j];c.stabilizers[j]=u;linear[j]=u&(p.sign-1);cover[linear[j]]=true;}
            int d=0;
            for(int a=1;a<p.sign;a++){
                if(cover[a])continue;
                bool ok=true;for(int j=1;j<(1<<k);j*=2)if(p.symp(a,c.stabilizers[j])){ok=false;break;}
                if(!ok)continue;
                c.quotient_basis[d++]=a;
                for(int j=0;j<size;j++){linear[j+size]=linear[j]^a;cover[linear[j+size]]=true;}
                size*=2;
            }
            if(d!=2*(p.n-level))throw std::runtime_error("local quotient dimension");
            for(int h=1;h<(1<<d);h++)c.representatives[h]=c.representatives[h&(h-1)]^c.quotient_basis[__builtin_ctz(h)];
            list.push_back(c);return;
        }
        for(int bit=previous+1;bit<=2*p.n-(level-k);bit++)for(int u=1<<bit;u<2<<bit;u++){
            if(u&pivots)continue;
            for(int sign:{0,p.sign}){
                int a=u^sign,count=1<<k;bool ok=true;
                for(int j=0;j<count;j++){int v=p.product(a,work[k][j]);if(v<0){ok=false;break;}work[k+1][count+j]=v;}
                if(!ok)continue;std::copy_n(work[k].begin(),count,work[k+1].begin());walk(k+1,bit,pivots|(1<<bit));
            }
        }
    }
};

struct Census {
    Pauli pa,pb,whole;int e,da,db,base;
    vector<uint8_t> flags;vector<vector<int>> pack;
    vector<uint64_t> partial;array<array<int,128>,7> levels{};
    array<int,6> assigned{};const LocalCode* left=nullptr;const LocalCode* right=nullptr;
    U64 compatible_bases=0,total=0;
    Census(int a,int b,int ent,const vector<uint8_t>& f):pa(a),pb(b),whole(a+b),e(ent),da(1<<(a-ent)),db(1<<(b-ent)),base(da*db),flags(f),
        pack(2*pa.sign,vector<int>(2*pb.sign)),partial(2*ent+1){
        for(int i=0;i<2*pa.sign;i++)for(int j=0;j<2*pb.sign;j++){
            int x=((i>>a)&pa.mask)|(((j>>b)&pb.mask)<<a);
            int z=(i&pa.mask)|((j&pb.mask)<<a),s=(i/(pa.sign))^(j/(pb.sign));
            pack[i][j]=(s<<(2*(a+b)))|(x<<(a+b))|z;
        }
    }
    void extend(int k,U64 span){
        ++partial[k];
        if(k==2*e){++total;return;}
        const int a=left->quotient_basis[k], dim=1<<(2*e), size=base<<k;
        for(int h=1;h<dim;h++){
            if((span>>h)&1)continue;
            int b=right->representatives[h];
            bool compatible=true;
            for(int j=0;j<k;j++)if(pa.symp(a,left->quotient_basis[j])!=pb.symp(b,right->representatives[assigned[j]])){compatible=false;break;}
            if(!compatible)continue;
            U64 next=span;
            for(U64 u=span;u;u&=u-1)next|=U64(1)<<(h^__builtin_ctzll(u));
            assigned[k]=h;
            for(int sign:{0,pb.sign}){
                int g=pack[a][b^sign];bool ok=true;
                for(int j=0;j<size;j++){
                    int v=whole.product(g,levels[k][j]);
                    if(v<0)throw std::runtime_error("nonabelian graph of a symplectic map");
                    if(flags[v]){ok=false;break;}levels[k+1][size+j]=v;
                }
                if(!ok)continue;std::copy_n(levels[k].begin(),size,levels[k+1].begin());extend(k+1,next);
            }
        }
    }
    void run(){
        const auto A=Local(pa.n,e),B=Local(pb.n,e);
        for(auto& a:A.list){left=&a;array<bool,512> good{};
            for(int b=0;b<2*pb.sign;b++){
                bool hit=false;for(int j=0;j<da;j++)if(flags[pack[a.stabilizers[j]][b]]){hit=true;break;}good[b]=!hit;
            }
            for(auto& b:B.list){
                bool ok=true;for(int j=1;j<db;j++)if(!good[b.stabilizers[j]]){ok=false;break;}
                if(!ok||!good[0])continue;
                ++compatible_bases;
                if(!e){++total;++partial[0];continue;}
                right=&b;int q=0;
                for(int i=0;i<da;i++)for(int j=0;j<db;j++)levels[0][q++]=pack[a.stabilizers[i]][b.stabilizers[j]];
                extend(0,1);
            }
        }
        std::cout<<e<<' '<<A.list.size()<<' '<<B.list.size()<<' '<<compatible_bases;
        for(auto x:partial)std::cout<<' '<<x;std::cout<<' '<<total<<'\n';
    }
};

int main(int argc,char**argv){
    if(argc!=5)throw std::runtime_error("left right entanglement-or-minus-one ban-file-or-dash");
    int a=std::stoi(argv[1]),b=std::stoi(argv[2]),first=std::stoi(argv[3]);
    if(a>b||a<1||b>4||a>3)throw std::runtime_error("unsupported side sizes");
    vector<uint8_t> flags(2<<(2*(a+b)));
    if(std::string(argv[4])!="-"){std::ifstream f(argv[4],std::ios::binary);f.read((char*)flags.data(),flags.size());if(!f||f.peek()!=EOF)throw std::runtime_error("bad ban table");}
    for(int e=0;e<=a;e++)if(first<0||first==e)Census(a,b,e,flags).run();
}
