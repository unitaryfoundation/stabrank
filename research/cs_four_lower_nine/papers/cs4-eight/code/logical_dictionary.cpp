// Count canonical stabilizer rays whose signed group avoids every banned label.
// Coordinates are (sign << 2n) | (x << n) | z; Y = i X Z.
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

int pop(int x) {return __builtin_popcount(static_cast<unsigned>(x));}
struct Count {
    int n,k,sign,mask;
    std::vector<uint8_t> ban;
    std::ofstream log;
    std::set<int> finished;
    std::array<int,8> pivot{}, nonpivot{}, basis{}, column{}, generator{};
    std::array<int,128> group{};
    uint64_t hits=0,nodes=0;
    std::vector<int> witness;
    std::vector<int16_t> score_table;
    std::vector<std::array<int,8>> high;
    int maximum=0,cut=0;
    int unit=0,first,last;

    Count(int qubits,int dim,const std::string& bans,const std::string& out,int lo,int hi,
          const std::string& scores,int threshold):
       n(qubits),k(dim),sign(1<<(2*n)),mask((1<<n)-1),ban(2*sign),first(lo),last(hi) {
        if(bans!="-") {
            std::ifstream in(bans,std::ios::binary);
            if(!in.read(reinterpret_cast<char*>(ban.data()),ban.size()) || in.peek()!=EOF)
                throw std::runtime_error("wrong forbidden table length");
        }
        if(!scores.empty()) {
            cut=threshold; score_table.resize(2*sign);
            std::ifstream in(scores,std::ios::binary);
            if(!in.read(reinterpret_cast<char*>(score_table.data()),2*score_table.size()) || in.peek()!=EOF)
                throw std::runtime_error("wrong score table length");
        }
        std::ifstream previous(out);
        for(std::string row;std::getline(previous,row);) {
            int u;
            if(row.empty() || row.back()!='}' || sscanf(row.c_str(),"{\"unit\":%d",&u)!=1 || !finished.insert(u).second)
                throw std::runtime_error("invalid checkpoint");
        }
        log.open(out,std::ios::app);
        if(!log) throw std::runtime_error("cannot open checkpoint");
    }
    int times(int a,int b) const {
        int x=(a>>n)&mask,z=a&mask,y=(b>>n)&mask,w=b&mask;
        int phase=pop(x&z)+pop(y&w)+2*pop(z&y)-pop((x^y)&(z^w));
        return (a^b)^(((phase>>1)&1)*sign);
    }
    bool add(int size,int g) {
        for(int j=0;j<size;j++) {
            int v=times(g,group[j]);
            if(ban[v]) return false;
            group[size+j]=v;
        }
        return true;
    }
    void rows(int i,int preseed,int signs) {
        ++nodes;
        if(i==k) {
            ++hits;
            if(witness.empty()) witness.assign(generator.begin(),generator.begin()+n);
            if(!score_table.empty()) {
                int score=0;
                for(int j=0;j<(1<<n);j++) score+=score_table[group[j]];
                if(score<0) throw std::runtime_error("negative overlap score");
                maximum=std::max(maximum,score);
                if(score>=cut) {
                    std::array<int,8> v{};
                    v[0]=score;
                    std::copy_n(generator.begin(),n,v.begin()+1);
                    high.push_back(v);
                }
            }
            return;
        }
        int known=0;
        for(int j=0;j<i;j++) if(column[j]&(1<<pivot[i])) known|=1<<pivot[j];
        int size=1<<(n-k+i),options=1<<(k-i+1);
        int beg=(i==0 && preseed>=0)?preseed:0;
        int end=(i==0 && preseed>=0)?preseed+1:options;
        for(int bits=beg;bits<end;bits++) {
            int z=known;
            for(int j=i;j<k;j++) if(bits&(1<<(j-i))) z|=1<<pivot[j];
            int g=(basis[i]<<n)|z|((bits>>(k-i))*sign);
            if(!add(size,g)) continue;
            column[i]=z; generator[n-k+i]=g;
            rows(i+1,preseed,signs);
        }
    }
    void coset(int signs,int preseed) {
        group[0]=0;
        for(int j=0;j<n-k;j++) {
            int g=1<<nonpivot[j];
            for(int a=0;a<k;a++) if(basis[a]&(1<<nonpivot[j])) g|=1<<pivot[a];
            if(signs&(1<<j)) g|=sign;
            if(!add(1<<j,g)) return;
            generator[j]=g;
        }
        rows(0,preseed,signs);
    }
    void run_unit(int preseed) {
        int u=unit++;
        if(u<first || (last>=0 && u>=last) || finished.count(u)) return;
        hits=nodes=0;maximum=0;witness.clear();high.clear();
        for(int a=0;a<(1<<(n-k));a++) coset(a,preseed);
        log<<"{\"unit\":"<<u<<",\"k\":"<<k<<",\"hits\":"<<hits<<",\"nodes\":"<<nodes<<",\"first_generators\":[";
        for(size_t j=0;j<witness.size();j++) log<<(j?",":"")<<witness[j];
        log<<"]";
        if(!score_table.empty()) {
            log<<",\"maximum\":"<<maximum<<",\"high\":[";
            for(size_t t=0;t<high.size();t++) {
                log<<(t?",[":"[");
                for(int j=0;j<=n;j++) log<<(j?",":"")<<high[t][j];
                log<<"]";
            }
            log<<"]";
        }
        log<<"}"<<std::endl;
    }
    void run() {
        for(int piv=0;piv<=mask;piv++) if(pop(piv)==k) {
            int d=0,e=0;
            for(int j=0;j<n;j++) {
                if(piv&(1<<j)) pivot[d++]=j;
                else nonpivot[e++]=j;
            }
            std::vector<std::pair<int,int>> free;
            for(int i=0;i<k;i++) for(int j=0;j<n-k;j++)
                if(nonpivot[j]>pivot[i]) free.emplace_back(i,nonpivot[j]);
            for(int pat=0;pat<(1<<free.size());pat++) {
                for(int i=0;i<k;i++) basis[i]=1<<pivot[i];
                for(size_t j=0;j<free.size();j++) if(pat&(1<<j)) basis[free[j].first]|=1<<free[j].second;
                if(k==n) for(int f=0;f<(1<<(k+1));f++) run_unit(f);
                else run_unit(-1);
            }
        }
        std::cout<<n<<" "<<k<<" units "<<unit<<" requested from "<<first<<" to "<<last<<"\n";
    }
};
int main(int argc,char** argv) {
    if(argc!=7 && argc!=9) throw std::runtime_error("n support-dimension forbidden-binary-or-dash checkpoint first-unit last-exclusive-or-minus-one [scores threshold]");
    int n=std::stoi(argv[1]),k=std::stoi(argv[2]);
    if(n<1 || n>7 || k<0 || k>n) throw std::runtime_error("unsupported dimensions");
    Count(n,k,argv[3],argv[4],std::stoi(argv[5]),std::stoi(argv[6]),argc==9?argv[7]:"",argc==9?std::stoi(argv[8]):0).run();
}
