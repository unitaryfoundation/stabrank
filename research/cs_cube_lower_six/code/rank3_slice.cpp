// Three-qubit exact one-sided sieve for many candidate vectors in one file.
// Reuse the archived Clifford orbit, finite-field arithmetic and projective chart.
// An independent complex spanning subset of at most three phase columns
// retains a nonzero ray minor mod 65537 (squared norm at most 3^3).
// All larger augmented minors vanish identically for a complex span.
// Thus a modular exclusion is valid for any integral target. A modular
// hit or zero target is passed on to the next test; see out/pauli-branch-four.md.
#define main archived_four_qubit_driver
#include "pauli_branches/find_three.cpp"
#undef main

bool has_modular_triple(const std::vector<Row>& rays, const Row& target) {
    int pivot=0;
    while(pivot<8 && target[pivot]==0) ++pivot;
    if(pivot==8) return true;
    std::vector<Row> quotient(rays);
    std::set<Row> directions;
    for(Row& q : quotient) {
        const auto alpha=multiply(q[pivot],inverse[target[pivot]]);
        for(int j=0;j<8;++j) q[j]=diff(q[j],multiply(alpha,target[j]));
        int d=0;
        while(d<8 && q[d]==0) ++d;
        if(d==8) return true;
        const auto scale=inverse[q[d]];
        for(int j=0;j<8;++j) q[j]=multiply(q[j],scale);
        if(!directions.insert(q).second) return true;
    }
    const auto p=sample_affine(quotient);
    constexpr int bits=12;
    constexpr int size=1<<bits;
    std::array<uint64_t,size> key_table{};
    std::array<int,size> stamp,head;
    stamp.fill(-1);
    std::vector<int> next(rays.size());
    for(int a=0;a<static_cast<int>(rays.size());++a) {
        for(int b=a+1;b<static_cast<int>(rays.size());++b) {
            const auto x=diff(p[b][0],p[a][0]),y=diff(p[b][1],p[a][1]),z=diff(p[b][2],p[a][2]);
            uint64_t key;
            if(x) key=(uint64_t(multiply(y,inverse[x]))<<17)|multiply(z,inverse[x]);
            else if(y) key=(UINT64_C(1)<<34)|multiply(z,inverse[y]);
            else {check(z!=0);key=UINT64_C(2)<<34;}
            uint32_t slot=(key*UINT64_C(11400714819323198485))>>(64-bits);
            while(stamp[slot]==a && key!=key_table[slot]) slot=(slot+1)&(size-1);
            if(stamp[slot]==a) {
                for(int c=head[slot];c!=-1;c=next[c]) {
                    std::array<Row,4> m={rays[a],rays[b],rays[c],target};
                    if(rank_rows(m,3)==3 && rank_rows(m,4)==3) return true;
                }
                next[b]=head[slot];
            } else {
                stamp[slot]=a;
                key_table[slot]=key;
                next[b]=-1;
            }
            head[slot]=b;
        }
    }
    return false;
}

int main() {
    inverse.resize(prime);
    inverse[1]=1;
    for(uint32_t j=2;j<prime;++j)inverse[j]=prime-multiply(prime/j,inverse[prime%j]);
    const auto rays=clifford_orbit(3);
    check(rays.size()==1080);
    const auto entries=embed(rays,8);
    size_t total;
    check(bool(std::cin>>total));
    for(size_t i=0;i<total;++i) {
        Row t{};
        for(int j=0;j<8;++j) {
            int64_t re,im;
            check(bool(std::cin>>re>>im));
            int64_t v=((re%prime)+(im%prime)*256)%int64_t(prime);
            t[j]=v<0?v+prime:v;
        }
        std::cout<<(has_modular_triple(entries,t)?1:0)<<'\n';
    }
    return 0;
}
