// Independent check of every adjacency. Try all 4*32*32 Pauli matrices,
// with a linear hash modulo 2^64 to skip impossible comparisons.
// Every hit is checked against the original Gaussian integer arrays.
#include <cstdint>
struct Finger {
    uint64_t r,i;
    Finger operator+(Finger a)const{return {r+a.r,i+a.i};}
    Finger operator-(Finger a)const{return {r-a.r,i-a.i};}
};
struct Audit {
    static constexpr int mask=(1<<21)-1;
    array<Finger,64> coeff;
    vector<int> head,next;
    vector<uint64_t> values;
    Audit():head(mask+1,-1){
        uint64_t u=111113;
        auto rand64=[&](){
            u^=u<<13;u^=u>>7;u^=u<<17;
            return u;
        };
        for(auto &f:coeff)f={rand64(),rand64()};
        for(int k=0;k<int(terms.size());k++){
            uint64_t h=0;
            for(int j=0;j<64;j++)h+=2*dot(coeff[j],terms[k][j]).r;
            values.push_back(h);
            int b=bucket(h);
            next.push_back(head[b]);
            head[b]=k;
        }
    }
    static int bucket(uint64_t h){return ((h^(h>>32))*0x9e3779b97f4a7c15ULL)>>43;}
    static Finger dot(Finger f,Z z){
        return {f.r*z.real()+f.i*z.imag(),f.i*z.real()-f.r*z.imag()};
    }
    void verify(const Term&v,const Choices&e)const{
        uint64_t hv=0;
        for(int j=0;j<64;j++)hv+=dot(coeff[j],v[j]).r;
        vector<int> seen;
        int anchor=-1;
        auto test=[&](uint64_t h,int x,int z,Z unit){
            for(int k=head[bucket(h)];k!=-1;k=next[k]){
                if(values[k]!=h||find(seen.begin(),seen.end(),k)!=seen.end())continue;
                bool ok=true;
                for(int j=0;j<64;j++){
                    Z t=v[j]+(__builtin_parity(j&z)?-unit:unit)*v[j^x];
                    if(t!=2*terms[k][j]){ok=false;break;}
                }
                if(ok){
                    seen.push_back(k);
                    if(unit==Z(0))anchor=k;
                }
            }
        };
        test(hv,0,0,0);
        for(int x=0;x<32;x++){
            Finger a[32];
            for(int j=0;j<32;j++)a[j]=dot(coeff[j],v[j^x])+dot(coeff[j+32],v[32+(j^x)]);
            for(int d=1;d<32;d*=2)for(int l=0;l<32;l+=2*d)for(int j=l;j<l+d;j++){
                auto u=a[j],w=a[j+d];
                a[j]=u+w;a[j+d]=u-w;
            }
            for(int z=0;z<32;z++){
                test(hv+a[z].r,x,z,1);test(hv-a[z].r,x,z,-1);
                test(hv+a[z].i,x,z,I);test(hv-a[z].i,x,z,-I);
            }
        }
        sort(seen.begin(),seen.end());
        assert(seen==e.ids && anchor==e.anchor);
    }
};
