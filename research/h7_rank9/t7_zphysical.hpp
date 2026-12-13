// Independent physical-coordinate test. Put the two slices back on
// seven-bit strings and compute every Z expectation by Walsh transform.
void physical_check(unsigned first,unsigned second,int m,const Masks&decoded){
    int sums[128]={};
    int p=64|((1<<(m-1))-1);
    for(int x=0;x<32;x++){
        int j=__builtin_parity(x&p);
        if((first>>x)&1)sums[x+64*j+32*j]=1;
        if((second>>x)&1)sums[x+64*j+32*(1-j)]=1;
    }
    for(int d=1;d<128;d*=2)for(int i=0;i<128;i++)if(!(i&d)){
        int a=sums[i],b=sums[i+d];
        sums[i]=a+b;
        sums[i+d]=a-b;
    }
    assert(sums[0]>0);
    for(int z=0;z<128;z++){
        int t=z<64?z:z^p;
        bool pos=(decoded[0]>>t)&1,neg=(decoded[1]>>t)&1;
        assert(sums[z]==sums[0]*(int(pos)-int(neg)));
    }
}
