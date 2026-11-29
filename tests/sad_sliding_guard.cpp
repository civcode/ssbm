// Standalone Linux/x86 guard-page regression. Compile only for an ISA
// confirmed available on the test CPU/OS. Not run by baseline CTest because
// the complete executable is compiled with ISA-specific target flags.
// Keep assertions enabled (-UNDEBUG).
#include "../src/SadAvx2Exact.h"
#ifdef __AVX512F__
#include "../src/SadFixed512.h"
#endif
#include <sys/mman.h>
#include <unistd.h>
#include <vector>
#include <random>
#include <cstdio>
#include <cstdlib>
#include <cassert>
#ifdef NDEBUG
#error guard-page tests require assertions
#endif

struct Rows {
    unsigned char* base; unsigned char* p; size_t step; size_t bytes; int width,height;
    Rows(int w,int h):width(w),height(h) {
        size_t page=sysconf(_SC_PAGESIZE);step=page*2;bytes=step*h;
        base=(unsigned char*)mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
        if(base==MAP_FAILED) std::abort();
        for(int y=0;y<h;y++)if(mprotect(base+y*step+page,page,PROT_NONE))std::abort();
        p=base+page-w;
    }
    ~Rows(){munmap(base,bytes);}
};
int main(){std::mt19937 rng(42);int cases=0;
using namespace mycv::detail;
for(int ws:{1,3,5,7,9,15,17,21,31,33,65,129,255,257})for(int count=1;count<=15;count++)for(int spare:{0,1,4,5,11})for(int pattern:{0,1,2}) {
    Rows f(ws,ws),r(ws+count-1+spare,ws);
    for(int y=0;y<ws;y++){for(int x=0;x<f.width;x++)f.p[y*f.step+x]=pattern==0?rng()%256:pattern==1?0:91;for(int x=0;x<r.width;x++)r.p[y*r.step+x]=pattern==0?rng()%256:pattern==1?255:91;}
    std::vector<unsigned> exp(count),out(count+2,0xdeadbeef);
    for(int d=0;d<count;d++)for(int y=0;y<ws;y++)for(int x=0;x<ws;x++)exp[d]+=std::abs(int(f.p[y*f.step+x])-int(r.p[y*r.step+x+d]));
    auto check=[&](){assert(out.front()==0xdeadbeef&&out.back()==0xdeadbeef);for(int d=0;d<count;d++)if(out[d+1]!=exp[d]){fprintf(stderr,"ws=%d count=%d spare=%d d=%d got=%u expected=%u\n",ws,count,spare,d,out[d+1],exp[d]);abort();}++cases;};
    sadExactPartialAvx2(f.p,f.step,r.p,r.step,ws,count,spare,out.data()+1);check();
#ifdef __AVX512F__
    std::fill(out.begin()+1,out.end()-1,0);sadSlidingPartial512(f.p,f.step,r.p,r.step,ws,count,spare,out.data()+1);check();
#endif
}
printf("partial cases: %d\n",cases);
#ifdef __AVX512F__
cases=0;for(int ws:{1,3,5,7,9,15,17,21,31,33,65,129,255,257})for(int spare:{5,11})for(int pattern:{0,1,2}){
    Rows f(ws,ws),r(ws+127+spare,ws);std::vector<unsigned> exp(128),out(130,0xdeadbeef);
    for(int y=0;y<ws;y++){for(int x=0;x<f.width;x++)f.p[y*f.step+x]=pattern==0?rng()%256:pattern==1?0:91;for(int x=0;x<r.width;x++)r.p[y*r.step+x]=pattern==0?rng()%256:pattern==1?255:91;}
    for(int d=0;d<128;d++)for(int y=0;y<ws;y++)for(int x=0;x<ws;x++)exp[d]+=std::abs(int(f.p[y*f.step+x])-int(r.p[y*r.step+x+d]));
    sadFixed128x2(f.p,f.step,r.p,r.step,ws,out.data()+1);assert(out.front()==0xdeadbeef&&out.back()==0xdeadbeef);for(int d=0;d<128;d++)assert(out[d+1]==exp[d]);++cases;
}printf("wide cases: %d\n",cases);
cases=0;
for(int ws:{15,17,21,31})for(int count:{16,32,64})for(int pattern:{0,1,2}) {
    Rows f(ws,ws),r(ws+count-1+5,ws);std::vector<unsigned> exp(count),out(count+2,0xdeadbeef);
    for(int y=0;y<ws;y++){for(int x=0;x<f.width;x++)f.p[y*f.step+x]=pattern==0?rng()%256:pattern==1?0:91;for(int x=0;x<r.width;x++)r.p[y*r.step+x]=pattern==0?rng()%256:pattern==1?255:91;}
    for(int d=0;d<count;d++)for(int y=0;y<ws;y++)for(int x=0;x<ws;x++)exp[d]+=std::abs(int(f.p[y*f.step+x])-int(r.p[y*r.step+x+d]));
    if(count==16)sadFixed512<128>(f.p,f.step,r.p,r.step,ws,out.data()+1);
    if(count==32)sadFixed512<256>(f.p,f.step,r.p,r.step,ws,out.data()+1);
    if(count==64)sadFixed512<512>(f.p,f.step,r.p,r.step,ws,out.data()+1);
    assert(out.front()==0xdeadbeef&&out.back()==0xdeadbeef);for(int d=0;d<count;d++)assert(out[d+1]==exp[d]);++cases;
}printf("fixed narrow cases: %d\n",cases);
#endif
}
