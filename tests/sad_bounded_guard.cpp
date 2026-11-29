// Standalone Linux/x86 test, compile and run only with confirmed AVX512
// F/BW/VL and AVX2 support. Keep assertions enabled. No OpenCV needed.
#include "../src/SadBounded512.h"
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
    unsigned char* base; unsigned char* p; size_t step,bytes; int width,height;
    Rows(int w,int h):width(w),height(h) {
        size_t page=sysconf(_SC_PAGESIZE); step=2*page; bytes=step*h;
        base=(unsigned char*)mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
        if(base==MAP_FAILED) abort();
        for(int y=0;y<h;y++) if(mprotect(base+y*step+page,page,PROT_NONE)) abort();
        p=base+page-w;
    }
    ~Rows(){munmap(base,bytes);}
};
int main() {
    using namespace mycv::detail;
    std::mt19937 rng(42); int cases=0;
    for(int ws=1;ws<=31;ws+=2) for(int count:{16,32,64,128}) for(int spare:{5,11}) for(int pattern:{0,1,2,3}) {
        Rows f(ws,ws),r(ws+count-1+spare,ws);
        std::vector<unsigned> exp(count),out(count+2,0xdeadbeef),control(count+2,0xdeadbeef);
        for(int y=0;y<ws;y++) {
            for(int x=0;x<f.width;x++) f.p[y*f.step+x]=pattern==0?rng()%63:pattern==1?0:pattern==2?31:62;
            for(int x=0;x<r.width;x++) r.p[y*r.step+x]=pattern==0?rng()%63:pattern==1?62:pattern==2?31:0;
        }
        for(int d=0;d<count;d++) for(int y=0;y<ws;y++) for(int x=0;x<ws;x++)
            exp[d]+=std::abs(int(f.p[y*f.step+x])-int(r.p[y*r.step+x+d]));
        switch(count) {
        case 16: sadBounded512<128>(f.p,f.step,r.p,r.step,ws,out.data()+1); sadTile512<128>(f.p,f.step,r.p,r.step,ws,control.data()+1); break;
        case 32: sadBounded512<256>(f.p,f.step,r.p,r.step,ws,out.data()+1); sadTile512<256>(f.p,f.step,r.p,r.step,ws,control.data()+1); break;
        case 64: sadBounded512<512>(f.p,f.step,r.p,r.step,ws,out.data()+1); sadTile512<512>(f.p,f.step,r.p,r.step,ws,control.data()+1); break;
        case 128: sadBounded128x2(f.p,f.step,r.p,r.step,ws,out.data()+1); sadTile128x2(f.p,f.step,r.p,r.step,ws,control.data()+1); break;
        }
        assert(out.front()==0xdeadbeef&&out.back()==0xdeadbeef&&out==control);
        for(int d=0;d<count;d++) assert(out[d+1]==exp[d]);
        ++cases;
    }
    printf("bounded+generic guard cases: %d\n",cases);
}
