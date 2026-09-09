// tmp_128l: address/alignment probe for the structure effect.
// Prints kp/s32/s16/image addresses + alignment, and per-round times, for
// "base" (precomputed) and "alloc" (per-block realloc) variants.
#include <opencv2/opencv.hpp>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>
#include "SparseStereoBM.h"
using namespace mycv;
using Clock = std::chrono::steady_clock;

struct Rng { unsigned s; explicit Rng(unsigned seed):s(seed){}
             unsigned next(){s=s*1103515245u+12345u;return s;}
             int range(int lo,int hi){return lo+(int)((next()>>16)%(unsigned)(hi-lo+1));} };
static void makePair(int W,int H,unsigned seed,cv::Mat& left,cv::Mat& right){
    left.create(H,W,CV_8UC1); Rng rng(seed);
    for(int y=0;y<H;y++){uchar* p=left.ptr<uchar>(y);for(int x=0;x<W;x++)p[x]=(uchar)(rng.next()>>16);}
    right=left.clone();
    Rng brng(seed^0x5A5A5A5Au);
    for(int b=0;b<40;b++){
        int bw=brng.range(20,90),bh=brng.range(16,60),bx=brng.range(0,W-bw),by=brng.range(0,H-bh);
        int lo=std::max(-48,-bx),hi=std::min(48,W-1-(bx+bw-1)); if(hi<lo)continue;
        int dx=brng.range(lo,hi);
        cv::Mat block=left(cv::Rect(bx,by,bw,bh)).clone(); block.copyTo(right(cv::Rect(bx+dx,by,bw,bh)));
    }
}
struct KP{int mrow,i_start,i_end,i_feat,drange;};
static void buildKP(const std::vector<cv::KeyPoint>& kpts,int ndisp,int wsh,std::vector<KP>& kp){
    const int dmax=(ndisp>>4)<<4; kp.resize(kpts.size());
    for(size_t i=0;i<kp.size();i++){int x=(int)kpts[i].pt.x;int drange=(x-wsh)>>4<<4;if(drange>dmax)drange=dmax;kp[i]=KP{(int)kpts[i].pt.y,x-drange+1,x,x,drange};}
}
static void printAddrs(const char*tag,const void*kp,const void*s32,const void*s16,const cv::Mat&l,const cv::Mat&r){
    printf("%s kp=%p s32=%p s16=%p left=%p right=%p\n",tag,
        (void*)kp,(void*)s32,(void*)s16,l.ptr<uchar>(0),r.ptr<uchar>(0));
}
int main(int argc,char**argv){
    const char* var = argc>1?argv[1]:"base";
    const int sadws=15,wsh=sadws/2,W=640,H=480,npts=1000; unsigned seed=987654321u;
    cv::Mat left,right; makePair(W,H,seed,left,right);
    std::vector<cv::KeyPoint> kpts; kpts.reserve(npts); Rng kr(seed^0xA5A5A5A5u);
    for(int i=0;i<npts;i++) kpts.push_back(cv::KeyPoint((float)kr.range(wsh+1,W-1-wsh),(float)kr.range(wsh+1,H-1-wsh),0.0f));
    std::vector<KP> kpPre; buildKP(kpts,128,wsh,kpPre);
    std::vector<unsigned int> s32Pre(128); std::vector<unsigned short> s16Pre(128);

    int nblocks = argc>2?atoi(argv[2]):6;
    for(int b=0;b<nblocks;b++){
        std::vector<KP> kp; std::vector<unsigned int> s32; std::vector<unsigned short> s16;
        if(!strcmp(var,"alloc")){ buildKP(kpts,128,wsh,kp); s32.resize(128); s16.resize(128); }
        else { kp=kpPre; s32=s32Pre; s16=s16Pre; }
        if(b<3) printAddrs(var,kp.data(),s32.data(),s16.data(),left,right);
        std::vector<double> ms; ms.reserve(9);
        for(int rr=0;rr<9;rr++){
            auto a=Clock::now();
            for(int i=0;i<20;i++) for(const KP&k:kp){if(k.drange==0)continue;memset(s32.data(),0,k.drange*4u);
                SparseStereoBM::computeSADvector_AVX512(left,right,k.mrow,k.i_start,k.i_end,k.i_feat,sadws,s32.data(),s16.data());}
            auto bq=Clock::now();
            ms.push_back(std::chrono::duration<double,std::milli>(bq-a).count()/20.0);
        }
        printf("%s blk%02d: ",var,b);
        for(double v:ms) printf("%.4f ",v);
        printf("\n");
    }
    return 0;
}
