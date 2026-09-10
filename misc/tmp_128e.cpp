// tmp_128e: distribution analysis. For selected drange values, run the exact
// bench block structure (9 rounds x 20 iters) and print the per-round per-iter
// times (ms, 4 decimals) to see if the "slow" values cluster at exact ms
// boundaries (1.0000, 1.2000, ...) = clock/measurement quantization, or are
// continuous (real slowness).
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
int main(int argc,char**argv){
    const int sadws=15,wsh=sadws/2,W=640,H=480,npts=1000; unsigned seed=987654321u;
    cv::Mat left,right; makePair(W,H,seed,left,right);
    std::vector<cv::KeyPoint> kpts; kpts.reserve(npts); Rng kr(seed^0xA5A5A5A5u);
    for(int i=0;i<npts;i++) kpts.push_back(cv::KeyPoint((float)kr.range(wsh+1,W-1-wsh),(float)kr.range(wsh+1,H-1-wsh),0.0f));
    std::vector<int> Ds; if(argc>1) Ds={128,144}; else Ds={112,128,144,192};
    for(int ndisp : Ds){
        const int dmax=(ndisp>>4)<<4;
        std::vector<int> mrow(npts),istart(npts);
        std::vector<unsigned int> s32(dmax); std::vector<unsigned short> s16(dmax);
        for(int i=0;i<npts;i++){int x=(int)kpts[i].pt.x;int dr=(x-wsh)>>4<<4; if(dr>dmax)dr=dmax; mrow[i]=(int)kpts[i].pt.y; istart[i]=x-dr+1;}
        // warmup
        for(int i=0;i<100;i++) for(int k=0;k<npts;k++){int dr=(int)kpts[k].pt.x; dr=(dr-wsh)>>4<<4; if(dr>dmax)dr=dmax; if(dr==0)continue; memset(s32.data(),0,dr*4u);
            SparseStereoBM::computeSADvector_AVX512(left,right,mrow[k],istart[k],(int)kpts[k].pt.x,(int)kpts[k].pt.x,sadws,s32.data(),s16.data());}
        printf("== drange ndisp=%d ==\n",ndisp);
        for(int rr=0;rr<9;rr++){
            auto a=Clock::now();
            for(int i=0;i<20;i++) for(int k=0;k<npts;k++){
                int x=(int)kpts[k].pt.x; int dr=(x-wsh)>>4<<4; if(dr>dmax)dr=dmax; if(dr==0)continue;
                memset(s32.data(),0,dr*4u);
                SparseStereoBM::computeSADvector_AVX512(left,right,mrow[k],istart[k],x,x,sadws,s32.data(),s16.data());
            }
            auto b=Clock::now();
            double ms=std::chrono::duration<double,std::milli>(b-a).count()/20.0;
            printf("round %d: %10.4f ms\n", rr, ms);
        }
    }
    return 0;
}
