// tmp_128i: run the cfg-c-like sweep (12 ndisp blocks, AVX512 only, no
// sampler) many times in one process with controlled delays between reps,
// printing epoch wall time for every block. Purpose: map which block the
// "slow window" hits as a function of absolute start time, to find the
// period of the triggering host event.
// usage: tmp_128i [reps] [delay_ms]
#include <opencv2/opencv.hpp>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>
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
int main(int argc,char**argv){
    int reps = argc>1?atoi(argv[1]):20;
    int delay_ms = argc>2?atoi(argv[2]):30000;
    const int sadws=15,wsh=sadws/2,W=640,H=480,npts=1000; unsigned seed=987654321u;
    cv::Mat left,right; makePair(W,H,seed,left,right);
    std::vector<cv::KeyPoint> kpts; kpts.reserve(npts); Rng kr(seed^0xA5A5A5A5u);
    for(int i=0;i<npts;i++) kpts.push_back(cv::KeyPoint((float)kr.range(wsh+1,W-1-wsh),(float)kr.range(wsh+1,H-1-wsh),0.0f));

    auto epnow=[](){ return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(); };
    for(int rep=0;rep<reps;rep++){
        double rep_epoch=epnow();
        for(int ndisp=64; ndisp<=240; ndisp+=16){
            std::vector<KP> kp; buildKP(kpts,ndisp,wsh,kp);
            int dmax2=1; for(const KP&k:kp)dmax2=std::max(dmax2,k.drange);
            std::vector<unsigned int> s32(dmax2); std::vector<unsigned short> s16(dmax2);
            double b_epoch=epnow();
            std::vector<double> ms; ms.reserve(9);
            for(int rr=0;rr<9;rr++){
                auto a=Clock::now();
                for(int i=0;i<20;i++) for(const KP&k:kp){if(k.drange==0)continue;memset(s32.data(),0,k.drange*4u);
                    SparseStereoBM::computeSADvector_AVX512(left,right,k.mrow,k.i_start,k.i_end,k.i_feat,sadws,s32.data(),s16.data());}
                auto b=Clock::now();
                ms.push_back(std::chrono::duration<double,std::milli>(b-a).count()/20.0);
            }
            std::sort(ms.begin(),ms.end());
            printf("rep%d ep=%.3f ndisp=%4d med=%.4f all=[",rep,b_epoch,ndisp,ms[4]);
            for(double v:ms) printf("%.3f ",v);
            printf("]\n");
        }
        if(rep<reps-1){
            double d0=epnow();
            while(epnow()-d0 < delay_ms/1000.0) { /* busy-wait to keep cpu0 hot */ }
        }
    }
    return 0;
}
