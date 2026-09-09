// tmp_128h: isolate the trigger of the 1.2ms "slow state" at drange=128.
// One process, three phases, no background threads:
//   A: 30 back-to-back 128 blocks (NO warmup at all - cold process start)
//   B: 100-pass warmup, then 30 back-to-back 128 blocks
//   C: 100-pass warmup, then 30 alternating 128/144 blocks
// Each block = 9 rounds x 20 iters, per-round ms printed. Epoch wall time +
// process-elapsed ms printed per block so slow blocks can be correlated
// with absolute time across runs.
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
static double runBlock(const cv::Mat& left,const cv::Mat& right,const std::vector<KP>& kp,
                       std::vector<unsigned int>& s32,std::vector<unsigned short>& s16,
                       int phase,char tag,int bno,Clock::time_point t_start){
    std::vector<double> r;
    for(int rr=0;rr<9;rr++){
        auto a=Clock::now();
        for(int i=0;i<20;i++) for(const KP&k:kp){
            if(k.drange==0)continue; memset(s32.data(),0,k.drange*4u);
            SparseStereoBM::computeSADvector_AVX512(left,right,k.mrow,k.i_start,k.i_end,k.i_feat,15,s32.data(),s16.data());
        }
        auto b=Clock::now();
        r.push_back(std::chrono::duration<double,std::milli>(b-a).count()/20.0);
    }
    auto now=std::chrono::system_clock::now();
    double epoch=std::chrono::duration<double>(now.time_since_epoch()).count();
    auto el=(Clock::now()-t_start);
    double elm=std::chrono::duration<double,std::milli>(el).count();
    printf("P%c b%02d %c epoch=%.6f el=%.1fms :",phase,bno,tag,epoch,elm);
    for(double v:r) printf(" %.4f",v);
    printf("\n");
    return elm;
}
static void warmup(const cv::Mat& left,const cv::Mat& right,const std::vector<KP>& kp,
                   std::vector<unsigned int>& s32,std::vector<unsigned short>& s16,int passes){
    for(int i=0;i<passes;i++) for(const KP&k:kp){
        if(k.drange==0)continue; memset(s32.data(),0,k.drange*4u);
        SparseStereoBM::computeSADvector_AVX512(left,right,k.mrow,k.i_start,k.i_end,k.i_feat,15,s32.data(),s16.data());
    }
}
int main(){
    const int sadws=15,wsh=sadws/2,W=640,H=480,npts=1000; unsigned seed=987654321u;
    cv::Mat left,right; makePair(W,H,seed,left,right);
    std::vector<cv::KeyPoint> kpts; kpts.reserve(npts); Rng kr(seed^0xA5A5A5A5u);
    for(int i=0;i<npts;i++) kpts.push_back(cv::KeyPoint((float)kr.range(wsh+1,W-1-wsh),(float)kr.range(wsh+1,H-1-wsh),0.0f));
    std::vector<KP> kp128,kp144; buildKP(kpts,128,wsh,kp128); buildKP(kpts,144,wsh,kp144);
    std::vector<unsigned int> s32(256); std::vector<unsigned short> s16(256);
    Clock::time_point t0=Clock::now();

    printf("== phase A: 30 x 128 blocks, NO warmup ==\n");
    for(int b=0;b<30;b++) runBlock(left,right,kp128,s32,s16,'A','1',b,t0);

    printf("== phase B: 100-pass warmup, then 30 x 128 blocks ==\n");
    warmup(left,right,kp128,s32,s16,100);
    for(int b=0;b<30;b++) runBlock(left,right,kp128,s32,s16,'B','1',b,t0);

    printf("== phase C: 100-pass warmup, then 30 alternating 128/144 blocks ==\n");
    warmup(left,right,kp128,s32,s16,100);
    for(int b=0;b<30;b++) runBlock(left,right,(b&1)?kp144:kp128,s32,s16,'C',(b&1)?'4':'1',b,t0);
    return 0;
}
