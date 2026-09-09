// tmp_128p: L2 capacity/pressure sweep.
// For fill in {0,192,384,576,768,1024,1280,1536,2048} KB: read fill buffer,
// probe images x2 (probe1 = data from L3/DRAM, probe2 = data now in L2),
// then one 128 block. Also 4 plain probes at start to see probe progression.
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
static double probeImages(const cv::Mat&l,const cv::Mat&r){
    const int W=l.cols,H=l.rows;
    auto a=Clock::now();
    unsigned long acc=0;
    for(int y=0;y<H;y++){const uchar*pl=l.ptr<uchar>(y);const uchar*pr=r.ptr<uchar>(y);
        for(int x=0;x<W;x++) acc+=pl[x]+pr[x];}
    auto b=Clock::now();
    volatile unsigned long sink=acc; (void)sink;
    return std::chrono::duration<double,std::micro>(b-a).count();
}
static double readBuf(const std::vector<uchar>& buf){
    auto a=Clock::now();
    unsigned long acc=0;
    for(size_t i=0;i<buf.size();i+=8) acc+=buf[i];
    auto b=Clock::now();
    volatile unsigned long sink=acc; (void)sink;
    return std::chrono::duration<double,std::micro>(b-a).count();
}
int main(){
    const int sadws=15,wsh=sadws/2,W=640,H=480,npts=1000; unsigned seed=987654321u;
    cv::Mat left,right; makePair(W,H,seed,left,right);
    std::vector<cv::KeyPoint> kpts; kpts.reserve(npts); Rng kr(seed^0xA5A5A5A5u);
    for(int i=0;i<npts;i++) kpts.push_back(cv::KeyPoint((float)kr.range(wsh+1,W-1-wsh),(float)kr.range(wsh+1,H-1-wsh),0.0f));
    std::vector<KP> kp; buildKP(kpts,128,wsh,kp);
    std::vector<unsigned int> s32(128); std::vector<unsigned short> s16(128);
    std::vector<uchar> fill(2*1024*1024);

    auto runBlock=[&](){
        std::vector<double> ms; ms.reserve(9);
        for(int rr=0;rr<9;rr++){
            auto a=Clock::now();
            for(int i=0;i<20;i++) for(const KP&k:kp){if(k.drange==0)continue;memset(s32.data(),0,k.drange*4u);
                SparseStereoBM::computeSADvector_AVX512(left,right,k.mrow,k.i_start,k.i_end,k.i_feat,sadws,s32.data(),s16.data());}
            auto bq=Clock::now();
            ms.push_back(std::chrono::duration<double,std::milli>(bq-a).count()/20.0);
        }
        std::sort(ms.begin(),ms.end());
        return ms[4];
    };

    printf("PROBE progression (no fill):");
    for(int i=0;i<4;i++) printf(" p%d=%.1f",i,probeImages(left,right));
    printf("\n");
    printf("fillKB p1_us    p2_us    block_ms\n");
    int fillKBs[]={0,192,384,576,768,1024,1280,1536,2048};
    for(int fk:fillKBs){
        size_t n=(size_t)fk*1024;
        double rt = n? readBuf(std::vector<uchar>(fill.begin(),fill.begin()+n)) : 0;
        double p1=probeImages(left,right), p2=probeImages(left,right);
        double bm=runBlock();
        printf("%5d  %7.1f  %7.1f   %.4f\n",fk,p1,p2,bm);
    }
    return 0;
}
