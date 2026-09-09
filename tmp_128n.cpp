// tmp_128n: cache-residency probe.
// Each block: (1) time a full read of left+right images (614 KB) = residency
// probe, (2) run the 128 block (9x20). Prints per block: probe_us, med_ms,
// cpu0 freq range, cpu16 max, loadavg. If block time tracks probe time, the
// regime is driven by L2 residency of the image data.
#include <opencv2/opencv.hpp>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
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
static double readFreq(int cpu){
    char path[64]; snprintf(path,sizeof path,"/sys/devices/system/cpu/cpu%d/cpufreq/scaling_cur_freq",cpu);
    std::ifstream f(path); int khz=0; if(f>>khz) return khz/1000.0; return -1;
}
int main(int argc,char**argv){
    int seconds = argc>1?atoi(argv[1]):600;
    const int sadws=15,wsh=sadws/2,W=640,H=480,npts=1000; unsigned seed=987654321u;
    cv::Mat left,right; makePair(W,H,seed,left,right);
    std::vector<cv::KeyPoint> kpts; kpts.reserve(npts); Rng kr(seed^0xA5A5A5A5u);
    for(int i=0;i<npts;i++) kpts.push_back(cv::KeyPoint((float)kr.range(wsh+1,W-1-wsh),(float)kr.range(wsh+1,H-1-wsh),0.0f));
    std::vector<KP> kp; buildKP(kpts,128,wsh,kp);
    std::vector<unsigned int> s32(128); std::vector<unsigned short> s16(128);

    auto epnow=[](){ return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(); };
    int blk=0;
    auto t0=Clock::now();
    while(true){
        double el=std::chrono::duration<double,std::milli>(Clock::now()-t0).count();
        if(el>1000.0*seconds) break;
        double b_epoch=epnow();
        double pu=probeImages(left,right);
        std::vector<double> ms; ms.reserve(9);
        for(int rr=0;rr<9;rr++){
            auto a=Clock::now();
            for(int i=0;i<20;i++) for(const KP&k:kp){if(k.drange==0)continue;memset(s32.data(),0,k.drange*4u);
                SparseStereoBM::computeSADvector_AVX512(left,right,k.mrow,k.i_start,k.i_end,k.i_feat,sadws,s32.data(),s16.data());}
            auto bq=Clock::now();
            ms.push_back(std::chrono::duration<double,std::milli>(bq-a).count()/20.0);
        }
        std::sort(ms.begin(),ms.end());
        double f0=readFreq(0), f16=readFreq(16);
        FILE* la=fopen("/proc/loadavg","r"); char lb[64]={0}; if(la){fread(lb,1,63,la);fclose(la);}
        printf("blk%04d ep=%.3f probe=%7.1fus med=%.4f f0=%.0f f16=%.0f la=%s\n",blk,b_epoch,pu,ms[4],f0,f16,lb);
        blk++;
    }
    return 0;
}
