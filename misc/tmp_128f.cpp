// tmp_128f: cfg-d-like sweep (3 kernels, 12 ndisp blocks) with
//  - a 1ms-resolution freq trace thread, and
//  - per-round per-iter times printed for the AVX512 kernel of each block.
#include <opencv2/opencv.hpp>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>
#include <thread>
#include <vector>
#include "SparseStereoBM.h"
using namespace mycv;
using Clock = std::chrono::steady_clock;
struct Rng { unsigned s; explicit Rng(unsigned seed):s(seed){}
             unsigned next(){s=s*1103515245u+12345u;return s;}
             int range(int lo,int hi){return lo+(int)((next()>>16)%(unsigned)(hi-lo+1));} };
static double freqMHz(){ std::ifstream f("/sys/devices/system/cpu0/cpufreq/scaling_cur_freq"); int k=0; if(f>>k) return k/1000.0; return -1; }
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
static void sadOf(const cv::Mat&l,const cv::Mat&r,const KP&k,int sadws,unsigned int*s32,unsigned short*s16,int which){
    if(which==0)SparseStereoBM::computeSADvector(l,r,k.mrow,k.i_start,k.i_end,k.i_feat,sadws,s32,s16);
    else if(which==1)SparseStereoBM::computeSADvector_AVX2(l,r,k.mrow,k.i_start,k.i_end,k.i_feat,sadws,s32,s16);
    else SparseStereoBM::computeSADvector_AVX512(l,r,k.mrow,k.i_start,k.i_end,k.i_feat,sadws,s32,s16);
}
int main(int argc,char**argv){
    const int sadws=15,wsh=sadws/2,W=640,H=480,npts=1000; unsigned seed=987654321u;
    cv::Mat left,right; makePair(W,H,seed,left,right);
    std::vector<cv::KeyPoint> kpts; kpts.reserve(npts); Rng kr(seed^0xA5A5A5A5u);
    for(int i=0;i<npts;i++) kpts.push_back(cv::KeyPoint((float)kr.range(wsh+1,W-1-wsh),(float)kr.range(wsh+1,H-1-wsh),0.0f));

    // 1ms freq trace
    std::atomic<bool> run{true};
    std::vector<std::pair<long,double>> trace; std::mutex tm;
    auto T0=Clock::now();
    std::thread freqs([&]{ while(run.load()){
        double t=std::chrono::duration<double,std::micro>(Clock::now()-T0).count();
        { std::lock_guard<std::mutex> lk(tm); trace.push_back({(long)t,freqMHz()}); }
        std::this_thread::sleep_for(std::chrono::milliseconds(1)); } });

    for(int ndisp=64; ndisp<=240; ndisp+=16){
        std::vector<KP> kp; buildKP(kpts,ndisp,wsh,kp);
        int dmax2=1; for(const KP&k:kp)dmax2=std::max(dmax2,k.drange);
        std::vector<unsigned int> s32(dmax2); std::vector<unsigned short> s16(dmax2);
        auto timeOne=[&](int which)->std::vector<double>{
            std::vector<double> ms; ms.reserve(9);
            for(int rr=0;rr<9;rr++){
                auto a=Clock::now();
                for(int i=0;i<20;i++) for(const KP&k:kp){if(k.drange==0)continue;memset(s32.data(),0,k.drange*4u);
                    sadOf(left,right,k,sadws,s32.data(),s16.data(),which);}
                auto b=Clock::now();
                ms.push_back(std::chrono::duration<double,std::milli>(b-a).count()/20.0);
            }
            return ms;
        };
        auto ms0=timeOne(0); auto ms1=timeOne(1);
        long t0=std::chrono::duration<double,std::micro>(Clock::now()-T0).count();
        auto ms2=timeOne(2);
        long t1=std::chrono::duration<double,std::micro>(Clock::now()-T0).count();
        std::vector<double> r2;
        { std::lock_guard<std::mutex> lk(tm);
          for(auto&[t,f]:trace) if(t>=t0&&t<=t1) r2.push_back(f); }
        double fmin=1e9,fmax=-1e9; for(double f:r2){fmin=std::min(fmin,f);fmax=std::max(fmax,f);}
        std::string rd; char buf[40];
        for(double v:ms2){snprintf(buf,40,"%8.4f ",v);rd+=buf;}
        printf("ndisp=%3d  AVX512 rounds[ms]: %s  med=%.4f  freq@block: %.0f..%.0f (n=%zu)\n",
               ndisp,rd.c_str(),ms2[4],fmin,fmax,r2.size());
    }
    run.store(false); freqs.join();
    // dump full 1ms trace to file for offline inspection
    std::ofstream o("/tmp/trace_128f.txt");
    { std::lock_guard<std::mutex> lk(tm);
      for(auto&[t,f]:trace) o<<t<<'\t'<<f<<'\n'; }
    printf("trace written: /tmp/trace_128f.txt (%zu samples)\n", trace.size());
    return 0;
}
