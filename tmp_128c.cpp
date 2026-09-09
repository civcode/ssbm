// tmp_128c: two phases to characterize the "slow window" mechanism.
//  phase 1: CONTINUOUS tight SAD loop (no gaps) for N sec; a thread samples
//           scaling_cur_freq every 10ms -> does the frequency oscillate under
//           sustained load (EPP balance mode)?
//  phase 2: timed 1000-keypoint passes (drange=128), one at a time, for N sec;
//           every 50th pass prints (t, ms, freq). Slow passes caused by a
//           frequency/power window will CLUSTER in time (hundreds of ms to
//           seconds), not be uniformly random.
//  Compile: g++ -O2 -std=c++17 -mavx512f -mavx512bw -mavx512vl -mavx2 tmp_128c.cpp \
//              -o tmp_128c $(pkg-config --cflags --libs opencv4) -Iinclude \
//              -Lbuild_avx512 -lSparseStereoBM -ltbb -pthread
//  Run: taskset -c 0 ./tmp_128c 1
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
static double freqMHz(){ std::ifstream f("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq"); int k=0; if(f>>k) return k/1000.0; return -1; }

int main(int argc,char**argv){
    const int sadws=15, wsh=sadws/2, W=640, H=480, npts=1000, ndisp=128;
    unsigned seed=987654321u;
    int N = argc>1?atoi(argv[1]):60;

    // scene (same generator as the bench)
    cv::Mat left,right;
    { left.create(H,W,CV_8UC1); Rng rng(seed);
      for(int y=0;y<H;y++){uchar*p=left.ptr<uchar>(y);for(int x=0;x<W;x++)p[x]=(uchar)(rng.next()>>16);}
      right=left.clone();
      Rng brng(seed^0x5A5A5A5Au);
      for(int b=0;b<40;b++){
        int bw=brng.range(20,90),bh=brng.range(16,60),bx=brng.range(0,W-bw),by=brng.range(0,H-bh);
        int lo=std::max(-48,-bx),hi=std::min(48,W-1-(bx+bw-1)); if(hi<lo)continue;
        int dx=brng.range(lo,hi);
        cv::Mat block=left(cv::Rect(bx,by,bw,bh)).clone(); block.copyTo(right(cv::Rect(bx+dx,by,bw,bh)));
      } }
    std::vector<cv::KeyPoint> kpts; kpts.reserve(npts);
    Rng kr(seed^0xA5A5A5A5u);
    for(int i=0;i<npts;i++) kpts.push_back(cv::KeyPoint((float)kr.range(wsh+1,W-1-wsh),(float)kr.range(wsh+1,H-1-wsh),0.0f));

    // per-keypoint params for ndisp=128
    const int dmax=(ndisp>>4)<<4;
    std::vector<int> mrow(npts),istart(npts);
    std::vector<unsigned int> s32(dmax); std::vector<unsigned short> s16(dmax);
    for(int i=0;i<npts;i++){int x=(int)kpts[i].pt.x;int dr=(x-wsh)>>4<<4; if(dr>dmax)dr=dmax;
      mrow[i]=(int)kpts[i].pt.y; istart[i]=x-dr+1;}

    std::atomic<bool> run{true};
    std::thread freqs([&]{ while(run.load()){ // freq sampler, 10ms
        volatile double f=freqMHz(); std::this_thread::sleep_for(std::chrono::milliseconds(10)); } });
    // (kept for sampling cadence; we read freq directly below instead)

    auto t0=Clock::now();
    if(argc<3 || atoi(argv[2])!=2){
        // ---- PHASE 1: continuous tight loop ----
        printf("PHASE 1: continuous single-keypoint SAD loop (drange=%d); iters + freq every 100ms\n",dmax);
        printf("t[ms]  iters/100ms  freq\n");
        volatile unsigned long x=0;
        int i=0; auto last=t0; unsigned long n0=0;
        while(std::chrono::duration<double,std::milli>(Clock::now()-t0).count()<N*1000){
            memset(s32.data(),0,dmax*4u);
            for(int k=0;k<50;k++){
                SparseStereoBM::computeSADvector_AVX512(left,right,mrow[i%npts],istart[i%npts],(int)kpts[i%npts].pt.x,(int)kpts[i%npts].pt.x,sadws,s32.data(),s16.data());
                i++;
            }
            auto now=Clock::now();
            unsigned long n1=i;
            if(std::chrono::duration<double,std::milli>(now-last).count()>=100){
                printf("%7.0f %11lu %7.0f\n", std::chrono::duration<double,std::milli>(now-t0).count(), n1-n0, freqMHz());
                last=now; n0=n1;
            }
        }
        (void)x;
        run.store(false); freqs.join();
    } else {
        // ---- PHASE 2: timed 1000-kp passes ----
        printf("PHASE 2: timed 1000-keypoint passes (drange=%d), print every 50th pass\n",dmax);
        printf("t[ms]  pass[ms]  freq  slow?\n");
        double minv=1e9,maxv=0; size_t slow=0,fast=0;
        std::vector<double> all;
                int i=0;
        while(std::chrono::duration<double,std::milli>(Clock::now()-t0).count()<N*1000){
            auto a=Clock::now();
            // real timed pass: all 1000 keypoints, each with its own drange
            for(int k=0;k<npts;k++){
                int x=(int)kpts[k].pt.x; int dr=(x-wsh)>>4<<4; if(dr>dmax)dr=dmax;
                if(dr==0)continue;
                memset(s32.data(),0,dr*4u);
                SparseStereoBM::computeSADvector_AVX512(left,right,mrow[k],istart[k],x,x,sadws,s32.data(),s16.data());
            }
            auto b=Clock::now();
            double ms=std::chrono::duration<double,std::milli>(b-a).count();
            all.push_back(ms);
            minv=std::min(minv,ms); maxv=std::max(maxv,ms);
            i++;
            if(i%50==0){ printf("%7.0f  %8.4f  %7.0f  %s\n",
                std::chrono::duration<double,std::milli>(b-t0).count(), ms, freqMHz(),
                ms>1.2?" SLOW":""); fflush(stdout); }
        }
        run.store(false); freqs.join();
        std::sort(all.begin(),all.end());
        double q25=all[all.size()/4], q50=all[all.size()/2], q75=all[3*all.size()/4];
        printf("\nsummary: n=%zu  min=%.4f q25=%.4f q50=%.4f q75=%.4f max=%.4f\n",
               all.size(),minv,q25,q50,q75,maxv);
        for(double v:all){ if(v>1.2) slow++; else if(v<0.85) fast++; }
        printf("passes >1.2ms: %zu   passes <0.85ms: %zu\n",slow,fast);
    }
    return 0;
}
