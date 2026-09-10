// tmp_128m: 30-min regime chase. Continuous 128 blocks (precomputed, base
// structure) + sampler thread reading scaling_cur_freq for ALL 32 CPUs every
// 5 ms. Per block: epoch, median ms, cpu0 freq range, how many of the other
// 31 cores were "active" (>2 GHz) during the block, cpu16 max freq.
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
static double readFreq(int cpu){
    char path[64]; snprintf(path,sizeof path,"/sys/devices/system/cpu/cpu%d/cpufreq/scaling_cur_freq",cpu);
    std::ifstream f(path); int khz=0; if(f>>khz) return khz/1000.0; return -1;
}
int main(int argc,char**argv){
    int minutes = argc>1?atoi(argv[1]):30;
    const int sadws=15,wsh=sadws/2,W=640,H=480,npts=1000; unsigned seed=987654321u;
    cv::Mat left,right; makePair(W,H,seed,left,right);
    std::vector<cv::KeyPoint> kpts; kpts.reserve(npts); Rng kr(seed^0xA5A5A5A5u);
    for(int i=0;i<npts;i++) kpts.push_back(cv::KeyPoint((float)kr.range(wsh+1,W-1-wsh),(float)kr.range(wsh+1,H-1-wsh),0.0f));
    std::vector<KP> kp; buildKP(kpts,128,wsh,kp);
    std::vector<unsigned int> s32(128); std::vector<unsigned short> s16(128);

    struct Smp{double t; float f[32];};
    std::vector<Smp> trace; trace.reserve(minutes*60*200); std::mutex tm;
    std::atomic<bool> run{true};
    auto t0g=Clock::now();
    std::thread sam([&]{
        while(run.load()){
            Smp s; s.t=std::chrono::duration<double,std::milli>(Clock::now()-t0g).count();
            for(int c=0;c<32;c++) s.f[c]=(float)readFreq(c);
            { std::lock_guard<std::mutex> lk(tm); trace.push_back(s); }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    });
    auto epnow=[](){ return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(); };
    double end_ms = 1.0*minutes*60*1000.0;
    int blk=0;
    auto t0=Clock::now();
    while(true){
        double el=std::chrono::duration<double,std::milli>(Clock::now()-t0).count();
        if(el>end_ms) break;
        double b_epoch=epnow();
        double bt0=std::chrono::duration<double,std::milli>(Clock::now()-t0g).count();
        std::vector<double> ms; ms.reserve(9);
        for(int rr=0;rr<9;rr++){
            auto a=Clock::now();
            for(int i=0;i<20;i++) for(const KP&k:kp){if(k.drange==0)continue;memset(s32.data(),0,k.drange*4u);
                SparseStereoBM::computeSADvector_AVX512(left,right,k.mrow,k.i_start,k.i_end,k.i_feat,sadws,s32.data(),s16.data());}
            auto bq=Clock::now();
            ms.push_back(std::chrono::duration<double,std::milli>(bq-a).count()/20.0);
        }
        double bt1=std::chrono::duration<double,std::milli>(Clock::now()-t0g).count();
        std::sort(ms.begin(),ms.end());
        double f0min=1e9,f0max=-1e9,f0sum=0; int n=0,act=0,f16max=0;
        { std::lock_guard<std::mutex> lk(tm);
          for(const auto&s:trace){ if(s.t<bt0||s.t>bt1) continue;
              n++; f0sum+=(double)s.f[0]; f0min=std::min(f0min,(double)s.f[0]); f0max=std::max(f0max,(double)s.f[0]);
              f16max=std::max(f16max,(int)s.f[16]);
              for(int c=1;c<32;c++) if(s.f[c]>2000){act++; break;}
          } }
        printf("blk%05d ep=%.3f t=%.0f med=%.4f f0=%5.0f..%5.0f avg=%5.0f n=%3d otherActive=%d f16max=%d\n",
               blk,b_epoch,el,ms[4],f0min,f0max,n?f0sum/n:-1,n,act,f16max);
        blk++;
    }
    run.store(false); sam.join();
    return 0;
}
