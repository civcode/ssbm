// tmp_128k: long-run regime watcher.
// Repeats the "base" 128 block (precomputed kp, 9 rounds x 20 iters, AVX512)
// for several minutes. A sampler thread reads cpu0 scaling_cur_freq (CORRECT
// path) + /proc/stat every 2 ms. Per block we print: epoch, median ms,
// freq min/avg/max, number of sub-4000MHz samples, cpu0/cpu16 busy% over the
// block, and /proc/loadavg. Purpose: determine whether the slow regime
// (1.21-1.27 ms) coincides with any frequency drop or busy-sibling activity.
#include <opencv2/opencv.hpp>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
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
static long cpuBusyJiffies(int cpu){ // busy jiffies (user+nice+sys+iowait+irq+softirq) for given cpu
    std::ifstream f("/proc/stat");
    std::string line;
    std::string want="cpu"+std::to_string(cpu);
    while(std::getline(f,line)){
        if(line.compare(0,want.size(),want)!=0) continue;
        auto fields=[&]{std::vector<unsigned long long> v; std::istringstream iss(line);
            std::string name; unsigned long long x; iss>>name;
            while(iss>>x) v.push_back(x); return v;};
        auto v=fields();
        if(v.size()<6) return -1;
        return (long)(v[0]+v[1]+v[2]+v[3]+v[4]+v[5]);
    }
    return -1;
}
int main(int argc,char**argv){
    int minutes = argc>1?atoi(argv[1]):4;
    const int sadws=15,wsh=sadws/2,W=640,H=480,npts=1000; unsigned seed=987654321u;
    cv::Mat left,right; makePair(W,H,seed,left,right);
    std::vector<cv::KeyPoint> kpts; kpts.reserve(npts); Rng kr(seed^0xA5A5A5A5u);
    for(int i=0;i<npts;i++) kpts.push_back(cv::KeyPoint((float)kr.range(wsh+1,W-1-wsh),(float)kr.range(wsh+1,H-1-wsh),0.0f));
    std::vector<KP> kp; buildKP(kpts,128,wsh,kp);
    std::vector<unsigned int> s32(128); std::vector<unsigned short> s16(128);

    std::atomic<bool> run{true};
    struct Smp{double t; double freq; long c0,c16;};
    std::vector<Smp> trace; std::mutex tm;
    auto t0g=Clock::now();
    std::thread sam([&]{
        while(run.load()){
            auto now=Clock::now();
            double t=std::chrono::duration<double,std::milli>(now-t0g).count();
            double fr=-1; { std::ifstream f("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq"); int khz=0; if(f>>khz) fr=khz/1000.0; }
            long c0=cpuBusyJiffies(0), c16=cpuBusyJiffies(16);
            { std::lock_guard<std::mutex> lk(tm); trace.push_back({t,fr,c0,c16}); }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
    });

    auto epnow=[](){ return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(); };
    double end_at = 1.0*minutes*60.0; // seconds
    int blk=0;
    auto t0=Clock::now();
    while(true){
        double el=std::chrono::duration<double,std::milli>(Clock::now()-t0).count();
        if(el>end_at*1000.0) break;
        double b_epoch=epnow();
        double bt0=std::chrono::duration<double,std::milli>(Clock::now()-t0g).count();
        std::vector<double> ms; ms.reserve(9);
        for(int rr=0;rr<9;rr++){
            auto a=Clock::now();
            for(int i=0;i<20;i++) for(const KP&k:kp){if(k.drange==0)continue;memset(s32.data(),0,k.drange*4u);
                SparseStereoBM::computeSADvector_AVX512(left,right,k.mrow,k.i_start,k.i_end,k.i_feat,sadws,s32.data(),s16.data());}
            auto b=Clock::now();
            ms.push_back(std::chrono::duration<double,std::milli>(b-a).count()/20.0);
        }
        double bt1=std::chrono::duration<double,std::milli>(Clock::now()-t0g).count();
        std::sort(ms.begin(),ms.end());
        // collect samples within block
        double fmin=1e9,fmax=-1e9,fsum=0; int n=0,nlow=0; long c0s=0,c0e=0,c16s=0,c16e=0; bool have=false;
        { std::lock_guard<std::mutex> lk(tm);
          for(auto&s:trace){ if(s.t>=bt0&&s.t<=bt1){ n++; fsum+=s.freq; fmin=std::min(fmin,s.freq); fmax=std::max(fmax,s.freq); if(s.freq>0&&s.freq<4000)nlow++;
              if(!have){c0s=s.c0;c16s=s.c16;have=true;} c0e=s.c0;c16e=s.c16; } } }
        double favg=n?fsum/n:-1;
        // jiffies delta / elapsed (500 Hz clock): 0.5 jiffies per ms
        double c0b2 = n ? 100.0*(c0e-c0s)/( (bt1-bt0)*0.5 ) : -1;
        double c16b2 = n ? 100.0*(c16e-c16s)/( (bt1-bt0)*0.5 ) : -1;
        FILE* la=fopen("/proc/loadavg","r"); char lb[64]={0}; if(la){fread(lb,1,63,la);fclose(la);}
        printf("blk%03d ep=%.3f t=%.0fms med=%.4f n=%3d freq=%5.0f..%5.0f avg=%5.0f low<4G:%d cpu0=%3.0f%% cpu16=%3.0f%% la=%s\n",
               blk,b_epoch,el,ms[4],n,fmin,fmax,favg,nlow,c0b2,c16b2,lb);
        blk++;
    }
    run.store(false); sam.join();
    return 0;
}
