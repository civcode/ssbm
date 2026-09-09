// tmp_128b: run the sweep order (SSE,AVX2,AVX512 per ndisp) while a background
// thread samples every 5 ms: cpu0 frequency and per-CPU busy% for cpu0 (the
// pinned core) and cpu16 (its SMT sibling). Aligns the slow block with the
// frequency / sibling-usage trace to identify the mechanism.
//
//  g++ -O2 -std=c++17 -mavx512f -mavx512bw -mavx512vl -mavx2 tmp_128b.cpp -o tmp_128b \
//      $(pkg-config --cflags --libs opencv4) -Iinclude -Lbuild_avx512 -lSparseStereoBM -ltbb -pthread
//  LD_LIBRARY_PATH=build_avx512 taskset -c 0 ./tmp_128b
#include <opencv2/opencv.hpp>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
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

static double freqMHz(){ std::ifstream f("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq"); int k=0; if(f>>k)return k/1000.0; return -1; }

// per-CPU busy fraction since previous call, from /proc/stat (busy = 1 - (idle+iowait)/total)
struct CpuPrev { unsigned long long total, idle; };
static CpuPrev prev[64]; static bool havePrev=false;
static double busyPct(int cpu, CpuPrev& p){
    std::ifstream f("/proc/stat"); std::string line; bool found=false; unsigned long long v[10]={0};
    std::string target = "cpu" + std::to_string(cpu) + " ";
    while(std::getline(f,line)){
        if(line.rfind(target,0)==0){ for(int i=0;i<9;i++) v[i]=atoll(line.substr(target.size()+i*1).c_str());
            // simpler: split by spaces
            std::string s; // parse fields after "cpuN "
            // re-parse robustly:
            v[0]=v[1]=v[2]=v[3]=v[4]=v[5]=v[6]=v[7]=v[8]=0;
            std::istringstream ss(line.substr(target.size()));
            for(int i=0;i<9;i++) ss>>v[i];
            found=true; break;
        }
    }
    if(!found) return -1;
    unsigned long long total=v[0]+v[1]+v[2]+v[3]+v[4]+v[5]+v[6]+v[7]+v[8];
    unsigned long long idle=v[3]+v[4]; // idle + iowait
    double busy = havePrev ? (double)((total-prev[cpu].total)-(idle-prev[cpu].idle)) / (double)std::max(1ull,total-prev[cpu].total) * 100.0 : -1;
    prev[cpu].total=total; prev[cpu].idle=idle; havePrev=true;
    return busy;
}

static std::chrono::steady_clock::time_point g_t0;

struct KP{int mrow,i_start,i_end,i_feat,drange;};
static void buildKP(const std::vector<cv::KeyPoint>& kpts,int ndisp,int wsh,std::vector<KP>& kp){
    const int dmax=(ndisp>>4)<<4; kp.resize(kpts.size());
    for(size_t i=0;i<kp.size();i++){int x=(int)kpts[i].pt.x;int drange=(x-wsh)>>4<<4;if(drange>dmax)drange=dmax;kp[i]=KP{(int)kpts[i].pt.y,x-drange+1,x,x,drange};}
}

struct Block{int ndisp; double t0,t1,med; };

int main(){
    const int sadws=15,wsh=sadws/2,W=640,H=480,npts=1000; unsigned seed=987654321u;
    cv::Mat left,right; makePair(W,H,seed,left,right);
    std::vector<cv::KeyPoint> kpts; kpts.reserve(npts); Rng kr(seed^0xA5A5A5A5u);
    for(int i=0;i<npts;i++) kpts.push_back(cv::KeyPoint((float)kr.range(wsh+1,W-1-wsh),(float)kr.range(wsh+1,H-1-wsh),0.0f));

    // sampler thread
    std::atomic<bool> run{true};
    struct Smp{double t; double freq, u0, u16;};
    std::vector<Smp> trace; std::mutex tm;
    CpuPrev p0,p16; 
    std::thread sampler([&]{
        while(run.load()){
            double t2 = std::chrono::duration<double,std::milli>(Clock::now()-g_t0).count();
            double f=freqMHz();
            double u0=busyPct(0,p0), u16=busyPct(16,p16);
            { std::lock_guard<std::mutex> lk(tm); trace.push_back(Smp{t2,f,u0,u16}); }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    });

    std::vector<Block> blocks;
    g_t0 = Clock::now();
    for(int ndisp=64; ndisp<=240; ndisp+=16){
        std::vector<KP> kp; buildKP(kpts,ndisp,wsh,kp);
        int dmax2=1; for(const KP&k:kp)dmax2=std::max(dmax2,k.drange);
        std::vector<unsigned int> s32(dmax2); std::vector<unsigned short> s16(dmax2);
        // time AVX512 block (SSE/AVX2 before it, to mirror real work load)
        auto timeOne=[&](int which)->double{
            std::vector<double> ms; ms.reserve(9);
            for(int rr=0;rr<9;rr++){
                auto a=Clock::now();
                for(int i=0;i<20;i++) for(const KP&k:kp){if(k.drange==0)continue;memset(s32.data(),0,k.drange*4u);
                    if(which==0)SparseStereoBM::computeSADvector(left,right,k.mrow,k.i_start,k.i_end,k.i_feat,sadws,s32.data(),s16.data());
                    else if(which==1)SparseStereoBM::computeSADvector_AVX2(left,right,k.mrow,k.i_start,k.i_end,k.i_feat,sadws,s32.data(),s16.data());
                    else SparseStereoBM::computeSADvector_AVX512(left,right,k.mrow,k.i_start,k.i_end,k.i_feat,sadws,s32.data(),s16.data());}
                auto b=Clock::now();
                ms.push_back(std::chrono::duration<double,std::milli>(b-a).count()/20.0);
            }
            std::sort(ms.begin(),ms.end()); return ms[4];
        };
        timeOne(0); timeOne(1); // SSE then AVX2 (build heat), then measure AVX512
        double t0=std::chrono::duration<double,std::milli>(Clock::now()-g_t0).count();
        double med=timeOne(2);
        double t1=std::chrono::duration<double,std::milli>(Clock::now()-g_t0).count();
        blocks.push_back(Block{ndisp,t0,t1,med});
    }
    run.store(false); sampler.join();

    printf("ndisp   t0[ms]  t1[ms]  AVX512[ms]   (freq / cpu0%% / cpu16%% sampled every 5ms during)\n");
    for(const Block&b:blocks) printf("%5d   %8.1f %8.1f  %10.4f\n", b.ndisp,b.t0,b.t1,b.med);

    // print the trace sliced around the SLOWEST block
    int slow=0; for(int i=1;i<(int)blocks.size();i++) if(blocks[i].med>blocks[slow].med) slow=i;
    const Block& sb=blocks[slow];
    printf("\nSLOWEST block: ndisp=%d  med=%.4f ms  (t=%.1f..%.1f)\n", sb.ndisp,sb.med,sb.t0,sb.t1);
    printf("t[ms]    freq    cpu0%%   cpu16%%\n");
    std::lock_guard<std::mutex> lk(tm);
    for(const Smp&s:trace){
        if(s.t < sb.t0-60 || s.t > sb.t1+60) continue;
        printf("%7.1f %7.0f %7.1f %7.1f\n", s.t, s.freq, s.u0, s.u16);
    }
    return 0;
}
