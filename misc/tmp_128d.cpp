// tmp_128d: factorize the sweep structure to find what causes the "slow window".
// Configs (argv[1]):
//   a = SSE,AVX2,AVX512 per ndisp + sampler thread      (tmp_128b replica, control)
//   b = AVX512 only per ndisp         + sampler thread
//   c = AVX512 only per ndisp         - sampler thread
//   d = SSE,AVX2,AVX512 per ndisp     - sampler thread
// Each ndisp block: 9 rounds x 20 iterations, per-iteration time = median of rounds.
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
static int sadOf(const cv::Mat&l,const cv::Mat&r,const KP&k,int sadws,unsigned int*s32,unsigned short*s16,int which){
    if(which==0)SparseStereoBM::computeSADvector(l,r,k.mrow,k.i_start,k.i_end,k.i_feat,sadws,s32,s16);
    else if(which==1)SparseStereoBM::computeSADvector_AVX2(l,r,k.mrow,k.i_start,k.i_end,k.i_feat,sadws,s32,s16);
    else SparseStereoBM::computeSADvector_AVX512(l,r,k.mrow,k.i_start,k.i_end,k.i_feat,sadws,s32,s16);
    return 0;
}
int main(int argc,char**argv){
    char cfg = argc>1?argv[1][0]:'a';
    int reps  = argc>2?atoi(argv[2]):1;
    bool sampler = (cfg=='a'||cfg=='b');
    bool triKernel = (cfg=='a'||cfg=='d');
    const int sadws=15,wsh=sadws/2,W=640,H=480,npts=1000; unsigned seed=987654321u;
    cv::Mat left,right; makePair(W,H,seed,left,right);
    std::vector<cv::KeyPoint> kpts; kpts.reserve(npts); Rng kr(seed^0xA5A5A5A5u);
    for(int i=0;i<npts;i++) kpts.push_back(cv::KeyPoint((float)kr.range(wsh+1,W-1-wsh),(float)kr.range(wsh+1,H-1-wsh),0.0f));

    for(int rep=0;rep<reps;rep++){
        // sampler thread (same as tmp_128b)
        std::atomic<bool> run{true};
        std::vector<std::pair<double,double>> trace; std::mutex tm;
        std::thread* sam=nullptr; auto g_t0=Clock::now();
        if(sampler) sam = new std::thread([&]{ while(run.load()){
            double t2=std::chrono::duration<double,std::milli>(Clock::now()-g_t0).count();
            double f=freqMHz();
            { std::lock_guard<std::mutex> lk(tm); trace.push_back({t2,f}); }
            std::this_thread::sleep_for(std::chrono::milliseconds(5)); } });
        g_t0=Clock::now();
        printf("== cfg %c rep %d ==\n",cfg,rep);
        printf("ndisp   t0[ms]  t1[ms]  AVX512[ms]  freq@t0..t1[min/max]\n");
        for(int ndisp=64; ndisp<=240; ndisp+=16){
            std::vector<KP> kp; buildKP(kpts,ndisp,wsh,kp);
            int dmax2=1; for(const KP&k:kp)dmax2=std::max(dmax2,k.drange);
            std::vector<unsigned int> s32(dmax2); std::vector<unsigned short> s16(dmax2);
            auto timeOne=[&](int which)->double{
                std::vector<double> ms; ms.reserve(9);
                for(int rr=0;rr<9;rr++){
                    auto a=Clock::now();
                    for(int i=0;i<20;i++) for(const KP&k:kp){if(k.drange==0)continue;memset(s32.data(),0,k.drange*4u);
                        sadOf(left,right,k,sadws,s32.data(),s16.data(),which);}
                    auto b=Clock::now();
                    ms.push_back(std::chrono::duration<double,std::milli>(b-a).count()/20.0);
                }
                std::sort(ms.begin(),ms.end()); return ms[4];
            };
            if(triKernel){ timeOne(0); timeOne(1); }
            double t0=std::chrono::duration<double,std::milli>(Clock::now()-g_t0).count();
            double med=timeOne(2);
            double t1=std::chrono::duration<double,std::milli>(Clock::now()-g_t0).count();
            double fmin=1e9,fmax=-1e9;
            { std::lock_guard<std::mutex> lk(tm);
              for(auto&[t,f]:trace) if(t>=t0&&t<=t1){fmin=std::min(fmin,f);fmax=std::max(fmax,f);} }
            printf("%5d   %8.1f %8.1f  %10.4f   %6.0f..%6.0f\n", ndisp,t0,t1,med,fmin,fmax);
        }
        if(sampler){ run.store(false); sam->join(); delete sam; }
    }
    return 0;
}
