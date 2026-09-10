// Controlled diagnostic for the ndisp=128 SAD spike.
//  Part A: time the AVX-512 1000-keypoint SAD pass in ISOLATION, interleaving
//          ndisp values so each sees the same CPU state. If the kernel had a
//          real ndisp=128 penalty, the interleaved median would show it.
//  Part B: reproduce the EXACT bench_sad sweep order (SSE,AVX2,AVX512 per ndisp,
//          9 rounds x 20 iters) and sample CPU frequency around the AVX512 block,
//          to correlate the 128 spike with a frequency dip.
//
//  Compile: g++ -O2 -std=c++17 -mavx512f -mavx512bw -mavx512vl -mavx2 \
//              tmp_128.cpp -o tmp_128 `pkg-config --cflags --libs opencv4` \
//              -Lbuild_avx512 -lSparseStereoBM
//  Run:      taskset -c 0 LD_LIBRARY_PATH=build_avx512 ./tmp_128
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

static double freqMHz(){
    std::ifstream f("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq");
    int khz=0; if(f>>khz) return khz/1000.0; return -1.0;
}

struct KP{int mrow,i_start,i_end,i_feat,drange;};

// build per-keypoint params exactly as bench_sad does
static void buildKP(const std::vector<cv::KeyPoint>& kpts, int ndisp, int wsh, std::vector<KP>& kp){
    const int dmax=(ndisp>>4)<<4;
    kp.resize(kpts.size());
    for(size_t i=0;i<kp.size();i++){
        int x=(int)kpts[i].pt.x; int drange=(x-wsh)>>4<<4; if(drange>dmax)drange=dmax;
        kp[i]=KP{(int)kpts[i].pt.y, x-drange+1, x, x, drange};
    }
}

template <int Which> // 0=SSE 1=AVX2 2=AVX512
static double timePass(const cv::Mat& l,const cv::Mat& r,const std::vector<KP>& kp,int sadws,
                       int iters, int rounds, std::vector<double>& ms, std::vector<double>& fr){
    const int dmax = kp.empty()?1:(kp.back().drange); // approx; use max drange below
    int dmax2=1; for(const KP&k:kp) dmax2=std::max(dmax2,k.drange);
    std::vector<unsigned int> s32(dmax2>0?dmax2:1); std::vector<unsigned short> s16(dmax2>0?dmax2:1);
    // warmup
    for(const KP&k:kp){if(k.drange==0)continue;
        if(Which==0)SparseStereoBM::computeSADvector(l,r,k.mrow,k.i_start,k.i_end,k.i_feat,sadws,s32.data(),s16.data());
        else if(Which==1)SparseStereoBM::computeSADvector_AVX2(l,r,k.mrow,k.i_start,k.i_end,k.i_feat,sadws,s32.data(),s16.data());
        else SparseStereoBM::computeSADvector_AVX512(l,r,k.mrow,k.i_start,k.i_end,k.i_feat,sadws,s32.data(),s16.data());}
    ms.clear(); fr.clear();
    for(int rr=0;rr<rounds;rr++){
        double f0=freqMHz();
        auto t0=Clock::now();
        for(int i=0;i<iters;i++) for(const KP&k:kp){
            if(k.drange==0)continue; memset(s32.data(),0,k.drange*sizeof(unsigned int));
            if(Which==0)SparseStereoBM::computeSADvector(l,r,k.mrow,k.i_start,k.i_end,k.i_feat,sadws,s32.data(),s16.data());
            else if(Which==1)SparseStereoBM::computeSADvector_AVX2(l,r,k.mrow,k.i_start,k.i_end,k.i_feat,sadws,s32.data(),s16.data());
            else SparseStereoBM::computeSADvector_AVX512(l,r,k.mrow,k.i_start,k.i_end,k.i_feat,sadws,s32.data(),s16.data());
        }
        auto t1=Clock::now();
        double f1=freqMHz();
        ms.push_back(std::chrono::duration<double,std::milli>(t1-t0).count()/iters);
        fr.push_back((f0+f1)*0.5);
    }
    std::sort(ms.begin(),ms.end());
    return ms[ms.size()/2];
}

int main(){
    const int sadws=15, wsh=sadws/2, W=640,H=480,npts=1000;
    unsigned seed=987654321u;
    cv::Mat left,right; makePair(W,H,seed,left,right);
    std::vector<cv::KeyPoint> kpts; kpts.reserve(npts);
    Rng kr(seed^0xA5A5A5A5u);
    for(int i=0;i<npts;i++) kpts.push_back(cv::KeyPoint((float)kr.range(wsh+1,W-1-wsh),(float)kr.range(wsh+1,H-1-wsh),0.0f));

    // ---------------- PART A: interleaved isolated AVX512 ----------------
    const int nds[5]={96,112,128,144,160};
    const int A_ROUNDS=60, A_IT=5;
    std::vector<std::vector<double>> Ams(5), Afreq(5);
    for(int r=0;r<A_ROUNDS;r++){
        for(int idx=0;idx<5;idx++){
            int ndisp=nds[idx];
            std::vector<KP> kp; buildKP(kpts,ndisp,wsh,kp);
            std::vector<double> ms,fr;
            timePass<2>(left,right,kp,sadws,A_IT,1,ms,fr); // 1 round of A_IT iters
            Ams[idx].push_back(ms[0]); Afreq[idx].push_back(fr[0]);
        }
    }
    printf("cpu MHz now: %.0f   governor: powersave (dynamic downclock under load)\n", freqMHz());
    printf("\nPART A: AVX512 1000-kp pass, INTERLEAVED (each ndisp measured %d times, "
           "each adjacent to the others => same CPU state)\n", A_ROUNDS);
    printf("ndisp   median[ms]   min[ms]   max[ms]   freq[min/max]MHz\n");
    for(int idx=0;idx<5;idx++){
        std::vector<double> v=Ams[idx]; std::sort(v.begin(),v.end());
        double fmin=1e9,fmax=-1e9; for(double f:Afreq[idx]){fmin=std::min(fmin,f);fmax=std::max(fmax,f);}
        printf("%5d  %10.4f  %10.4f  %10.4f   %8.0f / %8.0f\n",
               nds[idx], v[v.size()/2], v.front(), v.back(), fmin, fmax);
    }

    // ---------------- PART B: exact bench_sad sweep order + freq ----------------
    printf("\nPART B: EXACT bench_sad order (SSE,AVX2,AVX512 per ndisp, 9 rounds x 20 iters), "
           "freq sampled around the AVX512 block\n");
    printf("ndisp   SSE[ms]  AVX2[ms]  AVX512[ms]   512 freq[min/max]MHz\n");
    for(int ndisp=64; ndisp<=240; ndisp+=16){
        std::vector<KP> kp; buildKP(kpts,ndisp,wsh,kp);
        std::vector<double> ms,fr;
        double s = timePass<0>(left,right,kp,sadws,20,9,ms,fr);
        double a2= timePass<1>(left,right,kp,sadws,20,9,ms,fr);
        double a5= timePass<2>(left,right,kp,sadws,20,9,ms,fr);
        double fmin=1e9,fmax=-1e9; for(double f:fr){fmin=std::min(fmin,f);fmax=std::max(fmax,f);}
        printf("%5d  %9.4f  %9.4f  %9.4f   %8.0f / %8.0f\n", ndisp, s, a2, a5, fmin, fmax);
    }
    return 0;
}
