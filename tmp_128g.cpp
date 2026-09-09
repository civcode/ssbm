// tmp_128g: catch the slow state and separate wall time from cycles.
// Structure: cfg-d-like sweep (12 ndisp blocks, AVX512 only, no sampler).
// For every round we record BOTH the wall time (steady_clock) and the
// TSC delta (cycles). If a slow round also consumes 2x cycles, the work
// really took 2x cycles (hardware/perf state). If cycles are normal but
// wall time is long, the monotonic clock domain glitched.
// Also: per-keypoint TSC deltas for the 128 block (first 3 rounds) to see
// whether the slowness is uniform across the block or localized.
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
static inline unsigned long long rdtsc(){
    unsigned int lo,hi; asm volatile("rdtsc":"=a"(lo),"=d"(hi)); return ((unsigned long long)hi<<32)|lo;
}
int main(int argc,char**argv){
    int reps = argc>1?atoi(argv[1]):2;
    const int sadws=15,wsh=sadws/2,W=640,H=480,npts=1000; unsigned seed=987654321u;
    cv::Mat left,right; makePair(W,H,seed,left,right);
    std::vector<cv::KeyPoint> kpts; kpts.reserve(npts); Rng kr(seed^0xA5A5A5A5u);
    for(int i=0;i<npts;i++) kpts.push_back(cv::KeyPoint((float)kr.range(wsh+1,W-1-wsh),(float)kr.range(wsh+1,H-1-wsh),0.0f));

    for(int rep=0;rep<reps;rep++){
        printf("== rep %d ==\n",rep);
        printf("ndisp   wall[ms]  cyc/iter   cyc/iter[9 rounds]\n");
        for(int ndisp=64; ndisp<=240; ndisp+=16){
            std::vector<KP> kp; buildKP(kpts,ndisp,wsh,kp);
            int dmax2=1; for(const KP&k:kp)dmax2=std::max(dmax2,k.drange);
            std::vector<unsigned int> s32(dmax2); std::vector<unsigned short> s16(dmax2);
            bool detail128 = (ndisp==128);
            std::vector<unsigned long long> kd; // per-keypoint cycles for 128
            if(detail128) kd.reserve(3*npts);
            std::vector<double> wall; std::vector<unsigned long long> cyc;
            for(int rr=0;rr<9;rr++){
                auto a=Clock::now();
                unsigned long long t0=rdtsc();
                for(int i=0;i<20;i++) for(const KP&k:kp){
                    if(k.drange==0)continue; memset(s32.data(),0,k.drange*4u);
                    if(detail128 && rr<3){
                        unsigned long long k0=rdtsc();
                        SparseStereoBM::computeSADvector_AVX512(left,right,k.mrow,k.i_start,k.i_end,k.i_feat,sadws,s32.data(),s16.data());
                        kd.push_back(rdtsc()-k0);
                    } else {
                        SparseStereoBM::computeSADvector_AVX512(left,right,k.mrow,k.i_start,k.i_end,k.i_feat,sadws,s32.data(),s16.data());
                    }
                }
                unsigned long long t1=rdtsc();
                auto b=Clock::now();
                wall.push_back(std::chrono::duration<double,std::milli>(b-a).count()/20.0);
                cyc.push_back((t1-t0)/20);
            }
            std::vector<unsigned long long> cs=cyc; std::sort(cs.begin(),cs.end());
            printf("%5d  ",ndisp);
            for(int r=0;r<9;r++) printf("%9.4f ",wall[r]);
            printf("  %6llu",cs[4]);
            printf("\n");
            if(detail128){
                // per-keypoint distribution for rounds 0..2 (1000 each)
                std::vector<unsigned long long> k1=kd; std::sort(k1.begin(),k1.end());
                printf("  128 kp-cycles: r0 med=%llu min=%llu max=%llu | r1 med=%llu | r2 med=%llu\n",
                       k1[npts/2],k1[0],k1.back(),
                       k1[npts+npts/2], k1[2*npts+npts/2]);
                // slowest 20 keypoints across the 3 rounds
                std::vector<std::pair<unsigned long long,int>> all;
                for(size_t i=0;i<kd.size();i++) all.push_back({kd[i],(int)i});
                std::sort(all.begin(),all.end(),std::greater<std::pair<unsigned long long,int>>());
                printf("  128 slowest 20 kp (cyc, round, kpidx): ");
                for(int i=0;i<20;i++) printf("%llu(r%d,k%d) ",all[i].first,all[i].second/npts,all[i].second%npts);
                printf("\n");
                std::vector<unsigned long long> med(npts);
                // median per keypoint position across 3 rounds
                for(int k=0;k<npts;k++){ std::vector<unsigned long long> v; for(int r=0;r<3;r++) v.push_back(kd[r*npts+k]); std::sort(v.begin(),v.end()); med[k]=v[1]; }
                std::vector<std::pair<unsigned long long,int>> mk; for(int k=0;k<npts;k++) mk.push_back({med[k],k});
                std::sort(mk.begin(),mk.end(),std::greater<std::pair<unsigned long long,int>>());
                printf("  128 slowest 15 kp by median (cyc, kpidx, x=%d..): ",0);
                for(int i=0;i<15;i++){ int k=mk[i].second; printf("%llu(k%d,x%d) ",mk[i].first,k,(int)kpts[k].pt.x); }
                printf("\n");
            }
        }
    }
    return 0;
}
