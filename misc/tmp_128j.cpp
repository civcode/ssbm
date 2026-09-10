// tmp_128j: bisect the trigger of the 128 spike.
// All variants: same 1000-kp set, same 9x20 block structure, AVX512 only.
// argv[1] = variant:
//   base   = 30 blocks, only ndisp 128, kp/s32/s16 allocated ONCE        (tmp_128h-A control: expect ~0.784)
//   alloc  = 30 blocks, only ndisp 128, kp/s32/s16 REALLOCATED per block (isolates per-block allocation)
//   pre4   = 30 blocks: [64,80,96,112,128] repeating, precomputed once   (isolates preceding blocks)
//   pre4a  = 30 blocks: [64,80,96,112,128] repeating, REALLOC per block  (full cfg-c structure, 30 reps)
//   pre128 = 30 blocks: [128,64,80,96,112] repeating, precomputed once  (128 first, then the others)
//   sweep  = 12 blocks once [64..240] + 128x18 tail                    (one cfg-c rep + tail)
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
static double runBlock(const cv::Mat&l,const cv::Mat&r,const std::vector<KP>&kp,int sadws,
                       std::vector<unsigned int>&s32,std::vector<unsigned short>&s16){
    std::vector<double> ms; ms.reserve(9);
    for(int rr=0;rr<9;rr++){
        auto a=Clock::now();
        for(int i=0;i<20;i++) for(const KP&k:kp){if(k.drange==0)continue;memset(s32.data(),0,k.drange*4u);
            SparseStereoBM::computeSADvector_AVX512(l,r,k.mrow,k.i_start,k.i_end,k.i_feat,sadws,s32.data(),s16.data());}
        auto b=Clock::now();
        ms.push_back(std::chrono::duration<double,std::milli>(b-a).count()/20.0);
    }
    std::sort(ms.begin(),ms.end()); return ms[4];
}
int main(int argc,char**argv){
    const char* var = argc>1?argv[1]:"base";
    const int sadws=15,wsh=sadws/2,W=640,H=480,npts=1000; unsigned seed=987654321u;
    cv::Mat left,right; makePair(W,H,seed,left,right);
    std::vector<cv::KeyPoint> kpts; kpts.reserve(npts); Rng kr(seed^0xA5A5A5A5u);
    for(int i=0;i<npts;i++) kpts.push_back(cv::KeyPoint((float)kr.range(wsh+1,W-1-wsh),(float)kr.range(wsh+1,H-1-wsh),0.0f));

    // precompute all 12 kp sets + scratch
    std::vector<std::vector<KP>> allkp(12);
    std::vector<std::vector<unsigned int>> alls32(12);
    std::vector<std::vector<unsigned short>> alls16(12);
    for(int j=0;j<12;j++){
        int ndisp=64+j*16;
        buildKP(kpts,ndisp,wsh,allkp[j]);
        int dmax2=1; for(const KP&k:allkp[j])dmax2=std::max(dmax2,k.drange);
        alls32[j].resize(dmax2); alls16[j].resize(dmax2);
    }
    printf("variant %s\n",var);
    printf("blk ndisp  med[ms]\n");
    int blk=0;
    if(!strcmp(var,"base")||!strcmp(var,"alloc")){
        for(int b=0;b<30;b++){
            if(!strcmp(var,"alloc")){
                std::vector<KP> kp; buildKP(kpts,128,wsh,kp);
                std::vector<unsigned int> s32(128); std::vector<unsigned short> s16(128);
                double m = runBlock(left,right,kp,sadws,s32,s16);
                printf("%3d 128  %8.4f\n",blk++,m);
            } else {
                double m = runBlock(left,right,allkp[4],sadws,alls32[4],alls16[4]);
                printf("%3d 128  %8.4f\n",blk++,m);
            }
        }
    } else if(!strcmp(var,"pre4")||!strcmp(var,"pre4a")||!strcmp(var,"pre128")){
        int seq[5];
        if(!strcmp(var,"pre128")){ seq[0]=4;seq[1]=0;seq[2]=1;seq[3]=2;seq[4]=3; } // 128,64,80,96,112
        else { for(int i=0;i<5;i++) seq[i]=i; } // 64,80,96,112,128
        for(int b=0;b<30;b++){
            int j=seq[b%5]; int ndisp=64+j*16;
            if(!strcmp(var,"pre4a")){
                std::vector<KP> kp; buildKP(kpts,ndisp,wsh,kp);
                int dmax2=1; for(const KP&k:kp)dmax2=std::max(dmax2,k.drange);
                std::vector<unsigned int> s32(dmax2); std::vector<unsigned short> s16(dmax2);
                double m = runBlock(left,right,kp,sadws,s32,s16);
                printf("%3d %4d  %8.4f\n",blk++,ndisp,m);
            } else {
                double m = runBlock(left,right,allkp[j],sadws,alls32[j],alls16[j]);
                printf("%3d %4d  %8.4f\n",blk++,ndisp,m);
            }
        }
    } else if(!strcmp(var,"sweep")){
        // one full cfg-c rep (12 blocks) then 18 x 128
        for(int j=0;j<12;j++){
            double m = runBlock(left,right,allkp[j],sadws,alls32[j],alls16[j]);
            printf("%3d %4d  %8.4f\n",blk++,64+j*16,m);
        }
        for(int b=0;b<18;b++){
            std::vector<KP> kp; std::vector<unsigned int> s32; std::vector<unsigned short> s16;
            buildKP(kpts,128,wsh,kp); s32.resize(128); s16.resize(128);
            double m = runBlock(left,right,kp,sadws,s32,s16);
            printf("%3d 128  %8.4f\n",blk++,m);
        }
    }
    return 0;
}
