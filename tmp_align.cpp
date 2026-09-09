// tmp_align: directly test the "128 aligns to AVX-512 lanes" hypothesis.
// Times ONE keypoint's computeSADvector_AVX512 across many drange values
// (both clean 32-lane multiples and "ugly" ones), high iteration count, and
// reports ns/call and ns per disparity. If cost/disparity is flat and 128 is
// not a local min or max, lane alignment is not the issue.
#include <opencv2/opencv.hpp>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>
#include "SparseStereoBM.h"
using namespace mycv;
using Clock = std::chrono::steady_clock;

static void makeImg(int W,int H,cv::Mat& m){
    m.create(H,W,CV_8UC1);
    unsigned s=12345;
    for(int y=0;y<H;y++){uchar* p=m.ptr<uchar>(y);for(int x=0;x<W;x++){s=s*1103515245u+12345u;p[x]=(uchar)(s>>16);}}
}

int main(){
    const int W=640,H=480,sadws=15;
    cv::Mat a,b; makeImg(W,H,a); b=a.clone();
    // fixed keypoint well inside the image
    const int mrow=240, x=400;
    const int iters=20000;
    std::vector<int> Ds={64,80,96,112,128,144,160,176,192,224};
    printf("single keypoint (mrow=240,x=400) computeSADvector_AVX512, %d iters each\n",iters);
    printf("drange  lanes/32   ns/call   ns/disp    (baseline ~ constant ns/disp expected)\n");
    for(int D: Ds){
        int i_start=x-D+1, i_end=x;
        std::vector<unsigned int> s32(D); std::vector<unsigned short> s16(D);
        // warmup
        for(int i=0;i<1000;i++){memset(s32.data(),0,D*4u); SparseStereoBM::computeSADvector_AVX512(a,b,mrow,i_start,i_end,x,sadws,s32.data(),s16.data());}
        std::vector<double> ns(iters);
        for(int i=0;i<iters;i++){
            memset(s32.data(),0,D*4u);
            auto t0=Clock::now();
            SparseStereoBM::computeSADvector_AVX512(a,b,mrow,i_start,i_end,x,sadws,s32.data(),s16.data());
            auto t1=Clock::now();
            ns[i]=std::chrono::duration<double,std::nano>(t1-t0).count();
        }
        std::sort(ns.begin(),ns.end());
        double med=ns[iters/2];
        printf("%6d  %7.2f  %9.1f  %8.1f\n", D, D/32.0, med, med/D);
    }
    return 0;
}
