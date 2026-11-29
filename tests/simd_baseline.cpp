// Independent kernel regression and single-backend replayable benchmark.
// With no arguments: CTest regression. --bench mode backend window range passes:
// each invocation times one backend; alternate fresh processes externally.
#include "SparseStereoBM.h"
#include "../src/MatchingRules.h"
#include "../src/MatcherCore.h"
#include "../src/ReverseCheck.h"
#include <memory>
#ifdef HAVE_TBB
#include <tbb/global_control.h>
#endif
#include "MatchingOracle.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

using mycv::SparseStereoBM;
using Sad = void (*)(const cv::Mat&, const cv::Mat&, int, int, int, int, int, unsigned*, unsigned short*);
using Sub = void (*)(const cv::Mat&, const cv::Mat&, int, int, int, unsigned, float&, unsigned short*);
using Pref = void (*)(const cv::Mat&, cv::Mat&, int);
struct Backend {
    const char* name;
    Sad sad; Sub sub; Pref pref;
};
static std::vector<Backend> available()
{
    std::vector<Backend> b{{"scalar", SparseStereoBM::computeSADvector, SparseStereoBM::computeSubpixelDisparity, SparseStereoBM::prefilterXSobel}};
    if (mycv::cpuHasSSE2()) b.push_back({"sse2", SparseStereoBM::computeSADvector_SSE, SparseStereoBM::computeSubpixelDisparity_SSE, SparseStereoBM::prefilterXSobel_SSE});
    if (mycv::cpuHasAVX2()) b.push_back({"avx2", SparseStereoBM::computeSADvector_AVX2, SparseStereoBM::computeSubpixelDisparity_AVX2, SparseStereoBM::prefilterXSobel_AVX2});
    if (mycv::cpuHasAVX512()) b.push_back({"avx512", SparseStereoBM::computeSADvector_AVX512, SparseStereoBM::computeSubpixelDisparity_AVX512, SparseStereoBM::prefilterXSobel_AVX512});
    return b;
}
static void require(bool ok, const std::string& msg)
{
    if (!ok) throw std::runtime_error(msg);
}
struct Rng {
    std::uint32_t state = 987654321u;
    unsigned next() { state = state * 1664525u + 1013904223u; return state >> 16; }
};
static void fill(cv::Mat& a, cv::Mat& b, int pattern)
{
    Rng rng;
    for (int y=0; y<a.rows; ++y)
        for (int x=0; x<a.cols; ++x) {
            a.ptr<uchar>(y)[x] = pattern == 0 ? rng.next() & 255 : pattern == 1 ? 0 : 91;
            b.ptr<uchar>(y)[x] = pattern == 0 ? rng.next() & 255 : pattern == 1 ? 255 : 91;
        }
}
static std::vector<unsigned> sadOracle(const cv::Mat& feat, const cv::Mat& ref,
                                      int y, int start, int center, int ws, int range)
{
    std::vector<unsigned> result(range);
    const int h=ws/2;
    for (int d=0; d<range; ++d)
        for (int dy=-h; dy<=h; ++dy)
            for (int dx=-h; dx<=h; ++dx)
                result[d] += std::abs(int(feat.ptr<uchar>(y+dy)[center+dx]) -
                                      int(ref.ptr<uchar>(y+dy)[start+d+dx]));
    return result;
}
static void checkSad(const std::vector<Backend>& backends, const cv::Mat& a, const cv::Mat& b,
                     int y, int start, int center, int ws, int range)
{
    const auto expect=sadOracle(a,b,y,start,center,ws,range);
    for (const auto& k:backends) {
        constexpr unsigned guard=0xdeadbeefu;
        std::vector<unsigned> actual(range+2,guard);
        std::vector<unsigned short> scratch(range,0xface);
        k.sad(a,b,y,start,start+range-1,center,ws,actual.data()+1,scratch.data());
        require(actual.front()==guard && actual.back()==guard, std::string(k.name)+" output guard");
        for (int d=0; d<range; ++d)
            require(actual[d+1]==expect[d],std::string(k.name)+" SAD ws="+std::to_string(ws)+" range="+std::to_string(range)+" d="+std::to_string(d)+" got="+std::to_string(actual[d+1])+" expected="+std::to_string(expect[d]));
        // Match the stack-first matcher contract: no caller clearing and no SAD16 buffer.
        std::fill(actual.begin(),actual.end(),guard);
        k.sad(a,b,y,start,start+range-1,center,ws,actual.data()+1,nullptr);
        require(actual.front()==guard && actual.back()==guard, std::string(k.name)+" null-scratch output guard");
        for (int d=0; d<range; ++d)
            require(actual[d+1]==expect[d],std::string(k.name)+" null-scratch SAD overwrite");
    }
}
static std::array<unsigned,7> subOracle(const cv::Mat& a,const cv::Mat& b,int y,int x,int w,int disp)
{
    std::array<unsigned,7> s{};
    auto avg=[](int u,int v){return (u+v+1)/2;};
    for(int dy=1-w/2;dy<=w/2;++dy)
        for(int dx=1-w/2;dx<=w/2;++dx) {
            int l=a.ptr<uchar>(y+dy)[x+dx];
            const auto* r=b.ptr<uchar>(y+dy)+x+dx-disp;
            int m=avg(r[-1],r[0]), p=avg(r[0],r[1]);
            int v[7]={avg(r[-1],m),m,avg(r[0],m),avg(r[0],p),p,avg(r[1],p),r[0]};
            for(int i=0;i<7;++i) s[i]+=std::abs(l-v[i]);
        }
    return s;
}
static void checkSub(const std::vector<Backend>& backends,const cv::Mat& a,const cv::Mat& b,int y,int x,int w,int disp)
{
    const auto s=subOracle(a,b,y,x,w,disp);
    int best=6;
    for(int i=0;i<6;++i) if(s[i]<s[best]) best=i;
    const float expect=disp+(best<3?(3-best)*0.25f:best<6?-(best-2)*0.25f:0);
    for(const auto& k:backends) {
        std::array<unsigned short,58> guard;
        guard.fill(0xface);
        auto* scratch=guard.data()+1;
        float actual=float(disp);
        k.sub(a,b,y,x,w,0,actual,scratch);
        require(guard.front()==0xface && guard.back()==0xface,std::string(k.name)+" subpixel output guard");
        for(int i=0;i<56;++i) if(i%8) require(scratch[i]==0,std::string(k.name)+" subpixel scratch layout");
        for(int i=0;i<7;++i)
            require(scratch[8*i]==static_cast<unsigned short>(s[i]),std::string(k.name)+" subpixel cost width="+std::to_string(w)+" slot="+std::to_string(i));
        require(actual==expect,std::string(k.name)+" subpixel disparity");
    }
}
// Independent oracle for corrected Sobel gradients. All paths use the
// actual fourth row; the historical SIMD byte cap for large ftzero is retained.
// Odd last row
// and outer columns are the legacy neutral value.
static void checkSobel(const std::vector<Backend>& backends,const cv::Mat& src,int ftzero)
{
    for(const auto& k:backends) {
        cv::Mat parent(src.rows,src.cols+11,CV_8UC1,cv::Scalar(173));
        cv::Mat dst=parent(cv::Rect(3,0,src.cols,src.rows));
        k.pref(src,dst,ftzero);
        const bool simd=std::strcmp(k.name,"scalar")!=0;
        for(int y=0;y<src.rows;++y) {
            for(int x=0;x<src.cols;++x) {
                int expected=static_cast<unsigned char>(ftzero);
                if(x>0 && x<src.cols-1 && !(src.rows%2 && y==src.rows-1)) {
                    const int pair=y&~1;
                    auto grad=[&](int row){const auto* p=src.ptr<uchar>(row);return int(p[x+1])-int(p[x-1]);};
                    const int d0=grad(pair>0?pair-1:pair+1), d1=grad(pair), d2=grad(pair+1);
                    const bool vector=simd && ((x-1)/8)*8+1<=src.cols-9;
                    const int d3=grad(pair<src.rows-2?pair+2:pair);
                    const int v=y%2?d1+2*d2+d3:d0+2*d1+d2;
                    expected=vector?std::min(std::clamp(v+ftzero,0,255),int(static_cast<unsigned char>(2*ftzero))):
                        static_cast<unsigned char>(std::clamp(v+ftzero,0,2*ftzero));
                }
                require(dst.ptr<uchar>(y)[x]==expected,std::string(k.name)+" Sobel mismatch at "+std::to_string(x)+","+std::to_string(y)+" ftzero="+std::to_string(ftzero));
            }
            for(int x=0;x<parent.cols;++x) if(x<3 || x>=3+src.cols)
                require(parent.ptr<uchar>(y)[x]==173,std::string(k.name)+" Sobel destination guard");
        }
    }
}

static void printVariants()
{
    std::printf("matcher_scratch=%d reverse_minimum=%d\n",SSBM_MATCHER_SCRATCH,SSBM_REVERSE_MINIMUM);
    std::printf("filtered_sad_avx2=%d filtered_sad_avx512=%d\n",SSBM_FILTERED_SAD_AVX2,SSBM_FILTERED_SAD_AVX512);
    std::printf("sliding_avx2=%d sliding_avx512=%d wide512=%d\n",SSBM_SAD_SLIDING_AVX2,SSBM_SAD_SLIDING_AVX512,SSBM_SAD_WIDE512);
    std::printf("exact_avx2=%d fixed512=%d\n",SSBM_SAD_EXACT_AVX2,SSBM_SAD_FIXED512);
    std::printf("subpixel_sse2_register=%d subpixel_avx2_register=%d subpixel_avx512_id=%d sobel_avx2_pack=%d sobel_avx512_narrow=%d\n",
        SSBM_SUBPIXEL_SSE2_REGISTER,SSBM_SUBPIXEL_AVX2_REGISTER,SSBM_SUBPIXEL_AVX512_ID,SSBM_SOBEL_AVX2_PACK,SSBM_SOBEL_AVX512_NARROW);
}
static void checkMinima()
{
    auto check=[](std::vector<unsigned> a,int first,int second) {
        int v0,v1,i0,i1;
        SparseStereoBM::findLocalMinima(a.data(),static_cast<int>(a.size()),&v0,&v1,&i0,&i1);
        require(i0==first && i1==second,"minimum indices");
        require(v0==(first<0?INT_MAX:int(a[first])) && v1==(second<0?INT_MAX:int(a[second])),"minimum costs");
    };
    check({},-1,-1); check({5},-1,-1); check({3,3,3},-1,-1);
    check({5,4,3},2,-1); check({3,4,5},0,-1);
    check({9,1,9,2,9,7,9},1,3);
    check({9,2,9,4,9,1,9},5,1);
    check({8,2,2,8,2,2,8},1,4);
    check({1,1,5,2,2},0,3);
    check({0,1,0},0,2);
    for(int n=0;n<=8;++n) {
        int combinations=1; for(int i=0;i<n;++i) combinations*=3;
        std::vector<unsigned> curve(n);
        for(int k=0;k<combinations;++k) {
            int v=k; for(int i=0;i<n;++i){curve[i]=v%3;v/=3;}
            auto ranked=ssbm_oracle::ranked(curve);
            const bool expected=!ranked.empty() && ranked[0].second==n-1;
            require(mycv::detail::reverseLastWins(curve.data(),n)==expected,"reverse reduction equivalence");
        }
    }
    using mycv::detail::needsConsistency;
    require(needsConsistency(100,114,2,15),"14 percent ambiguous");
    require(!needsConsistency(100,115,2,15),"15 percent strict threshold");
    require(needsConsistency(0,0,2,15),"zero cost tie");
    require(!needsConsistency(0,1,2,15),"unique zero cost");
    require(!needsConsistency(10,10,-1,15),"no competing minimum");
}
static void checkMatcher()
{
    // Exact configured counts: the true shift lies in the formerly
    // discarded final 8 candidates, or at the last valid left-border center.
    cv::Mat l(96,320,CV_8UC1),r(96,320,CV_8UC1);
    fill(l,r,0);
    for(const auto& spec:std::vector<std::array<int,3>>{{120,119,200},{8,7,50},{120,5,12}}) {
        int count=spec[0],shift=spec[1],x=spec[2];
        r.setTo(cv::Scalar(123));
        l(cv::Rect(shift,0,l.cols-shift,l.rows)).copyTo(r(cv::Rect(0,0,l.cols-shift,l.rows)));
        const std::vector<cv::KeyPoint> pts{{float(x),48.f,1.f},{7.f,48.f,1.f},{0.f,48.f,1.f}};
        SparseStereoBM bm(15,count,false);
        std::vector<float> actual;
        bm(l,r,pts,actual,0);
        const auto expected=ssbm_oracle::match(l,r,pts,15,count,false);
        require(expected[0]==-float(shift),"exact-range test fixture");
        require(actual==expected,"exact-range matcher");
        require(actual[1]==FLT_MAX && actual[2]==FLT_MAX,"no discriminatory minimum at boundary");
        if(mycv::cpuHasAVX2()) { bm.sampleCorrelationSAD_AVX2(l,r,pts,actual,15,false); require(actual==expected,"AVX2 direct matcher"); }
        if(mycv::cpuHasAVX512()) { bm.sampleCorrelationSAD_AVX512(l,r,pts,actual,15,false); require(actual==expected,"AVX512 direct matcher"); }
    }
    l.setTo(cv::Scalar(42)); r.setTo(cv::Scalar(42));
    SparseStereoBM flat(15,120,true);
    std::vector<float> actual;
    const std::vector<cv::KeyPoint> pts{{180.f,48.f,1.f}};
    flat(l,r,pts,actual,0);
    require(actual.size()==1 && actual[0]==FLT_MAX,"flat curve must be rejected");
    fill(l,r,0);
    std::vector<cv::KeyPoint> grid;
    for(int y:{7,16,32,48,80,88}) for(int x:{7,8,16,31,80,119,127,128,200,312})
        grid.emplace_back(float(x),float(y),1.f);
    for(bool pre:{false,true}) for(bool sub:{false,true}) {
        const auto a=pre?ssbm_oracle::prefilter(l):l;
        const auto b=pre?ssbm_oracle::prefilter(r):r;
        const auto expected=ssbm_oracle::match(a,b,grid,15,120,sub);
        SparseStereoBM bm(15,120,sub);
        bm(l,r,grid,actual,pre);
        require(actual==expected,"independent end-to-end matcher oracle");
        bm.sampleCorrelationSAD(a,b,grid,actual,15,sub);
        require(actual==expected,"sequential matcher oracle");
        if(mycv::cpuHasAVX2()) {bm.sampleCorrelationSAD_AVX2(a,b,grid,actual,15,sub);require(actual==expected,"direct AVX2 oracle");}
        if(mycv::cpuHasAVX512()) {bm.sampleCorrelationSAD_AVX512(a,b,grid,actual,15,sub);require(actual==expected,"direct AVX512 oracle");}
    }
}
static void checkFiltered(const std::vector<Backend>& backends)
{
    // Worst-case bounded SAD and independent oracle at the critical 31x31
    // limit, plus raw contrast beyond 65535 and the 33x33 generic fallback.
    for(int ws:{15,17,21,31,33}) {
        const int h=ws/2,W=ws+160,H=ws+4;
        cv::Mat a(H,W,CV_8UC1),b(H,W,CV_8UC1);
        for(int pattern:{0,1,2}) {
            fill(a,b,pattern);
            if(pattern==1) b.setTo(cv::Scalar(62));
            else if(pattern==2) {a.setTo(cv::Scalar(31)); b.setTo(cv::Scalar(31));}
            else {for(int y=0;y<H;++y) for(int x=0;x<W;++x){a.ptr<uchar>(y)[x]%=63;b.ptr<uchar>(y)[x]%=63;}}
            for(auto k:backends) {
#if SSBM_FILTERED_SAD_AVX2 && defined(SSBM_USE_AVX2)
                if(std::strcmp(k.name,"avx2")==0) k.sad=&mycv::detail::filteredSadAvx2;
#endif
#if SSBM_FILTERED_SAD_AVX512 && defined(SSBM_USE_AVX512)
                if(std::strcmp(k.name,"avx512")==0) k.sad=&mycv::detail::filteredSadAvx512;
#endif
                for(int count:{1,7,8,15,16,24,31,32,64,120,128,136}) {
                    checkSad({k},a,b,h,h,h+count-1,ws,count);
                    const int start=W-h-count;
                    checkSad({k},a,b,H-h-1,start,start,ws,count);
                }
            }
        }
    }
    // End-to-end provenance: raw 0..255 is never granted the narrow bound;
    // actual prefilter outputs and all result modes must match independent oracle.
    cv::Mat l(96,320,CV_8UC1),r(96,320,CV_8UC1); fill(l,r,0);
    std::vector<cv::KeyPoint> pts;
    for(int y:{16,32,48,79}) for(int x:{16,21,31,80,120,200,303})
        pts.emplace_back(float(x),float(y),1.f);
    for(int ws:{17,21,31,33}) for(bool sub:{false,true}) for(bool pre:{false,true}) {
        SparseStereoBM bm(ws,120,sub); std::vector<float> got;
        const auto a=pre?ssbm_oracle::prefilter(l):l, b=pre?ssbm_oracle::prefilter(r):r;
        bm(l,r,pts,got,pre);
        require(got==ssbm_oracle::match(a,b,pts,ws,120,sub),"bounded matcher oracle");
        bm.sampleCorrelationSAD(l,r,pts,got,ws,sub);
        require(got==ssbm_oracle::match(l,r,pts,ws,120,sub),"direct raw matcher remains generic");
    }
    // The internal selector's public/raw path must never choose bounded SAD.
    for(int ws:{15,17,31,33}) {
        const auto raw=mycv::detail::selectMatcherKernels(false,ws);
        require(raw.sad==backends.back().sad,"raw kernel provenance");
        const auto trusted=mycv::detail::selectMatcherKernels(true,ws);
        Sad expected=raw.sad;
        if(ws>15 && ws<=31) {
#if SSBM_FILTERED_SAD_AVX2 && defined(SSBM_USE_AVX2)
            if(std::strcmp(backends.back().name,"avx2")==0) expected=&mycv::detail::filteredSadAvx2;
#endif
#if SSBM_FILTERED_SAD_AVX512 && defined(SSBM_USE_AVX512) && SSBM_AVX512_SAD_VARIANT == 2 && !SSBM_SAD_FIXED512
            if(std::strcmp(backends.back().name,"avx512")==0) expected=&mycv::detail::filteredSadAvx512;
#endif
        }
        require(trusted.sad==expected,"bounded selector provenance");
    }
}
static void regression(const std::vector<Backend>& backends)
{
    for(const auto& k:backends) std::printf("testing backend=%s\n",k.name);
    printVariants();
    checkMinima();
    checkMatcher();
    checkFiltered(backends);
    // Exercise stack capacity boundary and heap fallback, plus changing
    // effective ranges within a single matcher invocation.
    for(int range:{248,256,264,512}) {
        cv::Mat l(48,640,CV_8UC1),r(48,640,CV_8UC1); fill(l,r,0);
        std::vector<cv::KeyPoint> pts;
        for(int x:{7,8,22,250,262,300,519,632,633,8,519})
            pts.emplace_back(float(x),24.f,1.f);
        for(bool sub:{false,true}) {
            SparseStereoBM bm(15,range,sub); std::vector<float> actual;
            const auto expected=ssbm_oracle::match(l,r,pts,15,range,sub);
            bm(l,r,pts,actual,0); require(actual==expected,"scratch boundary oracle");
            // Explicit internal scalar path: scalar initializes its own SAD
            // accumulator even when the caller skips redundant clearing.
            actual.assign(pts.size(),FLT_MAX);
            mycv::detail::matchRange(l,r,pts,actual,15,sub,range,0,pts.size(),
                {&SparseStereoBM::computeSADvector,&SparseStereoBM::computeSubpixelDisparity});
            require(actual==expected,"scalar scratch boundary oracle");
            bm.sampleCorrelationSAD_AVX2(l,r,pts,actual,15,sub);
            require(actual==expected,"AVX2 high-level direct/fallback oracle");
            bm.sampleCorrelationSAD_AVX512(l,r,pts,actual,15,sub);
            require(actual==expected,"AVX512 high-level direct/fallback oracle");
            bm(l,r,{},actual,0); require(actual.empty(),"empty matcher");
        }
    }
#ifdef SSBM_AVX512_SAD_VARIANT
    std::printf("avx512_sad_variant=%d (0=LEGACY,1=TAILS,2=FULL)\n",SSBM_AVX512_SAD_VARIANT);
#endif
    for(int ws:{1,3,5,7,9,15,17,21,31,33,255,257}) {
        const int h=ws/2, H=ws+4, W=ws+160;
        for(int strided:{0,1}) {
            cv::Mat pa(H,W+(strided?13:0),CV_8UC1), pb(H,W+(strided?13:0),CV_8UC1);
            cv::Mat a=pa(cv::Rect(strided?3:0,0,W,H)), b=pb(cv::Rect(strided?5:0,0,W,H));
            for(int pattern:{0,1,2}) {
                fill(a,b,pattern);
                for(int range:{1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,48,64,80,96,112,120,128,136,144}) {
                    if(ws>=255 && range!=16) continue;
                    // Main path at left boundary, with exact 16..128 candidates.
                    checkSad(backends,a,b,h,h,h+range-1,ws,range);
                    // Exactly five spare readable bytes: last fast-path load
                    // may end at the allocation boundary on the final row.
                    checkSad(backends,a,b,H-h-1,W-h-range-5,W-h-6,ws,range);
                    // Last row and last logical pixel: catches hidden SIMD overreads.
                    int start=W-h-range;
                    checkSad(backends,a,b,H-h-1,start,start+range/2,ws,range);
                    // Reverse-style feature to the left of the SIMD tail.
                    checkSad(backends,a,b,H-h-1,start,start,ws,range);
                }
            }
        }
    }
    for(int w:{8,16,24,32}) {
        int side=2*w+1;
        for(int strided:{0,1}) {
            cv::Mat pa(side,side+(strided?11:0),CV_8UC1), pb(side,side+(strided?11:0),CV_8UC1);
            cv::Mat a=pa(cv::Rect(strided?1:0,0,side,side)), b=pb(cv::Rect(strided?3:0,0,side,side));
            for(int pattern:{0,1,2}) {
                fill(a,b,pattern);
                checkSub(backends,a,b,w,w,w,0);
                checkSub(backends,a,b,w,w,w,w/2);
            }
            for(const auto& k:backends) {
                std::array<unsigned short,56> scratch{};
                float disp=float(w+1);
                k.sub(a,b,w,w,w,0,disp,scratch.data());
                require(disp==float(w+1),std::string(k.name)+" unsafe right footprint must skip refinement");
            }
        }
    }
    cv::Mat interior(96,128,CV_8UC1), other(96,128,CV_8UC1);
    for(int pattern:{0,1,2}) {
        fill(interior,other,pattern);
        for(int w:{8,16,24,32}) {
            checkSub(backends,interior,other,48,64,w,8);
            // Shift the reference so its final interpolated neighbor is
            // exactly the final logical byte. Partial windows must not
            // require padding (legacy path uses the scalar boundary fallback).
            const int edgeDisp=64-w/2+1+w-(other.cols-1);
            checkSub(backends,interior,other,48,64,w,edgeDisp);
        }
    }
    for(int w:{1,2,8,9,10,17,18,31,32,33,34,63,65,127,640}) {
        for(int h:{1,2,3,6,7}) {
            cv::Mat parent(h,w+9,CV_8UC1),other(h,w,CV_8UC1);
            cv::Mat img=parent(cv::Rect(2,0,w,h));
            for(int pattern:{0,1,2}) {
                fill(img,other,pattern);
                for(int ftzero:{0,1,31,63,127,128,255}) checkSobel(backends,img,ftzero);
            }
        }
    }
    // All seven costs can exceed 65535; a modulo minimum must not win.
    interior.setTo(cv::Scalar(0));
    for(int y=0;y<other.rows;++y) for(int x=0;x<other.cols;++x)
        other.ptr<uchar>(y)[x]=static_cast<uchar>(180+(x*19+y*7)%76);
    for(int w:{24,32}) checkSub(backends,interior,other,48,64,w,8);
    // This fixture straddles 2*65536: wrapped and full-cost winners differ.
    for(int y=0;y<other.rows;++y) for(int x=0;x<other.cols;++x)
        other.ptr<uchar>(y)[x]=static_cast<uchar>(90+(x*19+y*7)%76);
    const auto costs=subOracle(interior,other,48,64,32,8);
    int fullBest=6, wrappedBest=6;
    for(int i=0;i<6;++i) {
        if(costs[i]<costs[fullBest]) fullBest=i;
        if((costs[i]&65535u)<(costs[wrappedBest]&65535u)) wrappedBest=i;
    }
    require(fullBest==6 && wrappedBest==2,"full and wrapped fixture must choose different minima");
    checkSub(backends,interior,other,48,64,32,8);
    cv::Mat a(40,160,CV_8UC1), b(40,160,CV_8UC1); fill(a,b,0);
    for(const auto& k:backends) {
        unsigned out[16]{}; unsigned short scratch[16]{};
        bool rejected=false;
        try { k.sad(a,b,20,10,25,25,259,out,scratch); } catch(const cv::Exception&) { rejected=true; }
        require(rejected,std::string(k.name)+" invalid window was not rejected");
    }
    // Public matcher must reject keypoints whose integer SAD footprint is outside.
    SparseStereoBM bm(15,64,false);
    std::vector<cv::KeyPoint> pts{{0.f,20.f,1.f},{50.f,0.f,1.f},{159.f,20.f,1.f},{50.f,39.f,1.f}};
    std::vector<float> d; bm(a,b,pts,d,0);
    require(d.size()==pts.size(),"matcher output size");
    for(float v:d) require(v==FLT_MAX,"invalid keypoint not rejected");
    // Operator must consume the prefilter result for both sequential and TBB.
    cv::Mat fl,fr;
    backends.back().pref(a,fl,31); backends.back().pref(b,fr,31);
    std::vector<cv::KeyPoint> interiorPts{{50.f,20.f,1.f},{80.f,20.f,1.f},{120.f,20.f,1.f}};
    std::vector<float> actual,expected;
    bm(a,b,interiorPts,actual,1);
    bm(fl,fr,interiorPts,expected,0);
    require(actual==expected,"prefiltered operator must match explicit prefilter");
    std::puts("SIMD regression passed (full-precision subpixel selection)");
}

static int bench(const std::vector<Backend>& backends,int argc,char** argv)
{
    if(argc!=7 && argc!=8) throw std::runtime_error("usage: simd_baseline --bench sad|sad-pre|subpixel|sobel|matcher|matcher-sub|matcher-pre|matcher-sub-pre scalar|sse2|avx2|avx512 window range passes [placement_range]");
    std::string mode=argv[2], name=argv[3];
#ifdef HAVE_TBB
    std::unique_ptr<tbb::global_control> concurrency;
    if(const char* env=std::getenv("SSBM_BENCH_THREADS")) {
        int cap=std::stoi(env);
        require(cap>=1 && cap<=256,"invalid TBB thread cap");
        concurrency=std::make_unique<tbb::global_control>(tbb::global_control::max_allowed_parallelism,static_cast<std::size_t>(cap));
    }
    std::printf("tbb_concurrency_cap=%zu (limit, not observed active workers)\n",
        tbb::global_control::active_value(tbb::global_control::max_allowed_parallelism));
#endif
    int ws=std::stoi(argv[4]), range=std::stoi(argv[5]), passes=std::stoi(argv[6]);
    require(range>=1 && range<=256 && passes>0 && passes<=10000,"invalid range/passes");
    auto it=std::find_if(backends.begin(),backends.end(),[&](const Backend& k){return name==k.name;});
    if(it==backends.end()) { std::fprintf(stderr,"SKIP: requested backend %s unavailable\n",name.c_str()); return 77; }
    Backend k=*it;
    const bool sadMode=mode=="sad" || mode=="sad-pre";
    const bool matcher=mode=="matcher" || mode=="matcher-sub" || mode=="matcher-pre" || mode=="matcher-sub-pre";
    const bool subMode=mode=="matcher-sub" || mode=="matcher-sub-pre";
    const bool preMode=mode=="matcher-pre" || mode=="matcher-sub-pre";
    const char* profileEnv=std::getenv("SSBM_BENCH_PROFILE");
    const bool profileRequested=profileEnv && std::strcmp(profileEnv,"1")==0;
#if SSBM_MATCHER_PROFILE && !defined(HAVE_TBB)
    require(!profileRequested || matcher,"profile requires a matcher benchmark mode");
    mycv::detail::ProfileData profile;
#else
    require(!profileRequested,"profile requires SSBM_MATCHER_PROFILE=ON and USE_TBB=OFF");
#endif
    std::printf("matcher_profile_build=%d profile_requested=%d\n",SSBM_MATCHER_PROFILE,int(profileRequested));
    require(sadMode || mode=="subpixel" || mode=="sobel" || matcher,"invalid mode");
    if(mode=="subpixel") require(ws>=8 && ws<=32 && ws%8==0,"invalid subpixel window");
    else if(mode!="sobel") require(ws>0 && ws<=257 && ws%2==1,"invalid SAD window");
    constexpr int W=640,H=480,N=1000;
    cv::Mat a(H,W,CV_8UC1),b(H,W,CV_8UC1),filtered;
    fill(a,b,0);
    // Deterministic shifted region and independent background. Fixed across runs.
    for(int y=0;y<H;++y)
        for(int x=0;x<W-8;++x)
            if((x/40+y/40)%3==0) b.ptr<uchar>(y)[x]=a.ptr<uchar>(y)[x+8];
    const int placement=argc==8?std::stoi(argv[7]):range;
    require(placement>=range && placement<=256,"invalid placement range");
    const int margin=std::max(40,ws/2+1), xmin=placement+margin;
    require(xmin<W-margin && 2*margin<H,"workload too large");
    std::vector<cv::KeyPoint> pts; pts.reserve(N);
    Rng rng;
    for(int i=0;i<N;++i) pts.emplace_back(float(xmin+rng.next()%(W-margin-xmin)),float(margin+rng.next()%(H-2*margin)),1.f);
    std::vector<unsigned> sad(range);
    std::vector<unsigned short> scratch(range);
    std::array<unsigned short,56> sub{};
    std::vector<float> disps;
    require(!matcher || range%8==0,"matcher range must be a multiple of 8");
    SparseStereoBM bm(sadMode||matcher?ws:15,(range+7)&~7,subMode);
    if(matcher) {
        require(name!="scalar","matcher does not expose a forced scalar backend");
        // The selection is process-local and never enables unsupported ISA state.
        setenv("SSBM_FORCE_AVX2",name=="avx2"?"1":"0",1);
        setenv("SSBM_FORCE_AVX512",name=="avx512"?"1":"0",1);
        const char* actual=mycv::cpuHasAVX512()?"avx512":mycv::cpuHasAVX2()?"avx2":mycv::cpuHasSSE2()?"sse2":"scalar";
        require(name==actual,"matcher backend mismatch");
    }
    if(mode=="sad-pre") {
        cv::Mat fa,fb;
        k.pref(a,fa,31); k.pref(b,fb,31); a=fa; b=fb;
        if(ws>15 && ws<=31) {
#if SSBM_FILTERED_SAD_AVX2 && defined(SSBM_USE_AVX2)
            if(name=="avx2") k.sad=&mycv::detail::filteredSadAvx2;
#endif
#if SSBM_FILTERED_SAD_AVX512 && defined(SSBM_USE_AVX512)
            if(name=="avx512" && SSBM_AVX512_SAD_VARIANT==2 && !SSBM_SAD_FIXED512) k.sad=&mycv::detail::filteredSadAvx512;
#endif
        }
    }
    if(sadMode) {
        auto p=pts[0].pt; int x=int(p.x),y=int(p.y);
        checkSad({k},a,b,y,x-range+1,x,ws,range);
    } else if(mode=="subpixel") {
        auto p=pts[0].pt; checkSub({k},a,b,int(p.y),int(p.x),ws,8);
    }
    std::printf("mode=%s actual_backend=%s size=%dx%d points=%d window=%d range_arg=%d passes=%d seed=987654321 tbb=%d\n",mode.c_str(),k.name,W,H,N,ws,range,passes,
#ifdef HAVE_TBB
                1
#else
                0
#endif
    );
#ifdef SSBM_AVX512_SAD_VARIANT
    std::printf("avx512_sad_variant=%d (0=LEGACY,1=TAILS,2=FULL)\n",SSBM_AVX512_SAD_VARIANT);
#endif
    printVariants();
    std::printf("placement_range=%d\n",placement);
    if(sadMode || matcher) {
        const auto selected=matcher?mycv::detail::selectMatcherKernels(preMode,ws).sad:k.sad;
        bool bounded=false;
#if SSBM_FILTERED_SAD_AVX2 && defined(SSBM_USE_AVX2)
        bounded |= selected==&mycv::detail::filteredSadAvx2;
#endif
#if SSBM_FILTERED_SAD_AVX512 && defined(SSBM_USE_AVX512)
        bounded |= selected==&mycv::detail::filteredSadAvx512;
#endif
        (void)selected;
        std::printf("bounded_sad_selected=%d (entry selection; edge/partial fallback possible)\n",int(bounded));
    }
    if(mode=="sobel") checkSobel({k},a,31);
    std::uint64_t checksum=0;
    auto run=[&] {
        if(sadMode) {
            for(const auto& p:pts) {
                int x=int(p.pt.x),y=int(p.pt.y);
                k.sad(a,b,y,x-range+1,x,x,ws,sad.data(),scratch.data());
                checksum+=sad[0]+sad[range-1];
            }
        } else if(mode=="subpixel") {
            for(const auto& p:pts) {
                float d=8; k.sub(a,b,int(p.pt.y),int(p.pt.x),ws,0,d,sub.data());
                checksum+=sub[0]+sub[48]+static_cast<unsigned>(d*4);
            }
        } else if(mode=="sobel") {
            k.pref(a,filtered,31);
        } else {
#if SSBM_MATCHER_PROFILE && !defined(HAVE_TBB)
            if(profileRequested) {
                // Same selected kernels and shared range loop as operator().
                // Sequential diagnostic replay only; no public API or TBB timers.
                cv::Mat left=a,right=b;
                if(preMode) {
                    mycv::detail::StageTimer timer(&profile,mycv::detail::ProfileStage::Prefilter);
                    cv::Mat fl,fr;
                    k.pref(a,fl,31); k.pref(b,fr,31);
                    left=fl; right=fr;
                }
                const auto kernels=mycv::detail::selectMatcherKernels(preMode,ws);
                disps.clear(); disps.resize(pts.size());
                mycv::detail::matchRange(left,right,pts,disps,ws,subMode,range,0,pts.size(),kernels,&profile);
            } else
#endif
                bm(a,b,pts,disps,preMode);
            for(float d:disps) if(d<FLT_MAX) checksum+=1+static_cast<unsigned>(std::abs(d)*4);
        }
    };
    run(); run(); checksum=0;
#if SSBM_MATCHER_PROFILE && !defined(HAVE_TBB)
    profile={}; // exclude warmups
#endif
    auto start=std::chrono::steady_clock::now();
    for(int i=0;i<passes;++i) run();
    double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()/passes;
    // Full-image FNV-1a outside the timed section (old single-pixel witness was weak).
    if(mode=="sobel") {
        checksum=14695981039346656037ull;
        for(int y=0;y<filtered.rows;++y) for(int x=0;x<filtered.cols;++x) {
            checksum^=filtered.ptr<uchar>(y)[x]; checksum*=1099511628211ull;
        }
    }
    unsigned valid=0; for(float d:disps) if(d<FLT_MAX) ++valid;
    if(matcher) {
        ssbm_oracle::Counts counts;
        const auto l=preMode?ssbm_oracle::prefilter(a):a;
        const auto r=preMode?ssbm_oracle::prefilter(b):b;
        const auto expected=ssbm_oracle::match(l,r,pts,ws,range,subMode,&counts);
        require(disps==expected,"benchmark matcher independent oracle");
#if SSBM_MATCHER_PROFILE && !defined(HAVE_TBB)
        if(profileRequested) {
            using namespace mycv::detail;
            std::vector<float> regular;
            bm(a,b,pts,regular,preMode);
            require(regular==disps,"profile replay must equal public matcher");
            const auto calls=[&](ProfileStage stage){return profile.at(stage).calls;};
            require(calls(ProfileStage::ForwardSad)==std::uint64_t(passes)*counts.searched,"profile forward count");
            require(calls(ProfileStage::ForwardMinimum)==calls(ProfileStage::ForwardSad),"profile forward minimum count");
            require(calls(ProfileStage::ReverseSad)==std::uint64_t(passes)*counts.reverse,"profile reverse count");
            require(calls(ProfileStage::ReverseMinimum)==calls(ProfileStage::ReverseSad),"profile reverse minimum count");
            require(calls(ProfileStage::Prefilter)==(preMode?std::uint64_t(passes):0),"profile prefilter count");
            require(calls(ProfileStage::Subpixel)==(subMode?std::uint64_t(passes)*valid:0),"profile subpixel count");
            const char* stages[]={"prefilter","forward_sad","forward_minimum","reverse_sad","reverse_minimum","subpixel"};
            double sum=0.0;
            for(std::size_t i=0;i<profile.samples.size();++i) {
                const auto& q=profile.samples[i];
                const double stageMs=double(q.nanoseconds)/1e6/passes;
                sum+=stageMs;
                std::printf("profile_stage=%s ms_per_pass=%.6f calls_per_pass=%.3f\n",
                    stages[i],stageMs,double(q.calls)/passes);
            }
            // Empty scope calibration reports the observer cost, not a
            // correction to subtract blindly from the measured stages.
            constexpr int calibrationCalls=100000;
            ProfileData calibration;
            const auto begin=std::chrono::steady_clock::now();
            for(int i=0;i<calibrationCalls;++i) { StageTimer timer(&calibration,ProfileStage::ForwardSad); }
            const auto wall=std::chrono::duration<double,std::nano>(std::chrono::steady_clock::now()-begin).count();
            std::printf("profile_sum_ms=%.6f unassigned_wall_ms=%.6f empty_scope_wall_ns=%.2f empty_scope_measured_ns=%.2f\n",
                sum,ms-sum,wall/calibrationCalls,
                double(calibration.at(ProfileStage::ForwardSad).nanoseconds)/calibrationCalls);
        }
#endif
        std::printf("oracle_searched=%u oracle_no_minimum=%u oracle_reverse=%u oracle_reverse_rejected=%u\n",
                    counts.searched,counts.noMinimum,counts.reverse,counts.rejectedReverse);
    }
    std::printf("ms_per_pass=%.6f checksum=%llu valid=%u\n",ms,static_cast<unsigned long long>(checksum),valid);
    return 0;
}
int main(int argc,char** argv)
{
    try {
        auto backends=available();
        if(argc==1) { regression(backends); return 0; }
        if(std::string(argv[1])=="--bench") return bench(backends,argc,argv);
        throw std::runtime_error("unknown arguments");
    } catch(const std::exception& e) { std::fprintf(stderr,"FAIL: %s\n",e.what()); return 1; }
}
