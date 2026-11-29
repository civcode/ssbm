#pragma once
#include "SparseStereoBM.h"
#ifndef SSBM_MATCHER_PROFILE
#define SSBM_MATCHER_PROFILE 0
#endif
#if SSBM_MATCHER_PROFILE
#include "MatcherProfile.h"
#endif
#ifndef SSBM_MATCHER_SCRATCH
#define SSBM_MATCHER_SCRATCH 0
#endif
#ifndef SSBM_REVERSE_MINIMUM
#define SSBM_REVERSE_MINIMUM 1
#endif

#ifndef SSBM_FILTERED_SAD_AVX2
#define SSBM_FILTERED_SAD_AVX2 0
#endif
#ifndef SSBM_FILTERED_SAD_AVX512
#define SSBM_FILTERED_SAD_AVX512 0
#endif

namespace mycv { namespace detail {
using SadFn = void (*)(const cv::Mat&, const cv::Mat&, int, int, int, int, int, unsigned*, unsigned short*);
using SubpixelFn = void (*)(const cv::Mat&, const cv::Mat&, int, int, int, unsigned, float&, unsigned short*);
struct MatcherKernels { SadFn sad; SubpixelFn sub; };

// Internal only. Both images must originate from our ftzero=31 Sobel
// prefilter (or a test explicitly establishing 0..62). Not a public API.
// The caller must check CPU/OS capability before entering ISA-targeted code.
#if SSBM_FILTERED_SAD_AVX2 && defined(SSBM_USE_AVX2)
void filteredSadAvx2(const cv::Mat&, const cv::Mat&, int,int,int,int,int,unsigned*,unsigned short*);
#endif
#if SSBM_FILTERED_SAD_AVX512 && defined(SSBM_USE_AVX512)
void filteredSadAvx512(const cv::Mat&, const cv::Mat&, int,int,int,int,int,unsigned*,unsigned short*);
#endif
MatcherKernels selectMatcherKernels(bool trustedFiltered,int ws);
void matchRange(const cv::Mat& l,const cv::Mat& r,const std::vector<cv::KeyPoint>& pts,
                std::vector<float>& disparity,int ws,bool sub,int ndisp,
                std::size_t begin,std::size_t end,MatcherKernels kernels
#if SSBM_MATCHER_PROFILE
                ,ProfileData* profile=nullptr
#endif
                );
} }
