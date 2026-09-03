#ifndef SSBM_SIMD_KERNELS_H
#define SSBM_SIMD_KERNELS_H

/* Internal: per-backend kernel entry points and backend tables, used by
 * dispatch.cpp and by the wider backends (the AVX-512 subpixel kernel
 * aliases the AVX2 one, see docs/SIMD-EXTENSION-CONCEPT.md §5.2). */

#include "sparse_sbm/simd_dispatch.h"

namespace ssbm_simd
{

/* SSE2 backend (always compiled; reference implementation) */
void sad_vector_sse2(const cv::Mat& img_feat, const cv::Mat& img_ref,
	const int mrow, const int i_start, const int i_end, const int i_feat,
	const int sad_ws, unsigned int* sad32, unsigned short* sad16);
void subpixel_sse2(const cv::Mat& img_l, const cv::Mat& img_r,
	const int mrow, const int i_feat, int ipl_ws, const unsigned int sad_min,
	float& dispval, unsigned short* sad16);
void prefilter_sse2(const cv::Mat& src, cv::Mat& dst, int ftzero);
extern const Ops ops_sse2;

#ifdef SSBM_HAVE_AVX2
/* AVX2 backend */
void sad_vector_avx2(const cv::Mat& img_feat, const cv::Mat& img_ref,
	const int mrow, const int i_start, const int i_end, const int i_feat,
	const int sad_ws, unsigned int* sad32, unsigned short* sad16);
void subpixel_avx2(const cv::Mat& img_l, const cv::Mat& img_r,
	const int mrow, const int i_feat, int ipl_ws, const unsigned int sad_min,
	float& dispval, unsigned short* sad16);
void prefilter_avx2(const cv::Mat& src, cv::Mat& dst, int ftzero);
extern const Ops ops_avx2;
#endif

#ifdef SSBM_HAVE_AVX512
/* AVX-512 backend (subpixel aliases subpixel_avx2) */
void sad_vector_avx512(const cv::Mat& img_feat, const cv::Mat& img_ref,
	const int mrow, const int i_start, const int i_end, const int i_feat,
	const int sad_ws, unsigned int* sad32, unsigned short* sad16);
void prefilter_avx512(const cv::Mat& src, cv::Mat& dst, int ftzero);
extern const Ops ops_avx512;
#endif

} // namespace ssbm_simd

#endif // SSBM_SIMD_KERNELS_H
