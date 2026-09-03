#ifndef SSBM_SIMD_DISPATCH_H
#define SSBM_SIMD_DISPATCH_H

/* Runtime SIMD dispatch for the SparseStereoBM kernels.
 *
 * The heavy kernels (SAD vector, subpixel SAD, X-Sobel prefilter) exist in
 * three backend variants (SSE2 / AVX2 / AVX-512), each compiled in its own
 * translation unit with the matching -m flags. The backend actually executed
 * is selected once per process:
 *
 *   1. SSBM_SIMD environment variable (sse2|avx2|avx512|auto, default auto)
 *   2. build-time force (SSBM_FORCE_SIMD CMake option)
 *   3. runtime CPU detection (CPUID)
 *
 * Selection honors both the compiled-in backends and the runtime CPU
 * capability, so a binary built on a fast machine can still run on an old
 * one (it simply dispatches to a narrower backend).
 *
 * All backends are contractually bit-exact: for a given input they must
 * produce byte-identical output. The SSE2 backend is the untouched original
 * code and serves as the regression reference.
 */

#include <opencv2/core.hpp>

namespace ssbm_simd
{

	enum class Backend { SSE2 = 0, AVX2 = 1, AVX512 = 2 };

	const char* to_string(Backend b);

	using SADvectorFn = void (*)(const cv::Mat& img_feat, const cv::Mat& img_ref,
		int mrow, int i_start, int i_end, int i_feat,
		int sad_ws, unsigned int* sad32, unsigned short* sad16);
	using SubpixelFn  = void (*)(const cv::Mat& img_l, const cv::Mat& img_r,
		int mrow, int i_feat, int ipl_ws, unsigned int sad_min,
		float& dispval, unsigned short* sad16);
	using PrefilterFn = void (*)(const cv::Mat& src, cv::Mat& dst, int ftzero);

	struct Ops
	{
		Backend backend;
		SADvectorFn computeSADvector;
		SubpixelFn  computeSubpixelDisparity;
		PrefilterFn prefilterXSobel;
	};

	/* Highest backend this CPU supports (pure capability check; ignores which
	 * backends were compiled into this binary). */
	Backend detect();

	/* The backend in effect for this process (see selection order above).
	 * Resolved once, thread-safe afterwards (read-only), safe to call from
	 * TBB parallel bodies. */
	const Ops& ops();

	/* Test/diagnostic hook (bench, cross-backend equivalence tests): switch
	 * the process-wide backend immediately. Returns the effective table
	 * (which may be the previous one if the requested backend is not
	 * compiled in or the CPU lacks the features). Only call before starting
	 * (parallel) work, not from inside a parallel region. */
	const Ops& use_backend(Backend b);

} // namespace ssbm_simd

#endif // SSBM_SIMD_DISPATCH_H
