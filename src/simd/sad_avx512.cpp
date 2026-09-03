/* AVX-512 backend: SAD vector kernel (512-bit).
 *
 * 64 elements/iter main loop + 32-wide (AVX2) + 16-wide (SSE2) tails.
 * drange is always a multiple of 16 (the driver rounds dmax down to 16),
 * so drange%64 is in {0,16,32,48} and the tail runs at most two steps.
 *
 * AVX-512 changes in the inner loop: the same 64-byte accumulation with a
 * single aligned 512-bit load/add/store instead of two 128-bit halves. The
 * epi8 abs idiom (adds_epu8/subs_epu8 pair) is unchanged - note that
 * _mm512_abs_epi8(_mm512_sub_epi8()) is NOT equivalent for byte differences
 * > 127 (e.g. 250-0), so the clamping idiom must be kept. Same 16-bit
 * accumulation and same overflow-flush structure as the SSE2 reference ->
 * bit-exact.
 *
 * Note: deliberately avoids intrinsics whose signatures differ between
 * compiler vendors (e.g. _mm512_cvtepu8_epi16 takes __m256i on GCC but
 * __m128i on Intel/Clang, and _mm512_extracti128_si512 is unavailable on
 * GCC) - only AVX-512F/BW/CD/VL basics are used here.
 *
 * The subpixel kernel is aliased to the AVX2 implementation on purpose:
 * ipl_ws is at most 32 (< 64), so a 512-bit subpixel kernel would be
 * almost entirely tail code for no gain (see concept doc §5.2).
 */
#include "sparse_sbm/simd_dispatch.h"
#include "simd_kernels.h"

#include <immintrin.h>
#include <climits>
#include <cstdlib>
#include <cstring>

namespace ssbm_simd
{

	namespace {

	/* Add one 8-element diff half (low or high 8 bytes of a 16-byte epi8
	 * chunk) to the 8-slot epi16 accumulator at sad16+base - the exact
	 * (proven-correct) 128-bit accumulation shape of the reference kernel.
	 * _mm256/_mm512_unpacklo/hi_epi8 only span the low 8 bytes of each
	 * 128-bit lane (Intel Intrinsics Guide), so wide diffs are fed to this
	 * helper chunk-wise. */
	inline void acc8(unsigned short* base, __m128i d, bool hi, __m128i z)
	{
		__m128i e = hi ? _mm_unpackhi_epi8(d, z) : _mm_unpacklo_epi8(d, z);
		__m128i acc = _mm_load_si128((__m128i*)base);
		_mm_store_si128((__m128i*)base, _mm_add_epi16(acc, e));
	}

	} // namespace

	void sad_vector_avx512(const cv::Mat& img_feat, const cv::Mat& img_ref, const int mrow, const int i_start, const int i_end, const int i_feat, const int sad_ws, unsigned int* sad32, unsigned short* sad16)
	{
		int wsh = sad_ws/2;
		int nloops;
		int drange = abs(i_end-i_start)+1;
		int h_shift = abs(i_feat-i_start);

		int max_sad = sad_ws*sad_ws*255;
		bool overflow_possible = false;
		if(max_sad>USHRT_MAX) overflow_possible = true;

		bool coppied_sad16 = false;

		memset(sad16, 0, drange*sizeof(ushort));

		nloops=0;
		for(int m=mrow-wsh; m<=mrow+wsh; m++)	//rows
		{
			const uchar* ptr_ref = img_ref.ptr<uchar>(m);
			const uchar* ptr_feat = img_feat.ptr<uchar>(m);

			for(int n=i_start-wsh; n<=i_start+wsh; n++)	//cols
			{
				__m512i v_feat = _mm512_set1_epi8((char)(*(ptr_feat+n+h_shift)));
				__m256i v_feat_256 = _mm512_castsi512_si256(v_feat);
				__m128i v_feat_128 = _mm256_castsi256_si128(v_feat_256);
				__m128i z128 = _mm_setzero_si128();

				int d = 0;
				for(; d+64<=drange; d+=64)
				{
					__m512i v_ref = _mm512_loadu_si512(ptr_ref+n+d);
					__m512i diff  = _mm512_adds_epu8(_mm512_subs_epu8(v_ref,v_feat),_mm512_subs_epu8(v_feat,v_ref));

					acc8(sad16+d+0,  _mm512_castsi512_si128(diff),            false, z128);
					acc8(sad16+d+8,  _mm512_castsi512_si128(diff),            true,  z128);
					acc8(sad16+d+16, _mm512_extracti32x4_epi32(diff, 1),      false, z128);
					acc8(sad16+d+24, _mm512_extracti32x4_epi32(diff, 1),      true,  z128);
					acc8(sad16+d+32, _mm512_extracti32x4_epi32(diff, 2),      false, z128);
					acc8(sad16+d+40, _mm512_extracti32x4_epi32(diff, 2),      true,  z128);
					acc8(sad16+d+48, _mm512_extracti32x4_epi32(diff, 3),      false, z128);
					acc8(sad16+d+56, _mm512_extracti32x4_epi32(diff, 3),      true,  z128);
				}
				/* 32-wide AVX2 tail (drange%64 can be 32 or 48) */
				for(; d+32<=drange; d+=32)
				{
					__m256i v_ref = _mm256_loadu_si256((const __m256i*)(ptr_ref+n+d));
					__m256i diff = _mm256_adds_epu8(_mm256_subs_epu8(v_ref,v_feat_256),_mm256_subs_epu8(v_feat_256,v_ref));

					acc8(sad16+d+0,  _mm256_castsi256_si128(diff), false, z128);
					acc8(sad16+d+8,  _mm256_castsi256_si128(diff), true,  z128);
					acc8(sad16+d+16, _mm256_extracti128_si256(diff,1), false, z128);
					acc8(sad16+d+24, _mm256_extracti128_si256(diff,1), true,  z128);
				}
				/* 16-wide SSE2 tail (drange%64 can be 16) */
				for(; d+16<=drange; d+=16)
				{
					__m128i v_ref = _mm_loadu_si128((__m128i*)(ptr_ref+n+d));
					__m128i diff = _mm_adds_epu8(_mm_subs_epu8(v_ref,v_feat_128),_mm_subs_epu8(v_feat_128,v_ref));

					__m128i sad_l = _mm_load_si128((__m128i*)(sad16 + d));
					__m128i sad_h = _mm_load_si128((__m128i*)(sad16 + d + 8));

					sad_l = _mm_add_epi16(sad_l, _mm_unpacklo_epi8(diff,z128));
					sad_h = _mm_add_epi16(sad_h, _mm_unpackhi_epi8(diff,z128));

					_mm_store_si128((__m128i*)(sad16 + d), sad_l);
					_mm_store_si128((__m128i*)(sad16 + d + 8), sad_h);
				}
				nloops++;
			}
			if(overflow_possible && ((nloops+sad_ws)*255>USHRT_MAX))
			{
				for(int i=0; i<drange; i++)
					sad32[i] += (unsigned int)sad16[i];
				memset(sad16, 0, drange*sizeof(ushort));
				nloops = 0;
				coppied_sad16 = true;
			}
		}

		if(!overflow_possible || (overflow_possible && !coppied_sad16))
		{
			for(int i=0; i<drange; i++)
			{
				sad32[i] = static_cast<unsigned int>(sad16[i]);
			}
		}
	}

	/* subpixel aliases the AVX2 kernel (see header comment); fall back to the
	 * SSE2 kernel in the (practically impossible) case that the AVX-512
	 * backend is compiled without the AVX2 one */
#if defined(SSBM_HAVE_AVX2)
	const Ops ops_avx512 = { Backend::AVX512, sad_vector_avx512, subpixel_avx2, prefilter_avx512 };
#else
	const Ops ops_avx512 = { Backend::AVX512, sad_vector_avx512, subpixel_sse2, prefilter_avx512 };
#endif

} // namespace ssbm_simd
