/* AVX2 backend: SAD vector + subpixel kernels (256-bit).
 *
 * Width-ports of the SSE2 reference kernels with the same loop invariants,
 * the same 16-bit accumulation/overflow-flush semantics and the same
 * iteration structure, so the results are bit-exact with the SSE2 backend
 * for a given input:
 *
 * - computeSADvector: 32 elements/iter main loop + one 16-wide (128-bit)
 *   tail. drange is always a multiple of 16 (dmax is rounded down to 16 by
 *   the driver), so the tail never runs more than once. The epi8 abs
 *   idiom (adds_epu8/subs_epu8 pair) is unchanged - AVX2 has no native
 *   8-bit absolute value.
 * - subpixel: 32 px/iter main loop + 16-wide SSE tail. One
 *   _mm256_sad_epu8 covers exactly the two 16-byte chunks the SSE kernel
 *   processed in two iterations, and its 16 16-bit results are lane-wise
 *   (8 per 128-bit half), so folding lo+hi epi16 yields the same 8 slot
 *   increments the SSE kernel accumulated - no cross-lane shuffles needed.
 *   16-bit addition wraps modulo 2^16 in every backend, and each slot
 *   receives the same values in the same order, hence bit-exactness.
 * - The scratch buffers (sad16) must be 64-byte aligned for the aligned
 *   256-bit loads/stores; the driver provides AlignedBuffer<>.
 */
#include "sparse_sbm/simd_dispatch.h"
#include "simd_kernels.h"

#include <immintrin.h>
#include <algorithm>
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
	 * 128-bit lane (Intel Intrinsics Guide), so wide diffs must be fed to
	 * this helper chunk-wise. */
	inline void acc8(unsigned short* base, __m128i d, bool hi, __m128i z)
	{
		__m128i e = hi ? _mm_unpackhi_epi8(d, z) : _mm_unpacklo_epi8(d, z);
		__m128i acc = _mm_load_si128((__m128i*)base);
		_mm_store_si128((__m128i*)base, _mm_add_epi16(acc, e));
	}

	} // namespace


	void sad_vector_avx2(const cv::Mat& img_feat, const cv::Mat& img_ref, const int mrow, const int i_start, const int i_end, const int i_feat, const int sad_ws, unsigned int* sad32, unsigned short* sad16)
	{
		int wsh = sad_ws/2;
		int nloops;
		int drange = abs(i_end-i_start)+1;
		int h_shift = abs(i_feat-i_start);

		int max_sad = sad_ws*sad_ws*255;
		/* large sad window size can cause overflow in sad[ushort] */
		bool overflow_possible = false;
		if(max_sad>USHRT_MAX) overflow_possible = true;

		bool coppied_sad16 = false;

		memset(sad16, 0, drange*sizeof(ushort));

		nloops=0;
		for(int m=mrow-wsh; m<=mrow+wsh; m++)	//rows
		{
			const uchar* ptr_ref = img_ref.ptr<uchar>(m); //points to start of current img row
			const uchar* ptr_feat = img_feat.ptr<uchar>(m);

			for(int n=i_start-wsh; n<=i_start+wsh; n++)	//cols
			{
				__m256i v_feat = _mm256_set1_epi8((char)(*(ptr_feat+n+h_shift)));
				__m128i v_feat_lo = _mm256_castsi256_si128(v_feat);
				__m128i z128 = _mm_setzero_si128();

				for(int d=0; d+32<=drange; d+=32)
				{
					__m256i v_ref = _mm256_loadu_si256((const __m256i*)(ptr_ref+n+d));
					__m256i diff = _mm256_adds_epu8(_mm256_subs_epu8(v_ref,v_feat),_mm256_subs_epu8(v_feat,v_ref));

					acc8(sad16+d+0,  _mm256_castsi256_si128(diff), false, z128);
					acc8(sad16+d+8,  _mm256_castsi256_si128(diff), true,  z128);
					acc8(sad16+d+16, _mm256_extracti128_si256(diff,1), false, z128);
					acc8(sad16+d+24, _mm256_extracti128_si256(diff,1), true,  z128);
				}
				/* 16-wide tail (drange is a multiple of 16, so at most one step) */
				for(int d=drange-(drange%32); d<drange; d+=16)
				{
					__m128i v_ref = _mm_loadu_si128((__m128i*)(ptr_ref+n+d));
					__m128i diff = _mm_adds_epu8(_mm_subs_epu8(v_ref,v_feat_lo),_mm_subs_epu8(v_feat_lo,v_ref));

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

	namespace {

	/* The 128-bit reference kernel accumulates via unpacklo/hi_epi64, which
	 * writes out_k + out_{k+4} into positions 0..3 of each 128-bit
	 * accumulator (positions 4..7 are never written and stay zero). A
	 * 32-byte _mm256_sad_epu8 step covers the two 16-byte chunks of two
	 * reference iterations, so the fold is: v8[k] = chunk1_out[k] +
	 * chunk2_out[k], then the same epi64 mapping. */
	void acc128_add(unsigned short* base, __m256i s)
	{
		__m128i v8 = _mm_add_epi16(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
		__m128i z = _mm_setzero_si128();
		__m128i d = _mm_add_epi16(_mm_unpacklo_epi64(v8, z), _mm_unpackhi_epi64(v8, z));
		__m128i acc = _mm_load_si128((__m128i*)base);
		_mm_store_si128((__m128i*)base, _mm_add_epi16(acc, d));
	}

	} // namespace

	void subpixel_avx2(const cv::Mat& img_l, const cv::Mat& img_r, const int mrow, const int i_feat, int ipl_ws, const unsigned int sad_min, float& dispval, unsigned short* sad16)
	{
		(void)sad_min;

		int max_ipl_ws;

		int ipl_ws_vec[4] = {i_feat>>3,mrow>>3,(img_l.cols-i_feat-1)>>3,(img_l.rows-mrow-1)>>3};
		max_ipl_ws = std::min(ipl_ws_vec[0],ipl_ws_vec[1]);
		max_ipl_ws = std::min(max_ipl_ws,ipl_ws_vec[2]);
		max_ipl_ws = std::min(max_ipl_ws,ipl_ws_vec[3]);
		max_ipl_ws = max_ipl_ws<<3;

		ipl_ws = std::min(ipl_ws,max_ipl_ws);
		int wsh = ipl_ws/2;
		int i_start = i_feat-wsh+1;

		if(ipl_ws>0)
		{
			memset(sad16, 0, 7*8*sizeof(ushort));

			for(int m=mrow-wsh+1; m<=mrow+wsh; m++)		//rows
			{
				const uchar* ptr_l = img_l.ptr<uchar>(m);
				const uchar* ptr_r = img_r.ptr<uchar>(m);

				int d = 0;
				/* 32-wide main loop: one _mm256_sad_epu8 per accumulator slot
				 * covers the two 16-byte chunks the SSE kernel processed in
				 * two iterations, so ipl_ws=32 needs one iteration (not two)
				 * and ipl_ws=24 falls through to the 16-wide tail exactly
				 * like the SSE kernel's two iterations. */
				for(; d+32<=ipl_ws; d+=32)
				{
					__m256i v_l = _mm256_loadu_si256((const __m256i*)(ptr_l+i_start+d));

					for(int n=-1; n<2; n++)	//left-right-middle
					{
						if(n==1)
						{/* no interpolation; take right image values directly */
							__m256i ipl_v = _mm256_loadu_si256((const __m256i*)(ptr_r+i_start-static_cast<int>(dispval)+d));
							acc128_add(sad16 + 8*(3*n+3), _mm256_sad_epu8(v_l, ipl_v));
						}
						else
						{/* interpolate values */
							__m256i v1_r = _mm256_loadu_si256((const __m256i*)(ptr_r+i_start-static_cast<int>(dispval)+n+d));
							__m256i v2_r = _mm256_loadu_si256((const __m256i*)(ptr_r+i_start-static_cast<int>(dispval)+n+d+1));

							/* compute interpolated values; i.e. average */
							__m256i ipl_v  = _mm256_avg_epu8(v1_r,v2_r);
							__m256i ipl_vl = _mm256_avg_epu8(v1_r,ipl_v);
							__m256i ipl_vr = _mm256_avg_epu8(v2_r,ipl_v);

							/* compute sad with interpolated values */
							acc128_add(sad16 + 8*(3*n+3), _mm256_sad_epu8(v_l,ipl_vl));
							acc128_add(sad16 + 8*(3*n+4), _mm256_sad_epu8(v_l,ipl_v));
							acc128_add(sad16 + 8*(3*n+5), _mm256_sad_epu8(v_l,ipl_vr));
						}
					}
				}
				/* 16-wide tail: the original SSE body, unchanged */
				for(; d<ipl_ws; d+=16)
				{
					__m128i v_l = _mm_loadu_si128((__m128i*)(ptr_l+i_start+d));
					__m128i z = _mm_setzero_si128();

					for(int n=-1; n<2; n++)	//left-right-middle
					{
						__m128i ipl_v, ipl_vl, ipl_vr;
						__m128i sad_epu8, sad_epu8l, sad_epu8r, sad_epu16, sad_epu16l, sad_epu16r;
						if(n==1)
						{
							ipl_v = _mm_loadu_si128((__m128i*)(ptr_r+i_start-static_cast<int>(dispval)+d));

							sad_epu8   = _mm_sad_epu8(v_l,ipl_v);
							sad_epu16  = _mm_load_si128((__m128i*)(sad16 + 8*(3*n+3)));

							sad_epu16 = _mm_add_epi16(sad_epu16, _mm_unpacklo_epi64(sad_epu8,z));
							sad_epu16 = _mm_add_epi16(sad_epu16, _mm_unpackhi_epi64(sad_epu8,z));

							_mm_store_si128((__m128i*)(sad16 + 8*(3*n+3)), sad_epu16);
						}
						else
						{
							__m128i v1_r = _mm_loadu_si128((__m128i*)(ptr_r+i_start-static_cast<int>(dispval)+n+d));
							__m128i v2_r = _mm_loadu_si128((__m128i*)(ptr_r+i_start-static_cast<int>(dispval)+n+d+1));

							ipl_v  = _mm_avg_epu8(v1_r,v2_r);
							ipl_vl = _mm_avg_epu8(v1_r,ipl_v);
							ipl_vr = _mm_avg_epu8(v2_r,ipl_v);

							sad_epu8  = _mm_sad_epu8(v_l,ipl_v);
							sad_epu8l = _mm_sad_epu8(v_l,ipl_vl);
							sad_epu8r = _mm_sad_epu8(v_l,ipl_vr);

							sad_epu16l = _mm_load_si128((__m128i*)(sad16 + 8*(3*n+3)));
							sad_epu16  = _mm_load_si128((__m128i*)(sad16 + 8*(3*n+4)));
							sad_epu16r = _mm_load_si128((__m128i*)(sad16 + 8*(3*n+5)));

							sad_epu16 = _mm_add_epi16(sad_epu16, _mm_unpacklo_epi64(sad_epu8,z));
							sad_epu16 = _mm_add_epi16(sad_epu16, _mm_unpackhi_epi64(sad_epu8,z));

							sad_epu16l = _mm_add_epi16(sad_epu16l, _mm_unpacklo_epi64(sad_epu8l,z));
							sad_epu16l = _mm_add_epi16(sad_epu16l, _mm_unpackhi_epi64(sad_epu8l,z));

							sad_epu16r = _mm_add_epi16(sad_epu16r, _mm_unpacklo_epi64(sad_epu8r,z));
							sad_epu16r = _mm_add_epi16(sad_epu16r, _mm_unpackhi_epi64(sad_epu8r,z));

							_mm_store_si128((__m128i*)(sad16 + 8*(3*n+3)), sad_epu16l);
							_mm_store_si128((__m128i*)(sad16 + 8*(3*n+4)), sad_epu16);
							_mm_store_si128((__m128i*)(sad16 + 8*(3*n+5)), sad_epu16r);
						}
					}
				}
			}
			/* sad16 holds the values of the sad with pixel-shift [-0.5|0.5|0]	*/
			/* at indices (8*i), i.e. [0,8,16] */

			/* find min sad and adjust disparity value */
			int min_sad = sad16[8*6];	// sad at original disparity value
			int min_idx = 6;
			for(int i=0; i<6; i++)
			{
				if(sad16[8*i]<min_sad)
				{
					min_sad = sad16[8*i];
					min_idx = i;
				}
			}

			if(min_idx<3)
			{//sad min lies left of i_feat
				dispval += static_cast<float>(-(min_idx-3))/4;
			}else if(min_idx<6)
			{//sad min lies right of i_feat
				dispval -= static_cast<float>(min_idx-2)/4;
			}else
			{
				// delta 0.0
			}
		}
	}

	const Ops ops_avx2 = { Backend::AVX2, sad_vector_avx2, subpixel_avx2, prefilter_avx2 };

} // namespace ssbm_simd
