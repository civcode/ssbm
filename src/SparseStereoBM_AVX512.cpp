//
// AVX-512 variants of the SIMD kernels in SparseStereoBM.cpp.
//
// This translation unit is compiled with -mavx512f -mavx512bw -mavx512vl
// (per-TU flag, see CMakeLists.txt). Which kernel is actually used at
// runtime is selected by a CPUID check (cpuHasAVX512()), so this binary
// also runs on CPUs without AVX-512 (falling back to the AVX2 kernels on
// AVX2 CPUs and to the SSE implementations elsewhere).
//
// The AVX-512 kernels are bit-exact with their SSE counterparts: they
// process exactly the same pixel/disparity ranges, in the same order, with
// the same saturating/rounding arithmetic and full-precision selection.
//
#include "SparseStereoBM.h"
#include "KernelBounds.h"
#include "MatchingRules.h"
#include "MatcherCore.h"

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)

#include <immintrin.h>
#include "SadPartial.h"
#include "SadSlidingPartial.h"
#ifndef SSBM_SAD_SLIDING_AVX512
#define SSBM_SAD_SLIDING_AVX512 1
#endif
#include "SubpixelSIMD.h"
#include "SobelSIMD.h"
#ifndef SSBM_SOBEL_AVX512_NARROW
#define SSBM_SOBEL_AVX512_NARROW 1
#endif
#ifndef SSBM_SUBPIXEL_AVX512_ID
#define SSBM_SUBPIXEL_AVX512_ID 2
#endif
#include "SadAVX512.h"
#include "SadWide512.h"
#include "SadBounded512.h"
#include "SadFixed512.h"
#ifndef SSBM_SAD_FIXED512
#define SSBM_SAD_FIXED512 0
#endif
#ifndef SSBM_SAD_WIDE512
#define SSBM_SAD_WIDE512 1
#endif

#ifndef SSBM_AVX512_SAD_VARIANT
#define SSBM_AVX512_SAD_VARIANT 2
#endif
#include <cstring>
#include <algorithm>

/* OpenCV 4 compatibility: CV_CAST_8U was removed in OpenCV 4.
 * Restore its OpenCV 3 semantics for the 128-bit remainder of the
 * AVX-512 prefilter. */
#ifndef CV_CAST_8U
#define CV_CAST_8U(x) ((uchar)(x))
#endif

/* High 128-bit half of a 256-bit register as a 128-bit register.
 * (Used by the prefilter store; avoids _mm256_extracti128_si128.) */
static inline __m128i hi128of(__m256i X){
	return _mm_set_epi64((__m64)_mm256_extract_epi64(X, 3),
	                    (__m64)_mm256_extract_epi64(X, 2));
}

namespace mycv
{

	//
	// The high 128 bits of a, as a 128-bit register:
	// permute 64-bit chunks [2,3,0,0] and take the low half.
	//
	static inline __m128i hi128(const __m256i a)
	{
		return _mm256_castsi256_si128(_mm256_permute4x64_epi64(a, 0x0E));
	}

	static inline __m128i sad_absdiff_u8_128(const __m128i a, const __m128i b)
	{
		return _mm_sub_epi8(_mm_max_epu8(a, b), _mm_min_epu8(a, b));
	}

	static inline void sad_flush64_AVX512(unsigned int* dst, const __m512i acc_a, const __m512i acc_b, const __m512i tail0, const __m512i tail1, const __m512i tail2, const __m512i tail3, const bool add)
	{
		/*
		* VDBPSADBW layout for acc_a:
		*
		*   lane 0 : disparities  0..7
		*   lane 1 : disparities 16..23
		*   lane 2 : disparities 32..39
		*   lane 3 : disparities 48..55
		*
		* acc_b is generated from reference + 8:
		*
		*   lane 0 : disparities  8..15
		*   lane 1 : disparities 24..31
		*   lane 2 : disparities 40..47
		*   lane 3 : disparities 56..63
		*
		* Reassemble them into four contiguous groups of 16.
		*/

		const __m512i idx0 = _mm512_setr_epi64(0, 1, 8, 9, 0, 1, 8, 9);
		const __m512i idx1 = _mm512_setr_epi64(2, 3, 10, 11, 2, 3, 10, 11);
		const __m512i idx2 = _mm512_setr_epi64(4, 5, 12, 13, 4, 5, 12, 13);
		const __m512i idx3 = _mm512_setr_epi64(6, 7, 14, 15, 6, 7, 14, 15);

		const __m512i p0 = _mm512_permutex2var_epi64(acc_a, idx0, acc_b);
		const __m512i p1 = _mm512_permutex2var_epi64(acc_a, idx1, acc_b);
		const __m512i p2 = _mm512_permutex2var_epi64(acc_a, idx2, acc_b);
		const __m512i p3 = _mm512_permutex2var_epi64(acc_a, idx3, acc_b);

		__m512i s0 = _mm512_add_epi32(_mm512_cvtepu16_epi32(_mm512_castsi512_si256(p0)), tail0);
		__m512i s1 = _mm512_add_epi32(_mm512_cvtepu16_epi32(_mm512_castsi512_si256(p1)), tail1);
		__m512i s2 = _mm512_add_epi32(_mm512_cvtepu16_epi32(_mm512_castsi512_si256(p2)), tail2);
		__m512i s3 = _mm512_add_epi32(_mm512_cvtepu16_epi32(_mm512_castsi512_si256(p3)), tail3);

		if(add)
		{
			s0 = _mm512_add_epi32(s0, _mm512_loadu_si512((const void*)(dst)));
			s1 = _mm512_add_epi32(s1, _mm512_loadu_si512((const void*)(dst + 16)));
			s2 = _mm512_add_epi32(s2, _mm512_loadu_si512((const void*)(dst + 32)));
			s3 = _mm512_add_epi32(s3, _mm512_loadu_si512((const void*)(dst + 48)));
		}

		_mm512_storeu_si512((void*)(dst), s0);
		_mm512_storeu_si512((void*)(dst + 16), s1);
		_mm512_storeu_si512((void*)(dst + 32), s2);
		_mm512_storeu_si512((void*)(dst + 48), s3);
	}

	void SparseStereoBM::computeSADvector_AVX512(const cv::Mat& img_feat, const cv::Mat& img_ref, const int mrow, const int i_start, const int i_end, const int i_feat, const int sad_ws, unsigned int* sad32, unsigned short* sad16)
	{
		detail::checkSad(img_feat, img_ref, mrow, i_start, i_end, i_feat, sad_ws);
		(void)sad16;

		const int wsh = sad_ws / 2;
		const int drange = abs(i_end - i_start) + 1;
		const int h_shift = abs(i_feat - i_start);

		// Preserve the measured vector core; handle the final 1..15
		// candidates with exact-width loads and stores. Prefix recursion
		// is at most one level, and uses the original feature centre.
		if (const int partial = drange & 15) {
			const int prefix = drange - partial;
			if (prefix) computeSADvector_AVX512(img_feat,img_ref,mrow,i_start,i_start+prefix-1,i_feat,sad_ws,sad32,sad16);
			const auto* fp = img_feat.ptr<uchar>(mrow-wsh) + i_start-wsh+h_shift;
			const auto* rp = img_ref.ptr<uchar>(mrow-wsh) + i_start-wsh+prefix;
#if SSBM_SAD_SLIDING_AVX512
			const int spare = img_ref.cols - (i_start + drange + wsh);
			detail::sadSlidingPartial512(fp,img_feat.step[0],rp,img_ref.step[0],sad_ws,partial,spare,sad32+prefix);
			return;
#endif
			detail::sadPartial(fp,img_feat.step[0],rp,img_ref.step[0],sad_ws,partial,sad32+prefix);
			return;
		}
		// The sliding-SAD instructions read up to five unused bytes beyond
		// the last logical candidate. Use the exact-width SSE2 path at a row edge.
		if ((sad_ws >= 4 && std::int64_t(i_start) + drange - 1 + wsh + 5 >= img_ref.cols))
		{
			computeSADvector_SSE(img_feat, img_ref, mrow, i_start, i_end, i_feat, sad_ws, sad32, sad16);
			return;
		}

		CV_Assert((drange & 15) == 0);
		CV_Assert(sad_ws > 0);
		CV_Assert((sad_ws & 1) != 0);
		CV_Assert(sad_ws <= 257);

		const int m0 = mrow - wsh;
#if SSBM_AVX512_SAD_VARIANT != 2
		const int m1 = mrow + wsh;
#endif
		const int ref_x0 = i_start - wsh;
		const int feat_x0 = ref_x0 + h_shift;

#if SSBM_AVX512_SAD_VARIANT >= 1
		const auto* feat0 = img_feat.ptr<uchar>(m0) + feat_x0;
		const auto* ref0 = img_ref.ptr<uchar>(m0) + ref_x0;
		const size_t fs = img_feat.step[0], rs = img_ref.step[0];
#endif
		int d = 0;
#if SSBM_AVX512_SAD_VARIANT == 2
#if SSBM_SAD_WIDE512
		for (; d + 128 <= drange; d += 128)
#if SSBM_SAD_FIXED512
			detail::sadFixed128x2(feat0, fs, ref0 + d, rs, sad_ws, sad32 + d);
#else
			detail::sadTile128x2(feat0, fs, ref0 + d, rs, sad_ws, sad32 + d);
#endif
#endif
		for (; d + 64 <= drange; d += 64)
#if SSBM_SAD_FIXED512
			detail::sadFixed512<512>(feat0, fs, ref0 + d, rs, sad_ws, sad32 + d);
#else
			detail::sadTile512<512>(feat0, fs, ref0 + d, rs, sad_ws, sad32 + d);
#endif
#else
		/*
		* VDBPSADBW consumes four horizontal pixels at once.
		*
		* Because sad_ws is odd:
		*
		*   sad_ws % 4 == 1
		* or
		*   sad_ws % 4 == 3
		*
		* main_cols is handled four pixels at a time.
		* The remaining 1 or 3 columns are accumulated directly
		* into uint32 registers.
		*/
		const int main_cols = sad_ws & ~3;

		/*
		* The VDBPSADBW accumulators are uint16.
		*
		* One row contributes at most:
		*
		*     main_cols * 255
		*
		* Keep the number of rows low enough that the uint16
		* accumulators cannot wrap.
		*/
		const int rows_per_chunk = main_cols ? USHRT_MAX / (main_cols * 255) : sad_ws;

		const uchar* feat_data = img_feat.data;
		const uchar* ref_data = img_ref.data;
		const size_t feat_step = img_feat.step[0];
		const size_t ref_step = img_ref.step[0];

		const __m512i zero512 = _mm512_setzero_si512();

		/*
		* Main AVX-512 path: 64 disparities.
		*/
		for(; d + 64 <= drange; d += 64)
		{
			bool first_chunk = true;

			for(int mb = m0; mb <= m1; mb += rows_per_chunk)
			{
				int me = mb + rows_per_chunk - 1;

				if(me > m1)
					me = m1;

				/*
				* Four-byte SAD accumulators.
				*
				* acc_a:
				*   0..7, 16..23, 32..39, 48..55
				*
				* acc_b:
				*   8..15, 24..31, 40..47, 56..63
				*/
				__m512i acc_a = zero512;
				__m512i acc_b = zero512;

				/*
				* Remaining 1 or 3 horizontal columns.
				*
				* These use uint32 accumulators directly, so there is
				* no overflow consideration for the remainder.
				*/
				__m512i tail0 = zero512;
				__m512i tail1 = zero512;
				__m512i tail2 = zero512;
				__m512i tail3 = zero512;

				for(int m = mb; m <= me; ++m)
				{
					const uchar* ptr_feat = feat_data + static_cast<size_t>(m) * feat_step + feat_x0;
					const uchar* ptr_ref = ref_data + static_cast<size_t>(m) * ref_step + ref_x0 + d;

					int n = 0;

					/*
					* Four horizontal pixels at once.
					*
					* 0x94 makes VDBPSADBW construct the reference
					* quadruplets required for consecutive sliding SADs.
					*/
					for(; n < main_cols; n += 4)
					{
						std::uint32_t feat4;
						std::memcpy(&feat4, ptr_feat + n, sizeof(feat4));

						const __m512i v_feat = _mm512_set1_epi32(static_cast<int>(feat4));
						const __m512i v_ref0 = _mm512_loadu_si512((const void*)(ptr_ref + n));
						const __m512i v_ref8 = _mm512_loadu_si512((const void*)(ptr_ref + n + 8));

						acc_a = _mm512_add_epi16(acc_a, _mm512_dbsad_epu8(v_feat, v_ref0, 0x94));
						acc_b = _mm512_add_epi16(acc_b, _mm512_dbsad_epu8(v_feat, v_ref8, 0x94));
					}

					/*
					* Only 1 or 3 columns remain.
					*
					* Accumulate them directly as uint32 values.
					*/
					for(; n < sad_ws; ++n)
					{
						const __m128i v_feat = _mm_set1_epi8(static_cast<char>(ptr_feat[n]));

						__m128i v_ref = _mm_loadu_si128((const __m128i*)(ptr_ref + n));
						__m128i diff = sad_absdiff_u8_128(v_ref, v_feat);
						tail0 = _mm512_add_epi32(tail0, _mm512_cvtepu8_epi32(diff));

						v_ref = _mm_loadu_si128((const __m128i*)(ptr_ref + n + 16));
						diff = sad_absdiff_u8_128(v_ref, v_feat);
						tail1 = _mm512_add_epi32(tail1, _mm512_cvtepu8_epi32(diff));

						v_ref = _mm_loadu_si128((const __m128i*)(ptr_ref + n + 32));
						diff = sad_absdiff_u8_128(v_ref, v_feat);
						tail2 = _mm512_add_epi32(tail2, _mm512_cvtepu8_epi32(diff));

						v_ref = _mm_loadu_si128((const __m128i*)(ptr_ref + n + 48));
						diff = sad_absdiff_u8_128(v_ref, v_feat);
						tail3 = _mm512_add_epi32(tail3, _mm512_cvtepu8_epi32(diff));
					}
				}

				sad_flush64_AVX512(sad32 + d, acc_a, acc_b, tail0, tail1, tail2, tail3, !first_chunk);

				first_chunk = false;
			}
		}

#endif // legacy 64-wide body
#if SSBM_AVX512_SAD_VARIANT >= 1
		if (d + 32 <= drange) {
#if SSBM_SAD_FIXED512
			detail::sadFixed512<256>(feat0, fs, ref0 + d, rs, sad_ws, sad32 + d);
#else
			detail::sadTile512<256>(feat0, fs, ref0 + d, rs, sad_ws, sad32 + d);
#endif
			d += 32;
		}
		if (d < drange)
#if SSBM_SAD_FIXED512
			detail::sadFixed512<128>(feat0, fs, ref0 + d, rs, sad_ws, sad32 + d);
#else
			detail::sadTile512<128>(feat0, fs, ref0 + d, rs, sad_ws, sad32 + d);
#endif
#else
		/*
		* drange is a multiple of 16.
		*
		* Therefore after the 64-wide path we can only have:
		*
		*     0, 16, 32 or 48
		*
		* disparities remaining.
		*
		* This path keeps 16 uint32 accumulators in one ZMM register.
		* Since it is only used for the final <64 disparities, optimizing
		* it further has little effect when normal ranges are >=64.
		*/
		for(; d < drange; d += 16)
		{
			__m512i acc = zero512;

			for(int m = m0; m <= m1; ++m)
			{
				const uchar* ptr_feat = feat_data + static_cast<size_t>(m) * feat_step + feat_x0;
				const uchar* ptr_ref = ref_data + static_cast<size_t>(m) * ref_step + ref_x0 + d;

				for(int n = 0; n < sad_ws; ++n)
				{
					const __m128i v_feat = _mm_set1_epi8(static_cast<char>(ptr_feat[n]));
					const __m128i v_ref = _mm_loadu_si128((const __m128i*)(ptr_ref + n));
					const __m128i diff = sad_absdiff_u8_128(v_ref, v_feat);

					acc = _mm512_add_epi32(acc, _mm512_cvtepu8_epi32(diff));
				}
			}

			_mm512_storeu_si512((void*)(sad32 + d), acc);
		}
#endif // legacy disparity tail
	}

#if SSBM_FILTERED_SAD_AVX512 && defined(SSBM_USE_AVX512)
	void detail::filteredSadAvx512(const cv::Mat& img_feat, const cv::Mat& img_ref, const int mrow, const int i_start, const int i_end, const int i_feat, const int sad_ws, unsigned int* sad32, unsigned short* sad16)
	{
#if SSBM_AVX512_SAD_VARIANT != 2 || SSBM_SAD_FIXED512
		SparseStereoBM::computeSADvector_AVX512(img_feat,img_ref,mrow,i_start,i_end,i_feat,sad_ws,sad32,sad16);
#else
		detail::checkSad(img_feat, img_ref, mrow, i_start, i_end, i_feat, sad_ws);
		(void)sad16;
		// Only use the bounded kernel where raw u16 accumulation needs chunking.
		if (sad_ws <= 15 || sad_ws > 31) {
			SparseStereoBM::computeSADvector_AVX512(img_feat,img_ref,mrow,i_start,i_end,i_feat,sad_ws,sad32,sad16); return;
		}

		const int wsh = sad_ws / 2;
		const int drange = abs(i_end - i_start) + 1;
		const int h_shift = abs(i_feat - i_start);

		// Preserve the measured vector core; handle the final 1..15
		// candidates with exact-width loads and stores. Prefix recursion
		// is at most one level, and uses the original feature centre.
		if (const int partial = drange & 15) {
			const int prefix = drange - partial;
			if (prefix) detail::filteredSadAvx512(img_feat,img_ref,mrow,i_start,i_start+prefix-1,i_feat,sad_ws,sad32,sad16);
			const auto* fp = img_feat.ptr<uchar>(mrow-wsh) + i_start-wsh+h_shift;
			const auto* rp = img_ref.ptr<uchar>(mrow-wsh) + i_start-wsh+prefix;
#if SSBM_SAD_SLIDING_AVX512
			const int spare = img_ref.cols - (i_start + drange + wsh);
			detail::sadSlidingPartial512(fp,img_feat.step[0],rp,img_ref.step[0],sad_ws,partial,spare,sad32+prefix);
			return;
#endif
			detail::sadPartial(fp,img_feat.step[0],rp,img_ref.step[0],sad_ws,partial,sad32+prefix);
			return;
		}
		// The sliding-SAD instructions read up to five unused bytes beyond
		// the last logical candidate. Use the exact-width SSE2 path at a row edge.
		if ((sad_ws >= 4 && std::int64_t(i_start) + drange - 1 + wsh + 5 >= img_ref.cols))
		{
			SparseStereoBM::computeSADvector_SSE(img_feat, img_ref, mrow, i_start, i_end, i_feat, sad_ws, sad32, sad16);
			return;
		}

		const auto* feat0=img_feat.ptr<uchar>(mrow-wsh)+i_start-wsh+h_shift;
		const auto* ref0=img_ref.ptr<uchar>(mrow-wsh)+i_start-wsh;
		const size_t fs=img_feat.step[0], rs=img_ref.step[0];
		int d=0;
#if SSBM_SAD_WIDE512
		for(;d+128<=drange;d+=128) detail::sadBounded128x2(feat0,fs,ref0+d,rs,sad_ws,sad32+d);
#endif
		for(;d+64<=drange;d+=64) detail::sadBounded512<512>(feat0,fs,ref0+d,rs,sad_ws,sad32+d);
		if(d+32<=drange) {detail::sadBounded512<256>(feat0,fs,ref0+d,rs,sad_ws,sad32+d); d+=32;}
		if(d<drange) detail::sadBounded512<128>(feat0,fs,ref0+d,rs,sad_ws,sad32+d);
#endif
	}
#endif

	//
	// Subpixel uses full-precision register reductions for wide windows.
	// Legacy narrow-window controls retain safe 16-bit accumulation.
	void SparseStereoBM::computeSubpixelDisparity_AVX512(const cv::Mat& img_l, const cv::Mat& img_r, const int mrow, const int i_feat, int ipl_ws, const unsigned int sad_min, float& dispval, unsigned short* sad16)
	{
		(void)sad_min;
		ipl_ws = detail::subpixelWidth(img_l, img_r, mrow, i_feat, ipl_ws, dispval);
		// Legacy 16-bit kernels are safe only through 16x16 (65280).
		// Wider windows always use the full-precision register implementation.
		if (SSBM_SUBPIXEL_AVX512_ID || ipl_ws > 16) {
			if (!ipl_ws) return;
			const int top = mrow - ipl_ws/2 + 1;
			const int x = i_feat - ipl_ws/2 + 1;
			const auto* l = img_l.ptr<uchar>(top) + x;
			const auto* r = img_r.ptr<uchar>(top) + x - static_cast<int>(dispval);
			const size_t ls = img_l.step[0], rs = img_r.step[0];
#if SSBM_SUBPIXEL_AVX512_ID == 2
			using Wide = detail::SubAvx512Pair;
#else
			using Wide = detail::SubAvx2;
#endif
			switch (ipl_ws) {
			case 8: detail::subpixelRegister<detail::SubSse,8>(l,r,ls,rs,dispval,sad16); break;
			case 16: detail::subpixelRegister<detail::SubSse,16>(l,r,ls,rs,dispval,sad16); break;
			case 24: detail::subpixelRegister<Wide,24>(l,r,ls,rs,dispval,sad16); break;
			case 32: detail::subpixelRegister<Wide,32>(l,r,ls,rs,dispval,sad16); break;
			}
			return;
		}
		// Legacy narrow-window kernel (no 16-bit overflow possible).

		if (ipl_ws > 0 && !detail::subpixelVectorFits(img_l, img_r, i_feat, ipl_ws, dispval))
		{
			computeSubpixelDisparity(img_l, img_r, mrow, i_feat, ipl_ws, sad_min, dispval, sad16);
			return;
		}
		int wsh = ipl_ws/2;
		int i_start = i_feat-wsh+1;

		if(ipl_ws>0)
		{
			memset(sad16, 0, 7*8*sizeof(ushort));

			if(ipl_ws > 16)
			{
				// One u16 lane per slot, all seven in one 128-bit register.
				// lane i holds the running sum of slot i (mod 2^16, written
				// out after the row loop).
				__m128i slots = _mm_setzero_si128();

				// _mm256_sad_epu8 sums all 32 bytes but places the four 32-bit
				// sums in the even words: W0=bytes 0-7, W2=bytes 8-15,
				// W4=bytes 16-23, W6=bytes 24-31 (odd words are zero). The
				// SSE version adds all 32 bytes to each slot:
				// (W0+W4) + (W2+W6) = both[0] + both[2].
				auto slot_add = [&slots](const __m256i sad, int idx)
				{
					const __m128i lo = _mm256_castsi256_si128(sad);       // [W0, W1, W2, W3]
					const __m128i hi = hi128(sad);                        // [W4, W5, W6, W7]
					const __m128i both = _mm_add_epi32(lo, hi);           // [W0+W4, W1+W5, W2+W6, W3+W7]
					const int sum = _mm_cvtsi128_si32(both) + _mm_extract_epi32(both, 2);
					const __m128i w = _mm_set1_epi16((short)sum);
					slots = _mm_mask_add_epi16(slots, __mmask8(1u << idx), w, slots);
				};

				for(int m=mrow-wsh+1; m<=mrow+wsh; m++)		//rows
				{
					const uchar* ptr_l = img_l.ptr<uchar>(m);
					const uchar* ptr_r = img_r.ptr<uchar>(m);
					const int r_off = i_start - static_cast<int>(dispval);
					/* ipl_ws is a multiple of 8: for ipl_ws = 24 the 32-byte chunk holds
					 * 8 columns beyond the window. Mask those lanes so they contribute
					 * exactly zero (bit-exact with the scalar reference; also avoids
					 * reading past the row end near the right image border). */
					// 256-bit integer comparisons need AVX-512VL, so build the
					// mask from two 128-bit comparisons (SSE4.1) and join them.
					static const __m128i lane_idx_lo = _mm_setr_epi8(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
					static const __m128i lane_idx_hi = _mm_set_epi8(31,30,29,28,27,26,25,24,23,22,21,20,19,18,17,16);
					const __m128i cmask_lo = _mm_cmplt_epi8(lane_idx_lo, _mm_set1_epi8((char)ipl_ws));
					const __m128i cmask_hi = _mm_cmplt_epi8(lane_idx_hi, _mm_set1_epi8((char)ipl_ws));
					const __m256i cmask256 = _mm256_inserti128_si256(_mm256_castsi128_si256(cmask_lo), cmask_hi, 1);

					const __m256i v_l = _mm256_and_si256(_mm256_loadu_si256((const __m256i*)(ptr_l + i_start)), cmask256);

					for(int n=-1; n<2; n++)	//left-right-middle
					{
						if(n==1)
						{/* no interpolation; take right image values directly.
						 * The SSE version reads this slot at i_start - dispval + d
						 * (no n offset) - the same 32 bytes as v2 below. */
							const __m256i ipl = _mm256_and_si256(_mm256_loadu_si256((const __m256i*)(ptr_r + r_off)), cmask256);
							slot_add(_mm256_sad_epu8(v_l, ipl), 6);
						}else
						{/* interpolate values */
							const __m256i v1 = _mm256_and_si256(_mm256_loadu_si256((const __m256i*)(ptr_r + r_off + n)), cmask256);
							const __m256i v2 = _mm256_and_si256(_mm256_loadu_si256((const __m256i*)(ptr_r + r_off + n + 1)), cmask256);

							const __m256i ipl   = _mm256_avg_epu8(v1, v2);
							const __m256i iplvl = _mm256_avg_epu8(v1, ipl);
							const __m256i iplvr = _mm256_avg_epu8(v2, ipl);

							slot_add(_mm256_sad_epu8(v_l, iplvl), 3*n+3);
							slot_add(_mm256_sad_epu8(v_l, ipl),   3*n+4);
							slot_add(_mm256_sad_epu8(v_l, iplvr), 3*n+5);
						}
					}
				}

				// The min search below reads slot i at sad16[8*i]; scatter
				// the packed slot lanes into that strided layout. The selector of
				// _mm_extract_epi16 must be a constant (the loop form only
				// compiled at -O3, where loop unrolling made it one).
				{
					const unsigned short lane[7] = {
						(unsigned short)_mm_extract_epi16(slots, 0),
						(unsigned short)_mm_extract_epi16(slots, 1),
						(unsigned short)_mm_extract_epi16(slots, 2),
						(unsigned short)_mm_extract_epi16(slots, 3),
						(unsigned short)_mm_extract_epi16(slots, 4),
						(unsigned short)_mm_extract_epi16(slots, 5),
						(unsigned short)_mm_extract_epi16(slots, 6),
					};
					for(int i=0; i<7; i++)
						sad16[8*i] = lane[i];
				}
			}
			else
			{
				// Window of 8 or 16 columns: exact 128-bit code of the SSE version.
				__m128i z = _mm_setzero_si128();
				const __m128i lane_idx = _mm_setr_epi8(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
				for(int m=mrow-wsh+1; m<=mrow+wsh; m++)		//rows
				{
					const uchar* ptr_l = img_l.ptr<uchar>(m);
					const uchar* ptr_r = img_r.ptr<uchar>(m);

					for(int d=0; d<ipl_ws; d+=16)	//cols
					{
						/* Partial-chunk mask: lanes beyond the window (ipl_ws = 8 or 24)
						 * must contribute exactly zero (bit-exact with the scalar
						 * reference; also avoids reading past the row end near the
						 * right image border). */
						const int valid = std::min(16, ipl_ws - d);
						const __m128i cmask = _mm_cmplt_epi8(lane_idx, _mm_set1_epi8((char)valid));
						__m128i v_l = _mm_and_si128(_mm_loadu_si128((__m128i*)(ptr_l+i_start+d)), cmask);

						for(int n=-1; n<2; n++)
						{
							__m128i ipl_v, ipl_vl, ipl_vr;
							__m128i sad_epu8, sad_epu8l, sad_epu8r, sad_epu16, sad_epu16l, sad_epu16r;
							if(n==1)
							{
								ipl_v = _mm_and_si128(_mm_loadu_si128((__m128i*)(ptr_r+i_start-static_cast<int>(dispval)+d)), cmask);

								sad_epu8   = _mm_sad_epu8(v_l,ipl_v);
								sad_epu16  = _mm_loadu_si128((const __m128i*)(sad16 + 8*(3*n+3)));

								sad_epu16 = _mm_add_epi16(sad_epu16, _mm_unpacklo_epi64(sad_epu8,z));
								sad_epu16 = _mm_add_epi16(sad_epu16, _mm_unpackhi_epi64(sad_epu8,z));

								_mm_storeu_si128((__m128i*)(sad16 + 8*(3*n+3)), sad_epu16);

							}else
							{
								__m128i v1_r = _mm_and_si128(_mm_loadu_si128((__m128i*)(ptr_r+i_start-static_cast<int>(dispval)+n+d)), cmask);
								__m128i v2_r = _mm_and_si128(_mm_loadu_si128((__m128i*)(ptr_r+i_start-static_cast<int>(dispval)+n+d+1)), cmask);

								ipl_v  = _mm_avg_epu8(v1_r,v2_r);
								ipl_vl = _mm_avg_epu8(v1_r,ipl_v);
								ipl_vr = _mm_avg_epu8(v2_r,ipl_v);

								sad_epu8  = _mm_sad_epu8(v_l,ipl_v);
								sad_epu8l = _mm_sad_epu8(v_l,ipl_vl);
								sad_epu8r = _mm_sad_epu8(v_l,ipl_vr);

								sad_epu16l = _mm_loadu_si128((const __m128i*)(sad16 + 8*(3*n+3)));
								sad_epu16  = _mm_loadu_si128((const __m128i*)(sad16 + 8*(3*n+4)));
								sad_epu16r = _mm_loadu_si128((const __m128i*)(sad16 + 8*(3*n+5)));

								sad_epu16 = _mm_add_epi16(sad_epu16, _mm_unpacklo_epi64(sad_epu8,z));
								sad_epu16 = _mm_add_epi16(sad_epu16, _mm_unpackhi_epi64(sad_epu8,z));

								sad_epu16l = _mm_add_epi16(sad_epu16l, _mm_unpacklo_epi64(sad_epu8l,z));
								sad_epu16l = _mm_add_epi16(sad_epu16l, _mm_unpackhi_epi64(sad_epu8l,z));

								sad_epu16r = _mm_add_epi16(sad_epu16r, _mm_unpacklo_epi64(sad_epu8r,z));
								sad_epu16r = _mm_add_epi16(sad_epu16r, _mm_unpackhi_epi64(sad_epu8r,z));

								_mm_storeu_si128((__m128i*)(sad16 + 8*(3*n+3)), sad_epu16l);
								_mm_storeu_si128((__m128i*)(sad16 + 8*(3*n+4)), sad_epu16);
								_mm_storeu_si128((__m128i*)(sad16 + 8*(3*n+5)), sad_epu16r);
							}
						}
					}
				}
			}

			/* find min sad and adjust disparity value */
			int min_sad = sad16[8*6];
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
			{
				dispval += static_cast<float>(-(min_idx-3))/4;
			}else if(min_idx<6)
			{
				dispval -= static_cast<float>(min_idx-2)/4;
			}
		}

	}

	//
	// AVX-512 variant of prefilterXSobel().
	//
	// The 16-pixel SIMD kernel of the SSE/AVX2 versions is lifted to
	// 32-pixel blocks: each of the six row inputs is loaded as 32
	// contiguous bytes and widened to 32 zero-padded 16-bit lanes by
	// _mm512_cvtepu8_epi16; the differences and the v0/v1 expressions are
	// computed with 512-bit integer arithmetic. The 2*ftzero clamping is
	// done exactly as in the SSE version (saturating pack to u8, then
	// min with 2*ftzero), so ftzero == 0 behaves identically there too
	// (min(v, 0) == 0 == val0 for every pixel).
	//
	// Packing: _mm512_packus_epi16(v0f, v1f) (v0f = v0+ftzero, v1f =
	// v1+ftzero) saturates each 128-bit lane independently, so the
	// result's 64-bit words are [v0a, v1a, v0b, v1b, v0c, v1c, v0d, v1d],
	// v0a..v0d (resp. v1a..v1d) being the pixels 0..7, 8..15, 16..23,
	// 24..31 of row y (resp. y+1). De-interleaving is VPERM2I256 with
	// constant 64-bit word indices: [0,2,4,6] gathers the row-y fragments
	// into the low 256 bits (a [4,6] gather supplies bytes 16..31), and
	// the analogous [1,3,5,7] / [5,7] gathers fill row y+1.
	//
	// The 8-pixel 128-bit remainder and the scalar tail are kept identical
	// to the SSE version. All vector paths use the actual fourth row.
	//
	void SparseStereoBM::prefilterXSobel_AVX512(const cv::Mat& src, cv::Mat& dst, int ftzero)
	{
		int x, y;
		const int OFS = 256*4, TABSZ = OFS*2 + 256;
		uchar tab[TABSZ];
		cv::Size size = src.size();

		dst.create(src.size(), src.type());

		for( x = 0; x < TABSZ; x++ )
			tab[x] = (uchar)(x - OFS < -ftzero ? 0 : x - OFS > ftzero ? ftzero*2 : x - OFS + ftzero);
		uchar val0 = tab[0 + OFS];

		bool useSIMD = true;

		for( y = 0; y < size.height-1; y += 2 )
		{
			const uchar* srow1 = src.ptr<uchar>(y);
			const uchar* srow0 = y > 0 ? srow1 - src.step : size.height > 1 ? srow1 + src.step : srow1;
			const uchar* srow2 = y < size.height-1 ? srow1 + src.step : size.height > 1 ? srow1 - src.step : srow1;
			const uchar* srow3 = y < size.height-2 ? srow1 + src.step*2 : srow1;
			uchar* dptr0 = dst.ptr<uchar>(y);
			uchar* dptr1 = dptr0 + dst.step;

			dptr0[0] = dptr0[size.width-1] = dptr1[0] = dptr1[size.width-1] = val0;
			x = 1;

			if( useSIMD )
			{
				const __m512i ftz  = _mm512_set1_epi16((short)ftzero);
#if SSBM_SOBEL_AVX512_NARROW
				const __m512i ftz2 = _mm512_set1_epi16(CV_CAST_8U(ftzero*2));
#else
				const __m512i ftz2 = _mm512_set1_epi8(CV_CAST_8U(ftzero*2));
#endif

				// 32-pixel blocks. Each 16-byte load is contiguous in memory,
				// so one _mm512_cvtepu8_epi16 yields the same 32 16-bit lanes
				// as the former 2x widen16() dance of the AVX2 kernel.
				// The fourth-row term uses the actual next row (srow3).
				for( ; x + 31 <= size.width-9; x += 32 )
				{
						__m512i c0 = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(srow0 + x - 1)));
						__m512i c1 = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(srow1 + x - 1)));
						__m512i c2 = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(srow2 + x - 1)));
						__m512i c3 = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(srow3 + x - 1)));
						__m512i d0 = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(srow0 + x + 1)));
						__m512i d1 = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(srow1 + x + 1)));
						__m512i d2 = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(srow2 + x + 1)));
						__m512i d3 = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(srow3 + x + 1)));

						// per-16-bit-lane differences
						d0 = _mm512_sub_epi16(d0, c0);
						d1 = _mm512_sub_epi16(d1, c1);
						d2 = _mm512_sub_epi16(d2, c2);
						d3 = _mm512_sub_epi16(d3, c3);

						// v0 = d0 + 2*d1 + d2, v1 = d1 + 2*d2 + d3
						__m512i v0 = _mm512_add_epi16(d0, _mm512_add_epi16(d2, _mm512_add_epi16(d1, d1)));
						__m512i v1 = _mm512_add_epi16(d1, _mm512_add_epi16(d3, _mm512_add_epi16(d2, d2)));

#if SSBM_SOBEL_AVX512_NARROW
					_mm256_storeu_si256(reinterpret_cast<__m256i*>(dptr0+x),detail::sobelNarrowAvx512(v0,ftz,ftz2));
					_mm256_storeu_si256(reinterpret_cast<__m256i*>(dptr1+x),detail::sobelNarrowAvx512(v1,ftz,ftz2));
#else
					// +ftzero, saturate each 16-bit lane to uint8, clamp to
					// [0, 2*ftzero], and de-interleave the two rows. Each 32-lane
					// row is split into low/high 16-lane halves; each half is
					// packed 16 u16 -> 16 u8 (saturating) and clamped to 2*ftzero.
					const __m128i ftz2b = _mm512_castsi512_si128(ftz2);
					const __m512i v0f = _mm512_add_epi16(v0, ftz);
					const __m512i v1f = _mm512_add_epi16(v1, ftz);
					const __m256i v0lo = _mm512_castsi512_si256(v0f);
					const __m256i v0hi = _mm512_extracti64x4_epi64(v0f, 1);
					const __m256i v1lo = _mm512_castsi512_si256(v1f);
					const __m256i v1hi = _mm512_extracti64x4_epi64(v1f, 1);
					_mm_storeu_si128((__m128i*)(dptr0 + x),      _mm_min_epu8(_mm_packus_epi16(_mm256_castsi256_si128(v0lo), hi128of(v0lo)), ftz2b));
					_mm_storeu_si128((__m128i*)(dptr0 + x + 16), _mm_min_epu8(_mm_packus_epi16(_mm256_castsi256_si128(v0hi), hi128of(v0hi)), ftz2b));
					_mm_storeu_si128((__m128i*)(dptr1 + x),      _mm_min_epu8(_mm_packus_epi16(_mm256_castsi256_si128(v1lo), hi128of(v1lo)), ftz2b));
					_mm_storeu_si128((__m128i*)(dptr1 + x + 16), _mm_min_epu8(_mm_packus_epi16(_mm256_castsi256_si128(v1hi), hi128of(v1hi)), ftz2b));
#endif
				}

				// 8-pixel remainder: exact 128-bit code of the SSE version
				{
					__m128i z = _mm_setzero_si128(), ftz = _mm_set1_epi16((short)ftzero),
						ftz2 = _mm_set1_epi8(CV_CAST_8U(ftzero*2));

					for( ; x <= size.width-9; x += 8 )
					{
						__m128i c0 = _mm_unpacklo_epi8(_mm_loadl_epi64((__m128i*)(srow0 + x - 1)), z);
						__m128i c1 = _mm_unpacklo_epi8(_mm_loadl_epi64((__m128i*)(srow1 + x - 1)), z);
						__m128i c2 = _mm_unpacklo_epi8(_mm_loadl_epi64((__m128i*)(srow2 + x - 1)), z);
						__m128i c3 = _mm_unpacklo_epi8(_mm_loadl_epi64((__m128i*)(srow3 + x - 1)), z);
						__m128i d0 = _mm_unpacklo_epi8(_mm_loadl_epi64((__m128i*)(srow0 + x + 1)), z);
						__m128i d1 = _mm_unpacklo_epi8(_mm_loadl_epi64((__m128i*)(srow1 + x + 1)), z);
						__m128i d2 = _mm_unpacklo_epi8(_mm_loadl_epi64((__m128i*)(srow2 + x + 1)), z);
						__m128i d3 = _mm_unpacklo_epi8(_mm_loadl_epi64((__m128i*)(srow3 + x + 1)), z);

						d0 = _mm_sub_epi16(d0,c0);
						d1 = _mm_sub_epi16(d1,c1);
						d2 = _mm_sub_epi16(d2,c2);
						d3 = _mm_sub_epi16(d3,c3);

						__m128i v0 = _mm_add_epi16(_mm_add_epi16(d0,d2),_mm_add_epi16(d1,d1));
						__m128i v1 = _mm_add_epi16(_mm_add_epi16(d1,d3),_mm_add_epi16(d2,d2));

						v0 = _mm_add_epi16(v0,ftz);
						v1 = _mm_add_epi16(v1,ftz);

						__m128i packed = _mm_packus_epi16(v0,v1);
						__m128i clamped = _mm_min_epu8(packed,ftz2);

						_mm_storel_epi64((__m128i*)(dptr0 + x), clamped);
						_mm_storel_epi64((__m128i*)(dptr1 + x), _mm_unpackhi_epi64(clamped,clamped));
					}
				}
			}

			for( ; x < size.width-1; x++ )
			{
				int d0 = srow0[x+1] - srow0[x-1], d1 = srow1[x+1] - srow1[x-1],
					d2 = srow2[x+1] - srow2[x-1], d3 = srow3[x+1] - srow3[x-1];
				int v0 = tab[d0 + d1*2 + d2 + OFS];
				int v1 = tab[d1 + d2*2 + d3 + OFS];
				dptr0[x] = (uchar)v0;
				dptr1[x] = (uchar)v1;
			}
		}

		if(size.height%2)
		{
			uchar* dptr0 = dst.ptr<uchar>(size.height-1);
			for( x = 0; x < size.width; x++ )
				dptr0[x] = val0;
		}
	}

	//
	// AVX-512 variant of sampleCorrelationSAD().
	//
	// Same per-keypoint flow as sampleCorrelationSAD_SSE() (drange
	// derivation, SAD vector, local minima, left-right consistency check,
	// optional subpixel refinement) with the AVX-512 kernels substituted
	// for the SSE/AVX2 ones. This is a PUBLIC entry point: unlike the
	// internal dispatch in SparseStereoBM.cpp, a direct caller is never
	// guarded by the library, so the entry itself checks cpuHasAVX512()
	// and forwards to sampleCorrelationSAD_SSE() on CPUs without AVX-512
	// (same behaviour as the #else fallback for USE_AVX512=OFF builds).
	//
	void SparseStereoBM::sampleCorrelationSAD_AVX512(const cv::Mat& img_l, const cv::Mat& img_r, const std::vector<cv::KeyPoint>& kpts, std::vector<float>& disparity, int SADWindowSize, bool subpixel_resolution)
	{
		if (!cpuHasAVX512())
		{
			sampleCorrelationSAD(img_l, img_r, kpts, disparity, SADWindowSize, subpixel_resolution);
			return;
		}

		int mrow;
		int wsh = SADWindowSize/2;
		int drange;
		const int ipl_ws = SUB_PIXEL_DISPARITY_WINDOW_SIZE;
		int i_start;
		int i_end;
		int i_feat;

		disparity.clear();
		disparity.resize(kpts.size());

		const int dmax = _nDisparities;

		/* Reusable scratch buffers, allocated once for the whole run and sized to the
		 * largest possible disparity range (dmax). This replaces the per-keypoint
		 * malloc/free with a single allocation. */
		const int buf_size = (dmax > 0) ? dmax : 1;
		std::vector<unsigned int>  sad32(buf_size);
		std::vector<unsigned short> sad16_scratch(buf_size);
		std::vector<unsigned short> subpixel_scratch(7*8);

		for (size_t idx = 0; idx < kpts.size(); idx++)
		{ /* iterate over all keypoints */
			if (!detail::validKeypoint(img_l, img_r, kpts[idx].pt, wsh))
			{
				disparity[idx] = FLT_MAX;
				continue;
			}
			mrow = static_cast<int>(kpts[idx].pt.y);
			i_feat = static_cast<int>(kpts[idx].pt.x);

			drange = std::min(dmax, i_feat-wsh+1);

			i_start = i_feat-drange+1;
			i_end = i_feat;

			memset(sad32.data(), 0, drange*sizeof(unsigned int));

			if(drange > 0)
			{ /* start forward path of stereo matching */
				SparseStereoBM::computeSADvector_AVX512(img_l, img_r, mrow, i_start, i_end, i_feat, SADWindowSize, sad32.data(), sad16_scratch.data());
				/* find local minima */
				int sad_min0, sad_min1, idx0, idx1;

				SparseStereoBM::findLocalMinima<unsigned int>(sad32.data(), drange, &sad_min0, &sad_min1, &idx0, &idx1);
				if (idx0 < 0) { disparity[idx] = FLT_MAX; continue; }

				float dispval = static_cast<float>(drange-idx0-1);

				/* find relative difference between min and second smallest sad value */
				/* decide if left-right consistency check should be performed */

				bool cons_check_passed = true;
				if (mycv::detail::needsConsistency(sad_min0,sad_min1,idx1,UNIQUENESS_RATIO))
				{ /* left-right check should be performed */
					int i_feat_rev = i_start + idx0;
					int sad_min0_rev;

					memset(sad32.data(), 0, drange*sizeof(unsigned int));
					SparseStereoBM::computeSADvector_AVX512(img_r, img_l, mrow, i_start, i_end, i_feat_rev, SADWindowSize, sad32.data(), sad16_scratch.data());

					SparseStereoBM::findLocalMinima<unsigned int>(sad32.data(), drange, &sad_min0_rev, &sad_min1, &idx0, &idx1);

					/* consistency check: sad_min0 of backward path must lie on left image feature point */
					/* i.e. idx0 must be drange-1 */
					cons_check_passed = (idx0 == (drange - 1));
				}
				if(cons_check_passed)
				{ /* left-right consistency check passed - subpixel precision could go here */
					if(subpixel_resolution)
						SparseStereoBM::computeSubpixelDisparity_AVX512(img_l, img_r, mrow, i_feat, ipl_ws, sad_min0, dispval, subpixel_scratch.data());

					disparity[idx] = static_cast<float>(-dispval);
				}
				else
				{ /* left-right consistency check not passed - disparity is invalid */
					disparity[idx] = static_cast<float>(FLT_MAX);
				}
			}
			else
			{
				disparity[idx] = static_cast<float>(FLT_MAX);
			}
		}
	}

}

#else

// This translation unit was compiled without the AVX-512 target. The
// dispatcher reports AVX-512 as unavailable (cpuHasAVX512() == false), so it
// never routes to these entry points; the definitions below are only a
// safety net so any direct call still resolves. The three kernels forward to
// the AVX2 implementations (which themselves fall back to SSE when the AVX2
// TU was built without -mavx2). sampleCorrelationSAD_AVX512 falls back to the
// SSE matcher because there is no AVX2 matcher variant. Behaviour is
// unchanged.
namespace mycv
{

	void SparseStereoBM::computeSADvector_AVX512(const cv::Mat& img_feat, const cv::Mat& img_ref, const int mrow, const int i_start, const int i_end, const int i_feat, const int sad_ws, unsigned int* sad32, unsigned short* sad16)
	{
		if (cpuHasAVX2()) computeSADvector_AVX2(img_feat, img_ref, mrow, i_start, i_end, i_feat, sad_ws, sad32, sad16);
		else if (cpuHasSSE2()) computeSADvector_SSE(img_feat, img_ref, mrow, i_start, i_end, i_feat, sad_ws, sad32, sad16);
		else computeSADvector(img_feat, img_ref, mrow, i_start, i_end, i_feat, sad_ws, sad32, sad16);
	}

	void SparseStereoBM::computeSubpixelDisparity_AVX512(const cv::Mat& img_l, const cv::Mat& img_r, const int mrow, const int i_feat, int ipl_ws, const unsigned int sad_min, float& dispval, unsigned short* sad16)
	{
		if (cpuHasAVX2()) computeSubpixelDisparity_AVX2(img_l, img_r, mrow, i_feat, ipl_ws, sad_min, dispval, sad16);
		else if (cpuHasSSE2()) computeSubpixelDisparity_SSE(img_l, img_r, mrow, i_feat, ipl_ws, sad_min, dispval, sad16);
		else computeSubpixelDisparity(img_l, img_r, mrow, i_feat, ipl_ws, sad_min, dispval, sad16);
	}

	void SparseStereoBM::prefilterXSobel_AVX512(const cv::Mat& src, cv::Mat& dst, int ftzero)
	{
		if (cpuHasAVX2()) prefilterXSobel_AVX2(src, dst, ftzero);
		else if (cpuHasSSE2()) prefilterXSobel_SSE(src, dst, ftzero);
		else prefilterXSobel(src, dst, ftzero);
	}

	void SparseStereoBM::sampleCorrelationSAD_AVX512(const cv::Mat& img_l, const cv::Mat& img_r, const std::vector<cv::KeyPoint>& kpts, std::vector<float>& disparity, int SADWindowSize, bool subpixel_resolution)
	{
		sampleCorrelationSAD(img_l, img_r, kpts, disparity, SADWindowSize, subpixel_resolution);
	}

}

#endif
