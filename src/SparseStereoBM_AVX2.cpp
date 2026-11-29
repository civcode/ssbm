//
// AVX2 variants of the SIMD kernels in SparseStereoBM.cpp.
//
// This translation unit is compiled with -mavx2 (see CMakeLists.txt). Which
// kernel is actually used at runtime is selected by a CPUID check
// (cpuHasAVX2()), so this binary also runs on CPUs without AVX2 (falling
// back to the plain SSE implementations in SparseStereoBM.cpp).
//
// The AVX2 kernels are bit-exact with their SSE counterparts: they process
// exactly the same pixel/disparity ranges, in the same order, with the same
// saturating/rounding arithmetic. The prefilter SIMD kernel deliberately
// keeps the SSE behaviour of reading the 4th Sobel row (srow3) as srow2.
//
#include "SparseStereoBM.h"
#include "KernelBounds.h"
#include "MatchingRules.h"
#include "MatcherCore.h"

#ifdef __AVX2__

#include <immintrin.h>
#include "SadPartial.h"
#include "SadSlidingPartial.h"
#include "SadAvx2Exact.h"
#ifndef SSBM_SAD_EXACT_AVX2
#define SSBM_SAD_EXACT_AVX2 1
#endif
#ifndef SSBM_SAD_SLIDING_AVX2
#define SSBM_SAD_SLIDING_AVX2 0
#endif
#include "SubpixelSIMD.h"
#include "SobelSIMD.h"
#ifndef SSBM_SOBEL_AVX2_PACK
#define SSBM_SOBEL_AVX2_PACK 1
#endif
#ifndef SSBM_SUBPIXEL_AVX2_REGISTER
#define SSBM_SUBPIXEL_AVX2_REGISTER 1
#endif
#include <cstring>


#include <climits>


#if defined(_MSC_VER)
#define SAD_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
#define SAD_NOINLINE __attribute__((noinline))
#else
#define SAD_NOINLINE
#endif

/* OpenCV 4 compatibility: CV_CAST_8U was removed in OpenCV 4.
 * Restore its OpenCV 3 semantics for the 128-bit remainder of the AVX2
 * prefilter. */
#ifndef CV_CAST_8U
#define CV_CAST_8U(x) ((uchar)(x))
#endif

namespace mycv
{

	static inline __m128i sad_hi128(const __m256i v)
	{
		return _mm256_extracti128_si256(v, 1);
	}

	static inline void sad_store32(unsigned int* dst, const __m256i acc_a, const __m256i acc_b)
	{
		const __m256i v0 = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(acc_a));
		const __m256i v1 = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(acc_b));
		const __m256i v2 = _mm256_cvtepu16_epi32(sad_hi128(acc_a));
		const __m256i v3 = _mm256_cvtepu16_epi32(sad_hi128(acc_b));

		_mm256_storeu_si256((__m256i*)(dst), v0);
		_mm256_storeu_si256((__m256i*)(dst + 8), v1);
		_mm256_storeu_si256((__m256i*)(dst + 16), v2);
		_mm256_storeu_si256((__m256i*)(dst + 24), v3);
	}

	static inline void sad_add32(unsigned int* dst, const __m256i acc_a, const __m256i acc_b)
	{
		__m256i v0 = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(acc_a));
		__m256i v1 = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(acc_b));
		__m256i v2 = _mm256_cvtepu16_epi32(sad_hi128(acc_a));
		__m256i v3 = _mm256_cvtepu16_epi32(sad_hi128(acc_b));

		v0 = _mm256_add_epi32(v0, _mm256_loadu_si256((const __m256i*)(dst)));
		v1 = _mm256_add_epi32(v1, _mm256_loadu_si256((const __m256i*)(dst + 8)));
		v2 = _mm256_add_epi32(v2, _mm256_loadu_si256((const __m256i*)(dst + 16)));
		v3 = _mm256_add_epi32(v3, _mm256_loadu_si256((const __m256i*)(dst + 24)));

		_mm256_storeu_si256((__m256i*)(dst), v0);
		_mm256_storeu_si256((__m256i*)(dst + 8), v1);
		_mm256_storeu_si256((__m256i*)(dst + 16), v2);
		_mm256_storeu_si256((__m256i*)(dst + 24), v3);
	}

	template<int Blocks>
	SAD_NOINLINE static void sad_tile_avx2(const uchar* feat_data, const size_t feat_step, const uchar* ref_data, const size_t ref_step, const int m0, const int m1, const int n0, const int n4, const int rem, const int h_shift, const int rows_per_chunk, const int d, unsigned int* sad32)
	{
		static_assert(Blocks == 1 || Blocks == 2, "Blocks must be 1 or 2");

		const __m256i zero = _mm256_setzero_si256();
		bool first_chunk = true;

		for(int mb = m0; mb <= m1; mb += rows_per_chunk)
		{
			int me = mb + rows_per_chunk - 1;
			if(me > m1)
				me = m1;

			__m256i acc0a = zero;
			__m256i acc0b = zero;
			__m256i acc1a = zero;
			__m256i acc1b = zero;

			for(int m = mb; m <= me; ++m)
			{
				const uchar* ptr_ref = ref_data + (size_t)m * ref_step;
				const uchar* ptr_feat = feat_data + (size_t)m * feat_step;

				/*
				 * Four horizontal pixels at a time.
				 *
				 * acc?a contains disparities:
				 *   0..7 and 16..23
				 *
				 * acc?b contains disparities:
				 *   8..15 and 24..31
				 */
				for(int n = n0; n < n4; n += 4)
				{
					std::uint32_t feat4;
					std::memcpy(&feat4, ptr_feat + n + h_shift, sizeof(feat4));

					const __m256i v_feat4 = _mm256_set1_epi32((int)feat4);

					const __m256i r00 = _mm256_loadu_si256((const __m256i*)(ptr_ref + n + d));
					const __m256i r08 = _mm256_loadu_si256((const __m256i*)(ptr_ref + n + d + 8));

					acc0a = _mm256_add_epi16(acc0a, _mm256_mpsadbw_epu8(r00, v_feat4, 0));
					acc0b = _mm256_add_epi16(acc0b, _mm256_mpsadbw_epu8(r08, v_feat4, 0));

					if(Blocks == 2)
					{
						const __m256i r32 = _mm256_loadu_si256((const __m256i*)(ptr_ref + n + d + 32));
						const __m256i r40 = _mm256_loadu_si256((const __m256i*)(ptr_ref + n + d + 40));

						acc1a = _mm256_add_epi16(acc1a, _mm256_mpsadbw_epu8(r32, v_feat4, 0));
						acc1b = _mm256_add_epi16(acc1b, _mm256_mpsadbw_epu8(r40, v_feat4, 0));
					}
				}

				/*
				 * sad_ws is odd, so rem is either 1 or 3.
				 *
				 * rem == 3:
				 *     Instead of doing three byte-wise columns,
				 *     process one four-byte block overlapping the
				 *     previous column, then subtract that duplicate.
				 *
				 * rem == 1:
				 *     Process the final column normally.
				 */
				const int n = (rem == 3) ? (n4 - 1) : n4;

				if(rem == 3)
				{
					std::uint32_t feat4;
					std::memcpy(&feat4, ptr_feat + n + h_shift, sizeof(feat4));

					const __m256i v_feat4 = _mm256_set1_epi32((int)feat4);

					const __m256i r00 = _mm256_loadu_si256((const __m256i*)(ptr_ref + n + d));
					const __m256i r08 = _mm256_loadu_si256((const __m256i*)(ptr_ref + n + d + 8));

					acc0a = _mm256_add_epi16(acc0a, _mm256_mpsadbw_epu8(r00, v_feat4, 0));
					acc0b = _mm256_add_epi16(acc0b, _mm256_mpsadbw_epu8(r08, v_feat4, 0));

					if(Blocks == 2)
					{
						const __m256i r32 = _mm256_loadu_si256((const __m256i*)(ptr_ref + n + d + 32));
						const __m256i r40 = _mm256_loadu_si256((const __m256i*)(ptr_ref + n + d + 40));

						acc1a = _mm256_add_epi16(acc1a, _mm256_mpsadbw_epu8(r32, v_feat4, 0));
						acc1b = _mm256_add_epi16(acc1b, _mm256_mpsadbw_epu8(r40, v_feat4, 0));
					}
				}

				const __m256i v_feat1 = _mm256_set1_epi8((char)ptr_feat[n + h_shift]);

				{
					const __m256i v_ref = _mm256_loadu_si256((const __m256i*)(ptr_ref + n + d));
					const __m256i diff = _mm256_sub_epi8(_mm256_max_epu8(v_ref, v_feat1), _mm256_min_epu8(v_ref, v_feat1));
					const __m256i diff_a = _mm256_unpacklo_epi8(diff, zero);
					const __m256i diff_b = _mm256_unpackhi_epi8(diff, zero);

					if(rem == 3)
					{
						acc0a = _mm256_sub_epi16(acc0a, diff_a);
						acc0b = _mm256_sub_epi16(acc0b, diff_b);
					}
					else
					{
						acc0a = _mm256_add_epi16(acc0a, diff_a);
						acc0b = _mm256_add_epi16(acc0b, diff_b);
					}
				}

				if(Blocks == 2)
				{
					const __m256i v_ref = _mm256_loadu_si256((const __m256i*)(ptr_ref + n + d + 32));
					const __m256i diff = _mm256_sub_epi8(_mm256_max_epu8(v_ref, v_feat1), _mm256_min_epu8(v_ref, v_feat1));
					const __m256i diff_a = _mm256_unpacklo_epi8(diff, zero);
					const __m256i diff_b = _mm256_unpackhi_epi8(diff, zero);

					if(rem == 3)
					{
						acc1a = _mm256_sub_epi16(acc1a, diff_a);
						acc1b = _mm256_sub_epi16(acc1b, diff_b);
					}
					else
					{
						acc1a = _mm256_add_epi16(acc1a, diff_a);
						acc1b = _mm256_add_epi16(acc1b, diff_b);
					}
				}
			}

			if(first_chunk)
			{
				sad_store32(sad32 + d, acc0a, acc0b);

				if(Blocks == 2)
					sad_store32(sad32 + d + 32, acc1a, acc1b);

				first_chunk = false;
			}
			else
			{
				sad_add32(sad32 + d, acc0a, acc0b);

				if(Blocks == 2)
					sad_add32(sad32 + d + 32, acc1a, acc1b);
			}
		}
	}

	SAD_NOINLINE static void sad_tail16_avx2(const uchar* feat_data, const size_t feat_step, const uchar* ref_data, const size_t ref_step, const int m0, const int m1, const int n0, const int n4, const int rem, const int h_shift, const int rows_per_chunk, const int d, unsigned int* sad32)
	{
		const __m256i zero = _mm256_setzero_si256();
		bool first_chunk = true;

		for(int mb = m0; mb <= m1; mb += rows_per_chunk)
		{
			int me = mb + rows_per_chunk - 1;
			if(me > m1)
				me = m1;

			/*
			 * 16 contiguous disparity accumulators.
			 *
			 * Low 128-bit lane:  d + 0..7
			 * High 128-bit lane: d + 8..15
			 */
			__m256i acc = zero;

			for(int m = mb; m <= me; ++m)
			{
				const uchar* ptr_ref = ref_data + (size_t)m * ref_step;
				const uchar* ptr_feat = feat_data + (size_t)m * feat_step;

				for(int n = n0; n < n4; n += 4)
				{
					std::uint32_t feat4;
					std::memcpy(&feat4, ptr_feat + n + h_shift, sizeof(feat4));

					const __m128i r0 = _mm_loadu_si128((const __m128i*)(ptr_ref + n + d));
					const __m128i r8 = _mm_loadu_si128((const __m128i*)(ptr_ref + n + d + 8));
					const __m256i v_ref = _mm256_inserti128_si256(_mm256_castsi128_si256(r0), r8, 1);
					const __m256i v_feat4 = _mm256_set1_epi32((int)feat4);

					acc = _mm256_add_epi16(acc, _mm256_mpsadbw_epu8(v_ref, v_feat4, 0));
				}

				const int n = (rem == 3) ? (n4 - 1) : n4;

				if(rem == 3)
				{
					std::uint32_t feat4;
					std::memcpy(&feat4, ptr_feat + n + h_shift, sizeof(feat4));

					const __m128i r0 = _mm_loadu_si128((const __m128i*)(ptr_ref + n + d));
					const __m128i r8 = _mm_loadu_si128((const __m128i*)(ptr_ref + n + d + 8));
					const __m256i v_ref = _mm256_inserti128_si256(_mm256_castsi128_si256(r0), r8, 1);
					const __m256i v_feat4 = _mm256_set1_epi32((int)feat4);

					acc = _mm256_add_epi16(acc, _mm256_mpsadbw_epu8(v_ref, v_feat4, 0));
				}

				const __m128i v_feat1 = _mm_set1_epi8((char)ptr_feat[n + h_shift]);
				const __m128i v_ref1 = _mm_loadu_si128((const __m128i*)(ptr_ref + n + d));
				const __m128i diff = _mm_sub_epi8(_mm_max_epu8(v_ref1, v_feat1), _mm_min_epu8(v_ref1, v_feat1));
				const __m256i diff16 = _mm256_cvtepu8_epi16(diff);

				if(rem == 3)
					acc = _mm256_sub_epi16(acc, diff16);
				else
					acc = _mm256_add_epi16(acc, diff16);
			}

			__m256i out0 = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(acc));
			__m256i out1 = _mm256_cvtepu16_epi32(sad_hi128(acc));

			if(!first_chunk)
			{
				out0 = _mm256_add_epi32(out0, _mm256_loadu_si256((const __m256i*)(sad32 + d)));
				out1 = _mm256_add_epi32(out1, _mm256_loadu_si256((const __m256i*)(sad32 + d + 8)));
			}

			_mm256_storeu_si256((__m256i*)(sad32 + d), out0);
			_mm256_storeu_si256((__m256i*)(sad32 + d + 8), out1);

			first_chunk = false;
		}
	}

	//
	// The high 128 bits of a, as a 128-bit register:
	// permute 64-bit chunks [2,3,0,0] and take the low half.
	//
	static inline __m128i hi128(const __m256i a)
	{
		return _mm256_castsi256_si128(_mm256_permute4x64_epi64(a, 0x0E));
	}

	void SparseStereoBM::computeSADvector_AVX2(const cv::Mat& img_feat, const cv::Mat& img_ref, const int mrow, const int i_start, const int i_end, const int i_feat, const int sad_ws, unsigned int* sad32, unsigned short* sad16)
	{
		detail::checkSad(img_feat, img_ref, mrow, i_start, i_end, i_feat, sad_ws);
		(void)sad16;

		const int wsh = sad_ws / 2;
		const int drange = (i_end >= i_start) ? (i_end - i_start + 1) : (i_start - i_end + 1);
		const int h_shift = (i_feat >= i_start) ? (i_feat - i_start) : (i_start - i_feat);

		// Preserve the measured vector core; handle the final 1..15
		// candidates with exact-width loads and stores. Prefix recursion
		// is at most one level, and uses the original feature centre.
		if (const int partial = drange & 15) {
			const int prefix = drange - partial;
			if (prefix) computeSADvector_AVX2(img_feat,img_ref,mrow,i_start,i_start+prefix-1,i_feat,sad_ws,sad32,sad16);
			const auto* fp = img_feat.ptr<uchar>(mrow-wsh) + i_start-wsh+h_shift;
			const auto* rp = img_ref.ptr<uchar>(mrow-wsh) + i_start-wsh+prefix;
#if SSBM_SAD_EXACT_AVX2
			const int spare = img_ref.cols - (i_start + drange + wsh);
			detail::sadExactPartialAvx2(fp,img_feat.step[0],rp,img_ref.step[0],sad_ws,partial,spare,sad32+prefix);
			return;
#elif SSBM_SAD_SLIDING_AVX2
			if (partial==8) {
				const int spare = img_ref.cols - (i_start + drange + wsh);
				detail::sadSliding8Avx2(fp,img_feat.step[0],rp,img_ref.step[0],sad_ws,spare,sad32+prefix);
				return;
			}
#endif
			detail::sadPartial(fp,img_feat.step[0],rp,img_ref.step[0],sad_ws,partial,sad32+prefix);
			return;
		}
		// The sliding-SAD instructions read up to five unused bytes beyond
		// the last logical candidate. Use the exact-width SSE2 path at a row edge.
		if (sad_ws == 3 || (sad_ws >= 4 && std::int64_t(i_start) + drange - 1 + wsh + 5 >= img_ref.cols))
		{
			computeSADvector_SSE(img_feat, img_ref, mrow, i_start, i_end, i_feat, sad_ws, sad32, sad16);
			return;
		}

		const int m0 = mrow - wsh;
		const int m1 = mrow + wsh;
		const int n0 = i_start - wsh;

		/*
		* Number of horizontal pixels handled by complete
		* 4-byte VPMPSADBW groups.
		*/
		const int n4 = n0 + (sad_ws & ~3);
		const int rem = sad_ws & 3;

		/*
		* A uint16 accumulator can safely contain at most
		*
		*     floor(65535 / 255) = 257
		*
		* individual pixel differences.
		*
		* Chunking by complete rows therefore guarantees
		* no 16-bit wraparound.
		*/
		const int rows_per_chunk = USHRT_MAX / (sad_ws * 255);

		const uchar* feat_data = img_feat.data;
		const uchar* ref_data = img_ref.data;
		const size_t feat_step = img_feat.step;
		const size_t ref_step = img_ref.step;

		int d = 0;

		/*
		* Main path: 64 disparities.
		*
		* This uses four YMM uint16 accumulators:
		*
		*   acc0a / acc0b -> d +  0..31
		*   acc1a / acc1b -> d + 32..63
		*
		* Keeping the tile at 64 avoids excessive register pressure
		* while reusing the feature broadcast between two disparity
		* groups.
		*/
		for(; d + 64 <= drange; d += 64)
			sad_tile_avx2<2>(feat_data, feat_step, ref_data, ref_step, m0, m1, n0, n4, rem, h_shift, rows_per_chunk, d, sad32);

		if(d + 32 <= drange)
		{
			sad_tile_avx2<1>(feat_data, feat_step, ref_data, ref_step, m0, m1, n0, n4, rem, h_shift, rows_per_chunk, d, sad32);
			d += 32;
		}

		/*
		* drange is a multiple of 16, so only a single
		* 16-disparity tail can remain.
		*/
		if(d < drange)
			sad_tail16_avx2(feat_data, feat_step, ref_data, ref_step, m0, m1, n0, n4, rem, h_shift, rows_per_chunk, d, sad32);
	}

#if SSBM_FILTERED_SAD_AVX2 && defined(SSBM_USE_AVX2)
	void detail::filteredSadAvx2(const cv::Mat& img_feat, const cv::Mat& img_ref, const int mrow, const int i_start, const int i_end, const int i_feat, const int sad_ws, unsigned int* sad32, unsigned short* sad16)
	{
		detail::checkSad(img_feat, img_ref, mrow, i_start, i_end, i_feat, sad_ws);
		(void)sad16;
		// Only use the bounded kernel where raw u16 accumulation needs chunking.
		if (sad_ws <= 15 || sad_ws > 31) {
			SparseStereoBM::computeSADvector_AVX2(img_feat,img_ref,mrow,i_start,i_end,i_feat,sad_ws,sad32,sad16); return;
		}

		const int wsh = sad_ws / 2;
		const int drange = (i_end >= i_start) ? (i_end - i_start + 1) : (i_start - i_end + 1);
		const int h_shift = (i_feat >= i_start) ? (i_feat - i_start) : (i_start - i_feat);

		// Preserve the measured vector core; handle the final 1..15
		// candidates with exact-width loads and stores. Prefix recursion
		// is at most one level, and uses the original feature centre.
		if (const int partial = drange & 15) {
			const int prefix = drange - partial;
			if (prefix) detail::filteredSadAvx2(img_feat,img_ref,mrow,i_start,i_start+prefix-1,i_feat,sad_ws,sad32,sad16);
			const auto* fp = img_feat.ptr<uchar>(mrow-wsh) + i_start-wsh+h_shift;
			const auto* rp = img_ref.ptr<uchar>(mrow-wsh) + i_start-wsh+prefix;
#if SSBM_SAD_EXACT_AVX2
			const int spare = img_ref.cols - (i_start + drange + wsh);
			detail::sadExactPartialAvx2(fp,img_feat.step[0],rp,img_ref.step[0],sad_ws,partial,spare,sad32+prefix);
			return;
#elif SSBM_SAD_SLIDING_AVX2
			if (partial==8) {
				const int spare = img_ref.cols - (i_start + drange + wsh);
				detail::sadSliding8Avx2(fp,img_feat.step[0],rp,img_ref.step[0],sad_ws,spare,sad32+prefix);
				return;
			}
#endif
			detail::sadPartial(fp,img_feat.step[0],rp,img_ref.step[0],sad_ws,partial,sad32+prefix);
			return;
		}
		// The sliding-SAD instructions read up to five unused bytes beyond
		// the last logical candidate. Use the exact-width SSE2 path at a row edge.
		if (sad_ws == 3 || (sad_ws >= 4 && std::int64_t(i_start) + drange - 1 + wsh + 5 >= img_ref.cols))
		{
			SparseStereoBM::computeSADvector_SSE(img_feat, img_ref, mrow, i_start, i_end, i_feat, sad_ws, sad32, sad16);
			return;
		}

		const int m0 = mrow - wsh;
		const int m1 = mrow + wsh;
		const int n0 = i_start - wsh;

		/*
		* Number of horizontal pixels handled by complete
		* 4-byte VPMPSADBW groups.
		*/
		const int n4 = n0 + (sad_ws & ~3);
		const int rem = sad_ws & 3;

		/* Trusted Sobel output: ws*ws*62 <= 59582. */
		const int rows_per_chunk = sad_ws; // 0..62 proof; widen only after the complete window

		const uchar* feat_data = img_feat.data;
		const uchar* ref_data = img_ref.data;
		const size_t feat_step = img_feat.step;
		const size_t ref_step = img_ref.step;

		int d = 0;

		/*
		* Main path: 64 disparities.
		*
		* This uses four YMM uint16 accumulators:
		*
		*   acc0a / acc0b -> d +  0..31
		*   acc1a / acc1b -> d + 32..63
		*
		* Keeping the tile at 64 avoids excessive register pressure
		* while reusing the feature broadcast between two disparity
		* groups.
		*/
		for(; d + 64 <= drange; d += 64)
			sad_tile_avx2<2>(feat_data, feat_step, ref_data, ref_step, m0, m1, n0, n4, rem, h_shift, rows_per_chunk, d, sad32);

		if(d + 32 <= drange)
		{
			sad_tile_avx2<1>(feat_data, feat_step, ref_data, ref_step, m0, m1, n0, n4, rem, h_shift, rows_per_chunk, d, sad32);
			d += 32;
		}

		/*
		* drange is a multiple of 16, so only a single
		* 16-disparity tail can remain.
		*/
		if(d < drange)
			sad_tail16_avx2(feat_data, feat_step, ref_data, ref_step, m0, m1, n0, n4, rem, h_shift, rows_per_chunk, d, sad32);
	}
#endif

	//
	// Subpixel uses full-precision register reductions for wide windows.
	// Legacy narrow-window controls retain safe 16-bit accumulation.
	void SparseStereoBM::computeSubpixelDisparity_AVX2(const cv::Mat& img_l, const cv::Mat& img_r, const int mrow, const int i_feat, int ipl_ws, const unsigned int sad_min, float& dispval, unsigned short* sad16)
	{
		(void)sad_min;
		ipl_ws = detail::subpixelWidth(img_l, img_r, mrow, i_feat, ipl_ws, dispval);
		// Legacy 16-bit kernels are safe only through 16x16 (65280).
		// Wider windows always use the full-precision register implementation.
		if (SSBM_SUBPIXEL_AVX2_REGISTER || ipl_ws > 16) {
			if (!ipl_ws) return;
			const int top = mrow - ipl_ws/2 + 1;
			const int x = i_feat - ipl_ws/2 + 1;
			const auto* l = img_l.ptr<uchar>(top) + x;
			const auto* r = img_r.ptr<uchar>(top) + x - static_cast<int>(dispval);
			const size_t ls = img_l.step[0], rs = img_r.step[0];
			using Wide = detail::SubAvx2;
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
				auto add_slot = [](unsigned short* slot, const __m256i R)
				{
					// Sum of all 32 bytes: words 0+2 of lo128 and words 0+2 of hi128.
					const __m128i lo = _mm256_castsi256_si128(R);
					const __m128i hi = hi128(R);
					const __m128i both = _mm_add_epi32(lo, hi);
					const int sum = _mm_cvtsi128_si32(both) + _mm_extract_epi32(both, 2);
					__m128i s = _mm_loadu_si128((const __m128i*)slot);
					s = _mm_add_epi16(s, _mm_set_epi16(0,0,0,0,0,0,0,sum));
					_mm_storeu_si128((__m128i*)slot, s);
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

					{ // n = -1 : slots 0, 1, 2
						const __m256i v1 = _mm256_and_si256(_mm256_loadu_si256((const __m256i*)(ptr_r + r_off - 1)), cmask256);
						const __m256i v2 = _mm256_and_si256(_mm256_loadu_si256((const __m256i*)(ptr_r + r_off)), cmask256);
						const __m256i ipl   = _mm256_avg_epu8(v1, v2);
						const __m256i iplvl = _mm256_avg_epu8(v1, ipl);
						const __m256i iplvr = _mm256_avg_epu8(v2, ipl);
						add_slot(sad16 + 8*0, _mm256_sad_epu8(v_l, iplvl));
						add_slot(sad16 + 8*1, _mm256_sad_epu8(v_l, ipl));
						add_slot(sad16 + 8*2, _mm256_sad_epu8(v_l, iplvr));
					}
					{ // n = 0 : slots 3, 4, 5
						const __m256i v1 = _mm256_and_si256(_mm256_loadu_si256((const __m256i*)(ptr_r + r_off)), cmask256);
						const __m256i v2 = _mm256_and_si256(_mm256_loadu_si256((const __m256i*)(ptr_r + r_off + 1)), cmask256);
						const __m256i ipl   = _mm256_avg_epu8(v1, v2);
						const __m256i iplvl = _mm256_avg_epu8(v1, ipl);
						const __m256i iplvr = _mm256_avg_epu8(v2, ipl);
						add_slot(sad16 + 8*3, _mm256_sad_epu8(v_l, iplvl));
						add_slot(sad16 + 8*4, _mm256_sad_epu8(v_l, ipl));
						add_slot(sad16 + 8*5, _mm256_sad_epu8(v_l, iplvr));
					}
					{ // n = 1 : slot 6
						// The SSE version reads this slot at i_start - dispval + d
						// (no n offset) - the same 32 bytes as v2 above.
						const __m256i ipl = _mm256_and_si256(_mm256_loadu_si256((const __m256i*)(ptr_r + r_off)), cmask256);
						add_slot(sad16 + 8*6, _mm256_sad_epu8(v_l, ipl));
					}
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
	// AVX2 variant of prefilterXSobel().
	//
	// The 8-pixel SIMD kernel of the SSE version is lifted to 16-pixel
	// blocks: each block computes exactly what the two corresponding 8-pixel
	// SSE iterations compute (same pixel ranges, same arithmetic), then
	// stores 16 bytes per output row at once. The 8-pixel 128-bit remainder
	// and the scalar tail are kept identical to the SSE version.
	//
	void SparseStereoBM::prefilterXSobel_AVX2(const cv::Mat& src, cv::Mat& dst, int ftzero)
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
#if !SSBM_SOBEL_AVX2_PACK
				const __m128i ftz  = _mm_set1_epi16((short)ftzero);
				const __m128i ftz2 = _mm_set1_epi8(CV_CAST_8U(ftzero*2));
#endif

				// 16-pixel blocks (two 8-pixel SSE iterations each).
				// The fourth-row term uses the actual next row (srow3).
				for( ; x + 15 <= size.width-9; x += 16 )
				{
					// c holds srow*[x-1..x+14], d holds srow*[x+1..x+16] (16
					// zero-extended 16-bit lanes each; the remaining 8 lanes are zero).
					// Each 16-byte block is contiguous in memory, so one 128-bit load
					// + one PUNPCKLVBW (_mm256_cvtepu8_epi16) yields the same register
					// content as the former 2x PUNPCKLBW + INSERTQ widen16() dance.
					__m256i c0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(srow0 + x - 1)));
					__m256i c1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(srow1 + x - 1)));
					__m256i c2 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(srow2 + x - 1)));
					__m256i c3 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(srow3 + x - 1)));
					__m256i d0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(srow0 + x + 1)));
					__m256i d1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(srow1 + x + 1)));
					__m256i d2 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(srow2 + x + 1)));
					__m256i d3 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(srow3 + x + 1)));

					// per-16-bit-lane differences
					d0 = _mm256_sub_epi16(d0, c0);
					d1 = _mm256_sub_epi16(d1, c1);
					d2 = _mm256_sub_epi16(d2, c2);
					d3 = _mm256_sub_epi16(d3, c3);

					// v0 = d0 + 2*d1 + d2, v1 = d1 + 2*d2 + d3
					__m256i v0 = _mm256_add_epi16(d0, _mm256_add_epi16(d2, _mm256_add_epi16(d1, d1)));
					__m256i v1 = _mm256_add_epi16(d1, _mm256_add_epi16(d3, _mm256_add_epi16(d2, d2)));

#if SSBM_SOBEL_AVX2_PACK
					detail::sobelPackAvx2(v0,v1,_mm256_set1_epi16(static_cast<short>(ftzero)),_mm256_set1_epi8(CV_CAST_8U(ftzero*2)),dptr0+x,dptr1+x);
#else
					// +ftzero, saturate to uint8, clamp to [0, 2*ftzero].
					// 256-bit PACKUSWB interleaves the operands per 128-bit lane,
					// so pack each 128-bit half separately and re-arrange:
					//   lo = [v0(0..7)  | v1(0..7)]   hi = [v0(8..15) | v1(8..15)]
					//   row y   = [v0(0..7)  | v0(8..15)]
					//   row y+1 = [v1(0..7)  | v1(8..15)]
					const __m128i v0l = _mm256_castsi256_si128(v0), v0h = hi128(v0);
					const __m128i v1l = _mm256_castsi256_si128(v1), v1h = hi128(v1);
					const __m128i lo = _mm_packus_epi16(_mm_add_epi16(v0l, ftz), _mm_add_epi16(v1l, ftz));
					const __m128i hi = _mm_packus_epi16(_mm_add_epi16(v0h, ftz), _mm_add_epi16(v1h, ftz));

					_mm_storeu_si128((__m128i*)(dptr0 + x), _mm_min_epu8(_mm_unpacklo_epi64(lo, hi), ftz2));
					_mm_storeu_si128((__m128i*)(dptr1 + x), _mm_min_epu8(_mm_unpackhi_epi64(lo, hi), ftz2));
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

	void SparseStereoBM::sampleCorrelationSAD_AVX2(const cv::Mat& img_l, const cv::Mat& img_r, const std::vector<cv::KeyPoint>& kpts, std::vector<float>& disparity, int SADWindowSize, bool subpixel_resolution)
	{
		if (!cpuHasAVX2())
		{
			sampleCorrelationSAD(img_l, img_r, kpts, disparity, SADWindowSize, subpixel_resolution);
			return;
		}

		const int dmax = _nDisparities;
		const int wsh = SADWindowSize / 2;
		const int ipl_ws = SUB_PIXEL_DISPARITY_WINDOW_SIZE;
		const int buf_size = (dmax > 0) ? dmax : 1;

		disparity.clear();
		disparity.resize(kpts.size());

		std::vector<unsigned int> sad32(buf_size);
		std::vector<unsigned short> sad16_scratch(buf_size);
		std::vector<unsigned short> subpixel_scratch(7 * 8);

		for (size_t idx = 0; idx < kpts.size(); idx++)
		{
			if (!detail::validKeypoint(img_l, img_r, kpts[idx].pt, wsh))
			{
				disparity[idx] = FLT_MAX;
				continue;
			}
			const int mrow = static_cast<int>(kpts[idx].pt.y);
			const int i_feat = static_cast<int>(kpts[idx].pt.x);

			const int drange = std::min(dmax, i_feat-wsh+1);

			const int i_start = i_feat - drange + 1;
			const int i_end = i_feat;

			std::memset(sad32.data(), 0, static_cast<size_t>(drange) * sizeof(unsigned int));
			if (drange > 0)
			{
				SparseStereoBM::computeSADvector_AVX2(img_l, img_r, mrow, i_start, i_end, i_feat, SADWindowSize, sad32.data(), sad16_scratch.data());

				int sad_min0, sad_min1, idx0, idx1;
				findLocalMinima<unsigned int>(sad32.data(), drange, &sad_min0, &sad_min1, &idx0, &idx1);
				if (idx0 < 0) { disparity[idx] = FLT_MAX; continue; }

				float dispval = static_cast<float>(drange - idx0 - 1);

				bool cons_check_passed = true;
				if (mycv::detail::needsConsistency(sad_min0,sad_min1,idx1,UNIQUENESS_RATIO))
				{
					const int i_feat_rev = i_start + idx0;
					int sad_min0_rev;

					std::memset(sad32.data(), 0, static_cast<size_t>(drange) * sizeof(unsigned int));
					SparseStereoBM::computeSADvector_AVX2(img_r, img_l, mrow, i_start, i_end, i_feat_rev, SADWindowSize, sad32.data(), sad16_scratch.data());

					findLocalMinima<unsigned int>(sad32.data(), drange, &sad_min0_rev, &sad_min1, &idx0, &idx1);
					cons_check_passed = (idx0 == (drange - 1));
				}

				if (cons_check_passed)
				{
					if (subpixel_resolution)
						SparseStereoBM::computeSubpixelDisparity_AVX2(img_l, img_r, mrow, i_feat, ipl_ws, sad_min0, dispval, subpixel_scratch.data());
					disparity[idx] = static_cast<float>(-dispval);
				}
				else
					disparity[idx] = static_cast<float>(FLT_MAX);
			}
			else
				disparity[idx] = static_cast<float>(FLT_MAX);
		}
	}

}

#else

// This translation unit was compiled without -mavx2: the "AVX2" entry
// points forward to the SSE implementations and the dispatcher reports
// AVX2 as unavailable, so behaviour is unchanged.
namespace mycv
{

	void SparseStereoBM::computeSADvector_AVX2(const cv::Mat& img_feat, const cv::Mat& img_ref, const int mrow, const int i_start, const int i_end, const int i_feat, const int sad_ws, unsigned int* sad32, unsigned short* sad16)
	{
		if (cpuHasSSE2()) computeSADvector_SSE(img_feat, img_ref, mrow, i_start, i_end, i_feat, sad_ws, sad32, sad16);
		else computeSADvector(img_feat, img_ref, mrow, i_start, i_end, i_feat, sad_ws, sad32, sad16);
	}

	void SparseStereoBM::computeSubpixelDisparity_AVX2(const cv::Mat& img_l, const cv::Mat& img_r, const int mrow, const int i_feat, int ipl_ws, const unsigned int sad_min, float& dispval, unsigned short* sad16)
	{
		if (cpuHasSSE2()) computeSubpixelDisparity_SSE(img_l, img_r, mrow, i_feat, ipl_ws, sad_min, dispval, sad16);
		else computeSubpixelDisparity(img_l, img_r, mrow, i_feat, ipl_ws, sad_min, dispval, sad16);
	}

	void SparseStereoBM::prefilterXSobel_AVX2(const cv::Mat& src, cv::Mat& dst, int ftzero)
	{
		if (cpuHasSSE2()) prefilterXSobel_SSE(src, dst, ftzero);
		else prefilterXSobel(src, dst, ftzero);
	}

	void SparseStereoBM::sampleCorrelationSAD_AVX2(const cv::Mat& img_l, const cv::Mat& img_r, const std::vector<cv::KeyPoint>& kpts, std::vector<float>& disparity, int SADWindowSize, bool subpixel_resolution)
	{
		sampleCorrelationSAD(img_l, img_r, kpts, disparity, SADWindowSize, subpixel_resolution);
	}

}

#endif
