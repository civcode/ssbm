======================================================================
AVX2
======================================================================

#include <immintrin.h>
#include <climits>
#include <cstdint>
#include <cstring>

#if defined(_MSC_VER)
#define SAD_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
#define SAD_NOINLINE __attribute__((noinline))
#else
#define SAD_NOINLINE
#endif

namespace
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
}

void SparseStereoBM::computeSADvector_AVX2(const cv::Mat& img_feat, const cv::Mat& img_ref, const int mrow, const int i_start, const int i_end, const int i_feat, const int sad_ws, unsigned int* sad32, unsigned short* sad16)
{
	(void)sad16;

	const int wsh = sad_ws / 2;
	const int drange = (i_end >= i_start) ? (i_end - i_start + 1) : (i_start - i_end + 1);
	const int h_shift = (i_feat >= i_start) ? (i_feat - i_start) : (i_start - i_feat);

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



















=============================================================================
SSE
=============================================================================


static inline void flushSAD16x16_SSE2(unsigned int* dst, const __m128i acc_lo, const __m128i acc_hi, const bool add)
{
	const __m128i zero = _mm_setzero_si128();

	__m128i v0 = _mm_unpacklo_epi16(acc_lo, zero);
	__m128i v1 = _mm_unpackhi_epi16(acc_lo, zero);
	__m128i v2 = _mm_unpacklo_epi16(acc_hi, zero);
	__m128i v3 = _mm_unpackhi_epi16(acc_hi, zero);

	if(add)
	{
		v0 = _mm_add_epi32(v0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst)));
		v1 = _mm_add_epi32(v1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + 4)));
		v2 = _mm_add_epi32(v2, _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + 8)));
		v3 = _mm_add_epi32(v3, _mm_loadu_si128(reinterpret_cast<const __m128i*>(dst + 12)));
	}

	_mm_storeu_si128(reinterpret_cast<__m128i*>(dst), v0);
	_mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 4), v1);
	_mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 8), v2);
	_mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 12), v3);
}

void SparseStereoBM::computeSADvector(const cv::Mat& img_feat, const cv::Mat& img_ref, const int mrow, const int i_start, const int i_end, const int i_feat, const int sad_ws, unsigned int* sad32, unsigned short* sad16)
{
	(void)sad16;

	const int wsh = sad_ws / 2;
	const int drange = abs(i_end - i_start) + 1;
	const int h_shift = abs(i_feat - i_start);

	CV_Assert((drange & 15) == 0);
	CV_Assert(sad_ws > 0 && (sad_ws & 1) != 0);
	CV_Assert(sad_ws <= 257);

	const int m0 = mrow - wsh;
	const int m1 = mrow + wsh;
	const int ref_x0 = i_start - wsh;
	const int feat_x0 = ref_x0 + h_shift;

	/*
	 * 65535 / 255 = 257.
	 *
	 * Keep at most 257 pixel differences in each uint16 lane before
	 * widening to uint32.
	 *
	 * Since a complete row contributes sad_ws pixels:
	 */
	const int rows_per_chunk = 257 / sad_ws;

	const uchar* feat_data = img_feat.data;
	const uchar* ref_data = img_ref.data;

	const size_t feat_step = img_feat.step[0];
	const size_t ref_step = img_ref.step[0];

	const __m128i zero = _mm_setzero_si128();

	int d = 0;

	/*
	 * Main path: 32 disparities at once.
	 *
	 * Four XMM registers hold:
	 *
	 *   acc0_lo : d +  0..7
	 *   acc0_hi : d +  8..15
	 *   acc1_lo : d + 16..23
	 *   acc1_hi : d + 24..31
	 */
	for(; d + 32 <= drange; d += 32)
	{
		bool first_chunk = true;

		for(int mb = m0; mb <= m1; mb += rows_per_chunk)
		{
			int me = mb + rows_per_chunk - 1;

			if(me > m1)
				me = m1;

			__m128i acc0_lo = zero;
			__m128i acc0_hi = zero;
			__m128i acc1_lo = zero;
			__m128i acc1_hi = zero;

			for(int m = mb; m <= me; ++m)
			{
				const uchar* ptr_feat = feat_data + static_cast<size_t>(m) * feat_step + feat_x0;
				const uchar* ptr_ref = ref_data + static_cast<size_t>(m) * ref_step + ref_x0 + d;

				for(int n = 0; n < sad_ws; ++n)
				{
					const __m128i v_feat = _mm_set1_epi8(static_cast<char>(*ptr_feat));

					const __m128i v_ref0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr_ref));
					const __m128i diff0 = _mm_adds_epu8(_mm_subs_epu8(v_ref0, v_feat), _mm_subs_epu8(v_feat, v_ref0));

					acc0_lo = _mm_add_epi16(acc0_lo, _mm_unpacklo_epi8(diff0, zero));
					acc0_hi = _mm_add_epi16(acc0_hi, _mm_unpackhi_epi8(diff0, zero));

					const __m128i v_ref1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr_ref + 16));
					const __m128i diff1 = _mm_adds_epu8(_mm_subs_epu8(v_ref1, v_feat), _mm_subs_epu8(v_feat, v_ref1));

					acc1_lo = _mm_add_epi16(acc1_lo, _mm_unpacklo_epi8(diff1, zero));
					acc1_hi = _mm_add_epi16(acc1_hi, _mm_unpackhi_epi8(diff1, zero));

					++ptr_feat;
					++ptr_ref;
				}
			}

			flushSAD16x16_SSE2(sad32 + d, acc0_lo, acc0_hi, !first_chunk);
			flushSAD16x16_SSE2(sad32 + d + 16, acc1_lo, acc1_hi, !first_chunk);

			first_chunk = false;
		}
	}

	/*
	 * drange is a multiple of 16, therefore only one
	 * 16-disparity block can remain.
	 */
	if(d < drange)
	{
		bool first_chunk = true;

		for(int mb = m0; mb <= m1; mb += rows_per_chunk)
		{
			int me = mb + rows_per_chunk - 1;

			if(me > m1)
				me = m1;

			__m128i acc_lo = zero;
			__m128i acc_hi = zero;

			for(int m = mb; m <= me; ++m)
			{
				const uchar* ptr_feat = feat_data + static_cast<size_t>(m) * feat_step + feat_x0;
				const uchar* ptr_ref = ref_data + static_cast<size_t>(m) * ref_step + ref_x0 + d;

				for(int n = 0; n < sad_ws; ++n)
				{
					const __m128i v_feat = _mm_set1_epi8(static_cast<char>(*ptr_feat));
					const __m128i v_ref = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr_ref));

					const __m128i diff = _mm_adds_epu8(_mm_subs_epu8(v_ref, v_feat), _mm_subs_epu8(v_feat, v_ref));

					acc_lo = _mm_add_epi16(acc_lo, _mm_unpacklo_epi8(diff, zero));
					acc_hi = _mm_add_epi16(acc_hi, _mm_unpackhi_epi8(diff, zero));

					++ptr_feat;
					++ptr_ref;
				}
			}

			flushSAD16x16_SSE2(sad32 + d, acc_lo, acc_hi, !first_chunk);

			first_chunk = false;
		}
	}
}





===========================================================================
AVX512BW
===========================================================================

#include <immintrin.h>
#include <climits>
#include <cstdint>
#include <cstring>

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
	(void)sad16;

	const int wsh = sad_ws / 2;
	const int drange = abs(i_end - i_start) + 1;
	const int h_shift = abs(i_feat - i_start);

	CV_Assert((drange & 15) == 0);
	CV_Assert(sad_ws > 0);
	CV_Assert((sad_ws & 1) != 0);
	CV_Assert(sad_ws <= 257);

	const int m0 = mrow - wsh;
	const int m1 = mrow + wsh;
	const int ref_x0 = i_start - wsh;
	const int feat_x0 = ref_x0 + h_shift;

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

	int d = 0;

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
}



