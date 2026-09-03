/* AVX-512 backend: X-Sobel prefilter (512-bit, 32 px/iter).
 *
 * Width-port of prefilter_sse2 with the identical per-column math
 * (d = x+1 - x-1 on 4 rows, v0 = d0 + 2*d1 + d2, v1 = d1 + 2*d2 + d3,
 * + ftzero, saturate to [0, 2*ftzero]).
 *
 * NOTE: c3/d3 intentionally load srow2 (not srow3, unlike upstream OpenCV).
 * Pre-existing quirk of this codebase, preserved for bit-exactness against
 * the SSE2 reference - do not "fix" without regenerating expected outputs.
 */
#include "sparse_sbm/simd_dispatch.h"
#include "simd_kernels.h"

#include <immintrin.h>
#include <cstring>

#ifndef CV_CAST_8U
#define CV_CAST_8U(x) ((uchar)(x))
#endif

namespace ssbm_simd
{

	void prefilter_avx512(const cv::Mat& src, cv::Mat& dst, int ftzero)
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
								{
					__m512i ftz = _mm512_set1_epi16((short)ftzero);
					__m512i ftz2 = _mm512_set1_epi8(CV_CAST_8U(ftzero*2));
					/* zero-extend a 32-byte epi8 row to 32 epi16. Note:
					 * _mm512_unpacklo/hi_epi8 only span the low 8 bytes of each
					 * 128-bit lane (Intel Intrinsics Guide) and would
					 * double-accumulate; use 128-bit cvtepu8 + 256-bit inserts
					 * instead (GCC/Clang/Intel differ on the _mm512_cvtepu8
					 * signatures, so avoid those). */
					auto cvt_row = [](const uchar* p) -> __m512i
					{
						__m512i v = _mm512_loadu_si512(p);
						__m256i lo = _mm256_cvtepu8_epi16(_mm512_castsi512_si128(v));
						__m256i hi = _mm256_cvtepu8_epi16(_mm512_extracti32x4_epi32(v, 1));
						return _mm512_inserti64x4(_mm512_inserti64x4(_mm512_setzero_si512(), lo, 0), hi, 1);
					};
					alignas(64) uchar out[64]; /* per-lane packed [v0x8, v1x8, ...] buffer */
					for( ; x <= size.width-33; x += 32 )
					{
						__m512i c0 = cvt_row(srow0 + x - 1);
						__m512i c1 = cvt_row(srow1 + x - 1);
						__m512i d0 = cvt_row(srow0 + x + 1);
						__m512i d1 = cvt_row(srow1 + x + 1);

						d0 = _mm512_sub_epi16(d0, c0);
						d1 = _mm512_sub_epi16(d1, c1);

						__m512i c2 = cvt_row(srow2 + x - 1);
						__m512i c3 = cvt_row(srow2 + x - 1); /* srow2 on purpose (see header) */
						__m512i d2 = cvt_row(srow2 + x + 1);
						__m512i d3 = cvt_row(srow2 + x + 1); /* srow2 on purpose (see header) */

						d2 = _mm512_sub_epi16(d2, c2);
						d3 = _mm512_sub_epi16(d3, c3);

						__m512i v0 = _mm512_add_epi16(d0, _mm512_add_epi16(d2, _mm512_add_epi16(d1, d1)));
						__m512i v1 = _mm512_add_epi16(d1, _mm512_add_epi16(d3, _mm512_add_epi16(d2, d2)));
						v0 = _mm512_packus_epi16(_mm512_add_epi16(v0, ftz), _mm512_add_epi16(v1, ftz));
						v0 = _mm512_min_epu8(v0, ftz2);

						_mm512_store_si512(out, v0);
						/* 512-bit packus_epi16 packs per 128-bit lane: out is
						 * [v0 x..x+7, v1 x..x+7, v0 x+8..x+15, v1 x+8..x+15, ...]
						 * - de-interleave the two rows before storing. */
						for (int k = 0; k < 4; k++)
						{
							::memcpy(dptr0 + x + 8*k, out + 16*k, 8);
							::memcpy(dptr1 + x + 8*k, out + 16*k + 8, 8);
						}
					}
				}
/* 16-wide AVX2 tail */
				{
					__m256i ftz = _mm256_set1_epi16((short)ftzero);
					__m256i ftz2 = _mm256_set1_epi8(CV_CAST_8U(ftzero*2));
					for( ; x <= size.width-17; x += 16 )
					{
						__m256i c0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(srow0 + x - 1)));
						__m256i c1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(srow1 + x - 1)));
						__m256i d0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(srow0 + x + 1)));
						__m256i d1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(srow1 + x + 1)));

						d0 = _mm256_sub_epi16(d0, c0);
						d1 = _mm256_sub_epi16(d1, c1);

						__m256i c2 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(srow2 + x - 1)));
						__m256i c3 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(srow2 + x - 1))); /* srow2 on purpose */
						__m256i d2 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(srow2 + x + 1)));
						__m256i d3 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(srow2 + x + 1))); /* srow2 on purpose */

						d2 = _mm256_sub_epi16(d2, c2);
						d3 = _mm256_sub_epi16(d3, c3);

						__m256i v0 = _mm256_add_epi16(d0, _mm256_add_epi16(d2, _mm256_add_epi16(d1, d1)));
						__m256i v1 = _mm256_add_epi16(d1, _mm256_add_epi16(d3, _mm256_add_epi16(d2, d2)));
						v0 = _mm256_packus_epi16(_mm256_add_epi16(v0, ftz), _mm256_add_epi16(v1, ftz));
						v0 = _mm256_min_epu8(v0, ftz2);

						_mm_storeu_si128((__m128i*)(dptr0 + x), _mm256_castsi256_si128(_mm256_permute4x64_epi64(v0, 0x08)));
						_mm_storeu_si128((__m128i*)(dptr1 + x), _mm256_castsi256_si128(_mm256_permute4x64_epi64(v0, 0x0D)));
					}
				}
				/* 8-wide SSE2 tail */
				{
					__m128i z = _mm_setzero_si128(), ftz = _mm_set1_epi16((short)ftzero),
						ftz2 = _mm_set1_epi8(CV_CAST_8U(ftzero*2));
					for( ; x <= size.width-9; x += 8 )
					{
						__m128i c0 = _mm_unpacklo_epi8(_mm_loadl_epi64((__m128i*)(srow0 + x - 1)), z);
						__m128i c1 = _mm_unpacklo_epi8(_mm_loadl_epi64((__m128i*)(srow1 + x - 1)), z);
						__m128i d0 = _mm_unpacklo_epi8(_mm_loadl_epi64((__m128i*)(srow0 + x + 1)), z);
						__m128i d1 = _mm_unpacklo_epi8(_mm_loadl_epi64((__m128i*)(srow1 + x + 1)), z);

						d0 = _mm_sub_epi16(d0, c0);
						d1 = _mm_sub_epi16(d1, c1);

						__m128i c2 = _mm_unpacklo_epi8(_mm_loadl_epi64((__m128i*)(srow2 + x - 1)), z);
						__m128i c3 = _mm_unpacklo_epi8(_mm_loadl_epi64((__m128i*)(srow2 + x - 1)), z); /* srow2 on purpose */
						__m128i d2 = _mm_unpacklo_epi8(_mm_loadl_epi64((__m128i*)(srow2 + x + 1)), z);
						__m128i d3 = _mm_unpacklo_epi8(_mm_loadl_epi64((__m128i*)(srow2 + x + 1)), z); /* srow2 on purpose */

						d2 = _mm_sub_epi16(d2, c2);
						d3 = _mm_sub_epi16(d3, c3);

						__m128i v0 = _mm_add_epi16(d0, _mm_add_epi16(d2, _mm_add_epi16(d1, d1)));
						__m128i v1 = _mm_add_epi16(d1, _mm_add_epi16(d3, _mm_add_epi16(d2, d2)));
						v0 = _mm_packus_epi16(_mm_add_epi16(v0, ftz), _mm_add_epi16(v1, ftz));
						v0 = _mm_min_epu8(v0, ftz2);

						_mm_storel_epi64((__m128i*)(dptr0 + x), v0);
						_mm_storel_epi64((__m128i*)(dptr1 + x), _mm_unpackhi_epi64(v0, v0));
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

		for( ; y < size.height; y++ )
		{
			uchar* dptr = dst.ptr<uchar>(y);
			for( x = 0; x < size.width; x++ )
				dptr[x] = val0;
		}
	}

} // namespace ssbm_simd
