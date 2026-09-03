/* SSE2 backend: X-Sobel prefilter.
 *
 * Verbatim port of the original SparseStereoBM::prefilterXSobel (only the
 * class scope was removed). Reference implementation for the AVX2/AVX-512
 * prefilter backends.
 *
 * NOTE: the c3/d3 rows intentionally load srow2 (not srow3, unlike upstream
 * OpenCV). This is a pre-existing quirk of this codebase; changing it would
 * change the output, so it is preserved here AND in the wider backends to
 * keep all backends bit-exact against the reference.
 */
#include "sparse_sbm/simd_dispatch.h"
#include "simd_kernels.h"

#include <immintrin.h>

/* OpenCV 4 compatibility: CV_CAST_8U was removed in OpenCV 4.
 * Restore its OpenCV 3 semantics for the SSE prefilter below. */
#ifndef CV_CAST_8U
#define CV_CAST_8U(x) ((uchar)(x))
#endif

namespace ssbm_simd
{

	void prefilter_sse2(const cv::Mat& src, cv::Mat& dst, int ftzero)
	{
		int x, y;
		const int OFS = 256*4, TABSZ = OFS*2 + 256;
		uchar tab[TABSZ];
		cv::Size size = src.size();

		/* initialize dst */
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
	        
		#if CV_SSE2
			if( useSIMD )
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
					__m128i c3 = _mm_unpacklo_epi8(_mm_loadl_epi64((__m128i*)(srow2 + x - 1)), z);
					__m128i d2 = _mm_unpacklo_epi8(_mm_loadl_epi64((__m128i*)(srow2 + x + 1)), z);
					__m128i d3 = _mm_unpacklo_epi8(_mm_loadl_epi64((__m128i*)(srow2 + x + 1)), z);
	                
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
		#endif
	        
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
