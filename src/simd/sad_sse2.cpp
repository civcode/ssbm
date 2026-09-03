/* SSE2 backend: SAD vector + subpixel kernels.
 *
 * Verbatim port of the original SparseStereoBM::computeSADvector /
 * computeSubpixelDisparity bodies (only the class scope was removed). This
 * backend is the bit-exact reference for the AVX2/AVX-512 backends and the
 * guaranteed fallback for CPUs without AVX2.
 *
 * NOTE: compiled with -msse4.1 (the subpixel kernel uses _mm_sad_epu8);
 * the SAD vector kernel itself is plain SSE2.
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

	void sad_vector_sse2(const cv::Mat& img_feat, const cv::Mat& img_ref, const int mrow, const int i_start, const int i_end, const int i_feat, const int sad_ws, unsigned int* sad32, unsigned short* sad16)
	{
		/* start forward path of stereo matching */
		int wsh = sad_ws/2;
		int nloops;
		int drange = abs(i_end-i_start)+1;
		int h_shift = abs(i_feat-i_start); 

		int max_sad = sad_ws*sad_ws*255; 
		/*large sad window size  can cause overflow in sad[ushort]*/
		bool overflow_possible = false;
		if(max_sad>USHRT_MAX) overflow_possible = true;

		bool coppied_sad16 = false;
		
		/* sad16 is a caller-provided scratch buffer (>= drange elements,
		 * 64-byte aligned), so no allocation is needed here; it is zeroed
		 * before use */
		memset(sad16, 0, drange*sizeof(ushort));

		nloops=0;
		for(int m=mrow-wsh; m<=mrow+wsh; m++)	//rows
		{
			const uchar* ptr_ref = img_ref.ptr<uchar>(m); //points to start of current img row
			const uchar* ptr_feat = img_feat.ptr<uchar>(m);
			
			for(int n=i_start-wsh; n<=i_start+wsh; n++)	//cols
			{
				__m128i v_feat = _mm_set1_epi8((char)(*(ptr_feat+n+h_shift)));
				__m128i z = _mm_setzero_si128();

				for(int d=0; d<drange; d+=16)
				{
					__m128i v_ref = _mm_loadu_si128((__m128i*)(ptr_ref+n+d));		
					__m128i diff = _mm_adds_epu8(_mm_subs_epu8(v_ref,v_feat),_mm_subs_epu8(v_feat,v_ref));
					
					__m128i sad_l = _mm_load_si128((__m128i*)(sad16 + d));
					__m128i sad_h = _mm_load_si128((__m128i*)(sad16 + d + 8));

					sad_l = _mm_add_epi16(sad_l, _mm_unpacklo_epi8(diff,z));
					sad_h = _mm_add_epi16(sad_h, _mm_unpackhi_epi8(diff,z));

					_mm_store_si128((__m128i*)(sad16 + d), sad_l);
					_mm_store_si128((__m128i*)(sad16 + d + 8), sad_h);
				}
				nloops++;
			}
			if(overflow_possible && ((nloops+sad_ws)*255>USHRT_MAX)) 
			{/*at this point overflow could occur 
			(nloops) values have been added to sad[i]
			(nloops+sad_ws) values would have been added after the next loop over cols
			therefore an overflow could occur during the next loop
			sad has to be copied to larger type (ushort -> uint) */
				for(int i=0; i<drange; i++)
					sad32[i] += (unsigned int)sad16[i];
				memset(sad16, 0, drange*sizeof(ushort));
				nloops = 0;
				coppied_sad16 = true;
			}
		}
		/* end forward path of stereo matching */

		if(!overflow_possible || (overflow_possible && !coppied_sad16)) 
		{//all data is in sad16 -> copy to sad32
			for(int i=0; i<drange; i++)
			{
				sad32[i] = static_cast<unsigned int>(sad16[i]);
			}
		}
		/* clean up: nothing to free, sad16 is owned by the caller */

	}

	void subpixel_sse2(const cv::Mat& img_l, const cv::Mat& img_r, const int mrow, const int i_feat, int ipl_ws, const unsigned int sad_min, float& dispval, unsigned short* sad16)
	{
		(void)sad_min; /* keep the (reference) signature; unused, as originally */
		int max_ipl_ws; 

		/* find max interpolation window size */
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
			/* sad16 is a caller-provided scratch buffer (7*8 ushorts,
			 * 64-byte aligned); it is zeroed before use */
			memset(sad16, 0, 7*8*sizeof(ushort));
			
			for(int m=mrow-wsh+1; m<=mrow+wsh; m++)		//rows
			{
				const uchar* ptr_l = img_l.ptr<uchar>(m);	//points to start of current img row
				const uchar* ptr_r = img_r.ptr<uchar>(m); 

				__m128i z = _mm_setzero_si128();
				
				for(int d=0; d<ipl_ws; d+=16)	//cols
				{
					__m128i v_l = _mm_loadu_si128((__m128i*)(ptr_l+i_start+d));	//load feature data

					for(int n=-1; n<2; n++)	//left-right-middle
					{
						__m128i ipl_v, ipl_vl, ipl_vr;
						__m128i sad_epu8, sad_epu8l, sad_epu8r, sad_epu16, sad_epu16l, sad_epu16r;
						if(n==1)
						{/* no interpolation; take right image values directly */
							ipl_v = _mm_loadu_si128((__m128i*)(ptr_r+i_start-static_cast<int>(dispval)+d));
							
							sad_epu8   = _mm_sad_epu8(v_l,ipl_v);
							sad_epu16  = _mm_load_si128((__m128i*)(sad16 + 8*(3*n+3)));
							
							sad_epu16 = _mm_add_epi16(sad_epu16, _mm_unpacklo_epi64(sad_epu8,z));
							sad_epu16 = _mm_add_epi16(sad_epu16, _mm_unpackhi_epi64(sad_epu8,z));

							_mm_store_si128((__m128i*)(sad16 + 8*(3*n+3)), sad_epu16);

							
						}else 
						{/* interpolate values */
							__m128i v1_r = _mm_loadu_si128((__m128i*)(ptr_r+i_start-static_cast<int>(dispval)+n+d));	
							__m128i v2_r = _mm_loadu_si128((__m128i*)(ptr_r+i_start-static_cast<int>(dispval)+n+d+1));

							/* compute interpolated values; i.e. average */
							ipl_v  = _mm_avg_epu8(v1_r,v2_r);
							ipl_vl = _mm_avg_epu8(v1_r,ipl_v);
							ipl_vr = _mm_avg_epu8(v2_r,ipl_v);

							/* compute sad with interpolated values */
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

			/* clean up: nothing to free, sad16 is owned by the caller */
		}
	}

	const Ops ops_sse2 = { Backend::SSE2, sad_vector_sse2, subpixel_sse2, prefilter_sse2 };

} // namespace ssbm_simd
