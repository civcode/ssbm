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

#ifdef __AVX2__

#include <immintrin.h>
#include <cpuid.h>
#include <cstring>

/* OpenCV 4 compatibility: CV_CAST_8U was removed in OpenCV 4.
 * Restore its OpenCV 3 semantics for the 128-bit remainder of the AVX2
 * prefilter. */
#ifndef CV_CAST_8U
#define CV_CAST_8U(x) ((uchar)(x))
#endif

namespace mycv
{

	//
	// Returns true if the current CPU supports AVX2 and the OS provides
	// 256-bit YMM register state (XSAVE). The result is computed once and
	// cached.
	//
	bool cpuHasAVX2()
	{
		static const bool has_avx2 = []() -> bool
		{
			unsigned int eax, ebx, ecx, edx;

			// CPUID leaf 0: AVX2 is reported by leaf 7
			__cpuid(0, eax, ebx, ecx, edx);
			if (eax < 7)
				return false;

			// CPUID leaf 1: OSXSAVE (ECX bit 27) must be set
			__cpuid(1, eax, ebx, ecx, edx);
			if (!(ecx & (1u << 27)))
				return false;

			// XGETBV: XCR0 must enable both SSE (bit 0) and AVX (bit 1) state
			unsigned int xcr0_lo, xcr0_hi;
			__asm__ __volatile__ ("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0u));
			if ((xcr0_lo & 0x6u) != 0x6u)
				return false;

			// CPUID leaf 7: EBX bit 5 = AVX2
			__cpuid(7, eax, ebx, ecx, edx);
			return (ebx & (1u << 5)) != 0;
		}();

		return has_avx2;
	}

	//
	// 16 16-bit lanes: zero-extend lo8[0..7] into lanes 0..7 and
	// hi8[0..7] into lanes 8..15.
	//
	static inline __m256i widen16(const __m128i lo8, const __m128i hi8)
	{
		const __m128i z = _mm_setzero_si128();
		return _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi8(lo8, z)),
			_mm_unpacklo_epi8(hi8, z), 1);
	}

	//
	// The high 128 bits of a, as a 128-bit register:
	// permute 64-bit chunks [2,3,0,0] and take the low half.
	//
	static inline __m128i hi128(const __m256i a)
	{
		return _mm256_castsi256_si128(_mm256_permute4x64_epi64(a, 0x0E));
	}

	//
	// AVX2 variant of computeSADvector().
	//
	// Same accumulation as the SSE version, but each iteration consumes 32
	// disparity values (two 16-value SSE chunks) from one 256-bit load of
	// the reference row, then adds the widened absolute differences to four
	// consecutive 8-slot blocks of the 16-bit accumulator.
	//
	// _mm256_unpacklo_epi8(a, z) produces (per 128-bit lane, zero-extended):
	//   lanes 0..7   = a[0..7],      lanes 8..15 = a[16..23]
	// _mm256_unpackhi_epi8(a, z) produces:
	//   lanes 0..7   = a[8..15],     lanes 8..15 = a[24..31]
	//
	void SparseStereoBM::computeSADvector_AVX2(const cv::Mat& img_feat, const cv::Mat& img_ref, const int mrow, const int i_start, const int i_end, const int i_feat, const int sad_ws, unsigned int* sad32, unsigned short* sad16)
	{
		/* start forward path of stereo matching */
		int wsh = sad_ws/2;
		int nloops;
		int drange = abs(i_end-i_start)+1;
		int h_shift = abs(i_feat-i_start);

		int max_sad = sad_ws*sad_ws*255;
		/*large sad window size can cause overflow in sad[ushort]*/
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
				const __m256i v_feat = _mm256_set1_epi8((char)(*(ptr_feat+n+h_shift)));
				const __m256i z = _mm256_setzero_si256();

				// 32 disparity values per iteration
				for(int d=0; d+32<=drange; d+=32)
				{
					const __m256i v_ref = _mm256_loadu_si256((const __m256i*)(ptr_ref+n+d));
					const __m256i diff = _mm256_adds_epu8(_mm256_subs_epu8(v_ref,v_feat),_mm256_subs_epu8(v_feat,v_ref));

					const __m256i acc_l = _mm256_unpacklo_epi8(diff, z);
					const __m256i acc_h = _mm256_unpackhi_epi8(diff, z);

					__m128i sad0 = _mm_loadu_si128((const __m128i*)(sad16 + d));
					sad0 = _mm_add_epi16(sad0, _mm256_castsi256_si128(acc_l));
					_mm_storeu_si128((__m128i*)(sad16 + d), sad0);

					__m128i sad1 = _mm_loadu_si128((const __m128i*)(sad16 + d + 8));
					sad1 = _mm_add_epi16(sad1, _mm256_castsi256_si128(acc_h));
					_mm_storeu_si128((__m128i*)(sad16 + d + 8), sad1);

					__m128i sad2 = _mm_loadu_si128((const __m128i*)(sad16 + d + 16));
					sad2 = _mm_add_epi16(sad2, hi128(acc_l));
					_mm_storeu_si128((__m128i*)(sad16 + d + 16), sad2);

					__m128i sad3 = _mm_loadu_si128((const __m128i*)(sad16 + d + 24));
					sad3 = _mm_add_epi16(sad3, hi128(acc_h));
					_mm_storeu_si128((__m128i*)(sad16 + d + 24), sad3);
				}

				// final 16-wide chunk (same 128-bit code as the SSE version)
				const __m128i v_feat128 = _mm_set1_epi8((char)(*(ptr_feat+n+h_shift)));
				const __m128i z128 = _mm_setzero_si128();
				for(int d=(drange & ~31); d<drange; d+=16)
				{
					const __m128i v_ref = _mm_loadu_si128((const __m128i*)(ptr_ref+n+d));
					const __m128i diff = _mm_adds_epu8(_mm_subs_epu8(v_ref,v_feat128),_mm_subs_epu8(v_feat128,v_ref));

					__m128i sad_l = _mm_loadu_si128((const __m128i*)(sad16 + d));
					__m128i sad_h = _mm_loadu_si128((const __m128i*)(sad16 + d + 8));

					sad_l = _mm_add_epi16(sad_l, _mm_unpacklo_epi8(diff,z128));
					sad_h = _mm_add_epi16(sad_h, _mm_unpackhi_epi8(diff,z128));

					_mm_storeu_si128((__m128i*)(sad16 + d), sad_l);
					_mm_storeu_si128((__m128i*)(sad16 + d + 8), sad_h);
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

	//
	// AVX2 variant of computeSubpixelDisparity().
	//
	// For the 32-column window (ipl_ws == 32, the maximum) each row is
	// processed with a single 32-byte load of each involved row instead of
	// the SSE version's two 16-byte loads. _mm256_sad_epu8 (SADPD) sums each
	// group of 8 bytes of a row into its own 32-bit word: bytes 0..7 go to
	// bits [31:0], bytes 8..15 to bits [95:64], bytes 16..23 to bits
	// [159:128], bytes 24..31 to bits [223:192] (words 1,3,5,7 are zero).
	// The SSE version adds BOTH 64-bit halves of each 128-bit SAD result to
	// slot word 0 (unpacklo/unpackhi_epi64 both land in the low 64 bits),
	// i.e. a 32-column row contributes the sum of ALL 32 absolute
	// differences per slot. That is exactly R[31:0]+R[95:64]+R[159:128]+
	// R[223:192], which is accumulated here. Only word 0 of each slot is
	// ever read afterwards.
	//
	// For ipl_ws <= 16 the exact 128-bit code of the SSE version is used.
	//
	void SparseStereoBM::computeSubpixelDisparity_AVX2(const cv::Mat& img_l, const cv::Mat& img_r, const int mrow, const int i_feat, int ipl_ws, const unsigned int sad_min, float& dispval, unsigned short* sad16)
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

					const __m256i v_l = _mm256_loadu_si256((const __m256i*)(ptr_l + i_start));

					{ // n = -1 : slots 0, 1, 2
						const __m256i v1 = _mm256_loadu_si256((const __m256i*)(ptr_r + r_off - 1));
						const __m256i v2 = _mm256_loadu_si256((const __m256i*)(ptr_r + r_off));
						const __m256i ipl   = _mm256_avg_epu8(v1, v2);
						const __m256i iplvl = _mm256_avg_epu8(v1, ipl);
						const __m256i iplvr = _mm256_avg_epu8(v2, ipl);
						add_slot(sad16 + 8*0, _mm256_sad_epu8(v_l, iplvl));
						add_slot(sad16 + 8*1, _mm256_sad_epu8(v_l, ipl));
						add_slot(sad16 + 8*2, _mm256_sad_epu8(v_l, iplvr));
					}
					{ // n = 0 : slots 3, 4, 5
						const __m256i v1 = _mm256_loadu_si256((const __m256i*)(ptr_r + r_off));
						const __m256i v2 = _mm256_loadu_si256((const __m256i*)(ptr_r + r_off + 1));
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
						const __m256i ipl = _mm256_loadu_si256((const __m256i*)(ptr_r + r_off));
						add_slot(sad16 + 8*6, _mm256_sad_epu8(v_l, ipl));
					}
				}
			}
			else
			{
				// Window of 8 or 16 columns: exact 128-bit code of the SSE version.
				__m128i z = _mm_setzero_si128();
				for(int m=mrow-wsh+1; m<=mrow+wsh; m++)		//rows
				{
					const uchar* ptr_l = img_l.ptr<uchar>(m);
					const uchar* ptr_r = img_r.ptr<uchar>(m);

					for(int d=0; d<ipl_ws; d+=16)	//cols
					{
						__m128i v_l = _mm_loadu_si128((__m128i*)(ptr_l+i_start+d));

						for(int n=-1; n<2; n++)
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

							}else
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
				const __m128i ftz  = _mm_set1_epi16((short)ftzero);
				const __m128i ftz2 = _mm_set1_epi8(CV_CAST_8U(ftzero*2));

				// 16-pixel blocks (two 8-pixel SSE iterations each).
				// As in the SSE kernel, the 4th-row term uses srow2 again.
				for( ; x + 15 <= size.width-9; x += 16 )
				{
					// c holds srow*[x-1..x+14], d holds srow*[x+1..x+16]
					// (16 zero-extended 16-bit lanes each)
					__m256i c0 = widen16(_mm_loadu_si128((const __m128i*)(srow0 + x - 1)),
						_mm_loadu_si128((const __m128i*)(srow0 + x + 7)));
					__m256i c1 = widen16(_mm_loadu_si128((const __m128i*)(srow1 + x - 1)),
						_mm_loadu_si128((const __m128i*)(srow1 + x + 7)));
					__m256i c2 = widen16(_mm_loadu_si128((const __m128i*)(srow2 + x - 1)),
						_mm_loadu_si128((const __m128i*)(srow2 + x + 7)));
					__m256i d0 = widen16(_mm_loadu_si128((const __m128i*)(srow0 + x + 1)),
						_mm_loadu_si128((const __m128i*)(srow0 + x + 9)));
					__m256i d1 = widen16(_mm_loadu_si128((const __m128i*)(srow1 + x + 1)),
						_mm_loadu_si128((const __m128i*)(srow1 + x + 9)));
					__m256i d2 = widen16(_mm_loadu_si128((const __m128i*)(srow2 + x + 1)),
						_mm_loadu_si128((const __m128i*)(srow2 + x + 9)));

					// per-16-bit-lane differences
					d0 = _mm256_sub_epi16(d0, c0);
					d1 = _mm256_sub_epi16(d1, c1);
					d2 = _mm256_sub_epi16(d2, c2);

					// v0 = d0 + 2*d1 + d2, v1 = d1 + 3*d2 (SSE kernel: d3 == d2)
					__m256i v0 = _mm256_add_epi16(d0, _mm256_add_epi16(d2, _mm256_add_epi16(d1, d1)));
					__m256i v1 = _mm256_add_epi16(d1, _mm256_add_epi16(d2, _mm256_add_epi16(d2, d2)));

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
						__m128i c3 = _mm_unpacklo_epi8(_mm_loadl_epi64((__m128i*)(srow2 + x - 1)), z);
						__m128i d0 = _mm_unpacklo_epi8(_mm_loadl_epi64((__m128i*)(srow0 + x + 1)), z);
						__m128i d1 = _mm_unpacklo_epi8(_mm_loadl_epi64((__m128i*)(srow1 + x + 1)), z);
						__m128i d2 = _mm_unpacklo_epi8(_mm_loadl_epi64((__m128i*)(srow2 + x + 1)), z);
						__m128i d3 = _mm_unpacklo_epi8(_mm_loadl_epi64((__m128i*)(srow2 + x + 1)), z);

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

}

#else

// This translation unit was compiled without -mavx2: the "AVX2" entry
// points forward to the SSE implementations and the dispatcher reports
// AVX2 as unavailable, so behaviour is unchanged.
namespace mycv
{

	bool cpuHasAVX2()
	{
		return false;
	}

	void SparseStereoBM::computeSADvector_AVX2(const cv::Mat& img_feat, const cv::Mat& img_ref, const int mrow, const int i_start, const int i_end, const int i_feat, const int sad_ws, unsigned int* sad32, unsigned short* sad16)
	{
		computeSADvector(img_feat, img_ref, mrow, i_start, i_end, i_feat, sad_ws, sad32, sad16);
	}

	void SparseStereoBM::computeSubpixelDisparity_AVX2(const cv::Mat& img_l, const cv::Mat& img_r, const int mrow, const int i_feat, int ipl_ws, const unsigned int sad_min, float& dispval, unsigned short* sad16)
	{
		computeSubpixelDisparity(img_l, img_r, mrow, i_feat, ipl_ws, sad_min, dispval, sad16);
	}

	void SparseStereoBM::prefilterXSobel_AVX2(const cv::Mat& src, cv::Mat& dst, int ftzero)
	{
		prefilterXSobel(src, dst, ftzero);
	}

}

#endif
