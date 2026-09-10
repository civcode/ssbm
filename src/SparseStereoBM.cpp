#include "SparseStereoBM.h"
#include <opencv2/opencv.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/calib3d.hpp>
#include <tbb/tbb.h>
#include <iostream>
#include <vector>
#include <string>
#include <cstdlib>
#include <climits>
#include <cfloat>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <cmath>

/* OpenCV 4 compatibility: CV_CAST_8U was removed in OpenCV 4.
 * Restore its OpenCV 3 semantics for the SSE prefilter below. */
#ifndef CV_CAST_8U
#define CV_CAST_8U(x) ((uchar)(x))
#endif

namespace mycv
{	
#ifdef HAVE_TBB
	/* Static variables SparseStereoBM */
	SparseStereoBM::SampleCorrelationMutexType SparseStereoBM::SampleCorrelationMutex;

	void SparseStereoBM::ComputeSampleCorrelationParallelTBB::operator()(const tbb::blocked_range<int>& range) const
	{
		int ndisp;
		int mrow;
		int h_shift;
		int wsh = SADWindowSize/2;
		int drange;

		int ipl_ws = SUB_PIXEL_DISPARITY_WINDOW_SIZE;

		int i_start;
		int i_end; 
		int i_feat;

		int lr_check_cnt = 0;
		int loop_cnt = 0;
		int missmatch_cnt = 0;

		//disparity.clear();
		//disparity.resize(kpts.size());

		/* round maxDisparity to closest factor of 16 */
		int dmax = (nDisparities>>4)<<4;

		/* Reusable scratch buffers for this range.
		 * Allocated once per parallel body (instead of once per keypoint) and sized to the
		 * largest possible disparity range (dmax). This removes the per-keypoint
		 * malloc/free (and the fastMalloc/fastFree inside computeSADvector) from the
		 * hot loop. */
		const int buf_size = (dmax > 0) ? dmax : 1;
		std::vector<unsigned int>  sad32(buf_size);
		std::vector<unsigned short> sad16_scratch(buf_size);
		std::vector<unsigned short> subpixel_scratch(7*8);

			
		//for (int idx=0; idx<kpts.size(); idx++)
		for (int idx=range.begin(); idx!=range.end(); ++idx)
		{ /* iterate over all keypoints */
			
			
			loop_cnt++;
	
			mrow = static_cast<int>(kpts[idx].pt.y);
			i_feat = static_cast<int>(kpts[idx].pt.x);

					
			ndisp = (i_feat-wsh) >> 4;  //divide by 16
			drange = ndisp << 4;		//max possible range concerning left image border
			if(drange > dmax)
			{
				ndisp = dmax>>4;		//defined number of disparity levels
				drange = dmax;			//drange is min of (drange,dmax)
			}
			if(drange < 0)
			{
				drange = 0;		//keypoint too close to the left image border
			}

			i_start = i_feat-drange+1;
			i_end = i_feat;

			h_shift = drange - 1;	//horizontal shift between pixels in left and right image

			memset(sad32.data(), 0, drange*sizeof(unsigned int));

			if(drange>0)
			{ /* start forward path of stereo matching */
						
				if (cpuHasAVX512())
					SparseStereoBM::computeSADvector_AVX512(img_l, img_r, mrow, i_start, i_end, i_feat, SADWindowSize, sad32.data(), sad16_scratch.data());
				else if (cpuHasAVX2())
					SparseStereoBM::computeSADvector_AVX2(img_l, img_r, mrow, i_start, i_end, i_feat, SADWindowSize, sad32.data(), sad16_scratch.data());
				else
					SparseStereoBM::computeSADvector(img_l, img_r, mrow, i_start, i_end, i_feat, SADWindowSize, sad32.data(), sad16_scratch.data());
				/* find local minima */
				int sad_min0, sad_min1, idx0, idx1;

				SparseStereoBM::findLocalMinima<unsigned int>(sad32.data(), drange, &sad_min0, &sad_min1, &idx0, &idx1);

				float dispval = static_cast<float>(drange-idx0-1);
				
				/* find relative difference between min and second smallest sad value	*/
				/* decide if left-right consistency check should be performed			*/
				float delta_rel = FLT_MAX; //static_cast<float>(INT_MAX);

				if(idx1 > -1 & sad_min0 != 0)
				{ /* two local minima */
					delta_rel =static_cast<float>(sad_min1-sad_min0)/sad_min0;
				}

				bool cons_check_passed = true;
				if(delta_rel<UNIQUENESS_RATIO)
				{ /* left-right check should be performed */
					lr_check_cnt++;
					int i_feat_rev = i_start+idx0;
					int sad_min0_rev;
					
					memset(sad32.data(), 0, drange*sizeof(unsigned int));
					if (cpuHasAVX512())
						SparseStereoBM::computeSADvector_AVX512(img_r, img_l, mrow, i_start, i_end, i_feat_rev, SADWindowSize, sad32.data(), sad16_scratch.data());
					else if (cpuHasAVX2())
						SparseStereoBM::computeSADvector_AVX2(img_r, img_l, mrow, i_start, i_end, i_feat_rev, SADWindowSize, sad32.data(), sad16_scratch.data());
					else
						SparseStereoBM::computeSADvector(img_r, img_l, mrow, i_start, i_end, i_feat_rev, SADWindowSize, sad32.data(), sad16_scratch.data());

					SparseStereoBM::findLocalMinima<unsigned int>(sad32.data(), drange, &sad_min0_rev, &sad_min1, &idx0, &idx1);

					/* consistency check: sad_min0 of backward path must lie on left image feature point	*/
					/* i.e. idx0 must be drange-1*/
					if(idx0 == (drange-1))
					{
						cons_check_passed = true;
					}else
					{
						cons_check_passed = false;
					}

					//cons_check_passed = (abs(idx0-drange+1)<=CONSISTENCY_CHECK_TOLERANCE_PIXELS)?true:false;
	
				}
				if(cons_check_passed)
				{/* left-right consistency check passed - subpixel precision could go here */
					
					/* Subpixel precision by interpolation */
					if(subpixel_resolution)
						if (cpuHasAVX512())
							SparseStereoBM::computeSubpixelDisparity_AVX512(img_l, img_r, mrow, i_feat, ipl_ws, sad_min0, dispval, subpixel_scratch.data());
						else if (cpuHasAVX2())
							SparseStereoBM::computeSubpixelDisparity_AVX2(img_l, img_r, mrow, i_feat, ipl_ws, sad_min0, dispval, subpixel_scratch.data());
						else
							SparseStereoBM::computeSubpixelDisparity(img_l, img_r, mrow, i_feat, ipl_ws, sad_min0, dispval, subpixel_scratch.data());

					/* disparity was pre-sized before the parallel_for and each range
					 * covers a disjoint set of indices, so a single-element write
					 * needs no locking (the former spin-mutex serialized all bodies) */
					disparity[idx] = static_cast<float>(-dispval);
					//std::cout << "idx " << idx << " ";
					//disparity.push_back(static_cast<float>(-dispval));
					//matches.push_back(cv::Point(i_feat-dispval,mrow));

					//feat_xyd_pt = feat_xyd.ptr<cv::Vec3f>(idx);
					//*(feat_xyd_pt) = cv::Vec3f(	static_cast<float>(kpts[idx].pt.x),
					//							static_cast<float>(kpts[idx].pt.y),
					//							static_cast<float>(dispval));

				}else
				{/* left-right consistency check not passed - disparity is invalid */

					disparity[idx] = static_cast<float>(FLT_MAX);
					//std::cout << "idx " << idx << " ";
					//disparity.push_back(static_cast<float>(FLT_MAX));
					//matches.push_back(cv::Point(i_feat-dispval,mrow));

					//feat_xyd_pt = feat_xyd.ptr<cv::Vec3f>(idx);
					//*(feat_xyd_pt) = cv::Vec3f(	static_cast<float>(kpts[idx].pt.x),
					//							static_cast<float>(kpts[idx].pt.y),
					//							0.0);

					missmatch_cnt++;
				}
			}else
			{
				disparity[idx] = static_cast<float>(FLT_MAX);
				//std::cout << "idx " << idx << " ";
				//disparity.push_back(static_cast<float>(FLT_MAX));
				//matches.push_back(cv::Point(0,0));

				//feat_xyd_pt = feat_xyd.ptr<cv::Vec3f>(idx);
				//*(feat_xyd_pt) = cv::Vec3f(	static_cast<float>(kpts[idx].pt.x),
				//							static_cast<float>(kpts[idx].pt.y),
				//							0.0);

				missmatch_cnt++;

			}
		}	
		//std::cout << "lr_check_cnt: " << lr_check_cnt << std::endl;
		//std::cout << "loop_cnt: " << loop_cnt << std::endl;
		//std::cout << "missmatch_cnt: " << missmatch_cnt << std::endl;


	}

		void SparseStereoBM::sampleCorrelationSAD_SSEParallel(const cv::Mat& img_l, const cv::Mat& img_r, const std::vector<cv::KeyPoint>& kpts, std::vector<float>& disparity, int SADWindowSize, bool subpixel_resolution, int nDisparities)
	{
		disparity.clear();
		disparity.resize(kpts.size());

		SparseStereoBM::ComputeSampleCorrelationParallelTBB corr(img_l, img_r, kpts, disparity, SADWindowSize, subpixel_resolution, nDisparities);


		tbb::parallel_for(tbb::blocked_range<int>(0,kpts.size()), corr);

		
		//std::cout << "lr_check_cnt: " << lr_check_cnt << std::endl;
		//std::cout << "loop_cnt: " << loop_cnt << std::endl;
		//std::cout << "missmatch_cnt: " << missmatch_cnt << std::endl;

	}
#endif

	// void SparseStereoBM::computeSADvector(const cv::Mat& img_feat, const cv::Mat& img_ref, const int mrow, const int i_start, const int i_end, const int i_feat, const int sad_ws, unsigned int* sad32, unsigned short* sad16)
	// {
	// 	/* start forward path of stereo matching */
	// 	int wsh = sad_ws/2;
	// 	int nloops;
	// 	int drange = abs(i_end-i_start)+1;
	// 	int h_shift = abs(i_feat-i_start); 
	
	// 	int max_sad = sad_ws*sad_ws*255; 
	// 	/*large sad window size  can cause overflow in sad[ushort]*/
	// 	bool overflow_possible = false;
	// 	if(max_sad>USHRT_MAX) overflow_possible = true;

	// 	bool coppied_sad16 = false;
		
	// 	/* sad16 is a caller-provided scratch buffer (>= drange elements), so no
	// 	 * allocation is needed here anymore; it is zeroed before use */
	// 	memset(sad16, 0, drange*sizeof(ushort));

	// 	nloops=0;
	// 	for(int m=mrow-wsh; m<=mrow+wsh; m++)	//rows
	// 	{
	// 		const uchar* ptr_ref = img_ref.ptr<uchar>(m); //points to start of current img row
	// 		const uchar* ptr_feat = img_feat.ptr<uchar>(m);
			
	// 		for(int n=i_start-wsh; n<=i_start+wsh; n++)	//cols
	// 		{
	// 			__m128i v_feat = _mm_set1_epi8((char)(*(ptr_feat+n+h_shift)));
	// 			__m128i z = _mm_setzero_si128();

	// 			for(int d=0; d<drange; d+=16)
	// 			{
	// 				__m128i v_ref = _mm_loadu_si128((__m128i*)(ptr_ref+n+d));		
	// 				__m128i diff = _mm_adds_epu8(_mm_subs_epu8(v_ref,v_feat),_mm_subs_epu8(v_feat,v_ref));
					
	// 				__m128i sad_l = _mm_load_si128((__m128i*)(sad16 + d));
	// 				__m128i sad_h = _mm_load_si128((__m128i*)(sad16 + d + 8));

	// 				sad_l = _mm_add_epi16(sad_l, _mm_unpacklo_epi8(diff,z));
	// 				sad_h = _mm_add_epi16(sad_h, _mm_unpackhi_epi8(diff,z));

	// 				_mm_store_si128((__m128i*)(sad16 + d), sad_l);
	// 				_mm_store_si128((__m128i*)(sad16 + d + 8), sad_h);
	// 			}
	// 			nloops++;
	// 		}
	// 		if(overflow_possible && ((nloops+sad_ws)*255>USHRT_MAX)) 
	// 		{/*at this point overflow could occur 
	// 		(nloops) values have been added to sad[i]
	// 		(nloops+sad_ws) values would have been added after the next loop over cols
	// 		therefore an overflow could occur during the next loop
	// 		sad has to be copied to larger type (ushort -> uint) */
	// 			for(int i=0; i<drange; i++)
	// 				sad32[i] += (unsigned int)sad16[i];
	// 			memset(sad16, 0, drange*sizeof(ushort));
	// 			nloops = 0;
	// 			coppied_sad16 = true;
	// 		}
	// 	}
	// 	/* end forward path of stereo matching */

	// 	if(!overflow_possible || !coppied_sad16)
	// 	{//all data is in sad16 -> copy to sad32
	// 		for(int i=0; i<drange; i++)
	// 		{
	// 			sad32[i] = static_cast<unsigned int>(sad16[i]);
	// 		}
	// 	}
	// 	else
	// 	{/* the residual rows accumulated after the last flush are still in sad16;
	// 	 * they must be added to the flushed partial sums in sad32 (sad32 was
	// 	 * zeroed by the caller before the call) */
	// 		for(int i=0; i<drange; i++)
	// 		{
	// 			sad32[i] += static_cast<unsigned int>(sad16[i]);
	// 		}
	// 	}
	// 	/* clean up: nothing to free, sad16 is owned by the caller */

	// }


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


	void SparseStereoBM::sampleCorrelationSAD_SSE(const cv::Mat& img_l, const cv::Mat& img_r, const std::vector<cv::KeyPoint>& kpts, std::vector<float>& disparity, int SADWindowSize, bool subpixel_resolution)
	{
		int ndisp;
		int mrow;
		int h_shift;
		int wsh = SADWindowSize/2;
		int drange;

		int ipl_ws = SUB_PIXEL_DISPARITY_WINDOW_SIZE;

		int i_start;
		int i_end; 
		int i_feat;

		int lr_check_cnt = 0;
		int loop_cnt = 0;
		int missmatch_cnt = 0;

		disparity.clear();
		disparity.resize(kpts.size());

		/* round maxDisparity to closest factor of 16 */
		int dmax = (_nDisparities>>4)<<4;

		/* Reusable scratch buffers, allocated once for the whole run and sized to the
		 * largest possible disparity range (dmax). This replaces the per-keypoint
		 * malloc/free (and the fastMalloc/fastFree inside computeSADvector) with a
		 * single allocation. */
		const int buf_size = (dmax > 0) ? dmax : 1;
		std::vector<unsigned int>  sad32(buf_size);
		std::vector<unsigned short> sad16_scratch(buf_size);
		std::vector<unsigned short> subpixel_scratch(7*8);

		/* Create three-channel float array to store the feature coordinates and disparity */
		//feat_xyd.create(kpts.size(),1,CV_32FC3);
		//cv::Vec3f* feat_xyd_pt;			
		
		for (int idx=0; idx<kpts.size(); idx++)
		{ /* iterate over all keypoints */
			loop_cnt++;
	
			mrow = static_cast<int>(kpts[idx].pt.y);
			i_feat = static_cast<int>(kpts[idx].pt.x);

					
			ndisp = (i_feat-wsh) >> 4;  //divide by 16
			drange = ndisp << 4;		//max possible range concerning left image border
			if(drange > dmax)
			{
				ndisp = dmax>>4;		//defined number of disparity levels
				drange = dmax;			//drange is min of (drange,dmax)
			}
			if(drange < 0)
			{
				drange = 0;		//keypoint too close to the left image border
			}

			i_start = i_feat-drange+1;
			i_end = i_feat;

			h_shift = drange - 1;	//horizontal shift between pixels in left and right image

			memset(sad32.data(), 0, drange*sizeof(unsigned int));

			if(drange>0)
			{ /* start forward path of stereo matching */
						
				if (cpuHasAVX512())
					computeSADvector_AVX512(img_l, img_r, mrow, i_start, i_end, i_feat, SADWindowSize, sad32.data(), sad16_scratch.data());
				else if (cpuHasAVX2())
					computeSADvector_AVX2(img_l, img_r, mrow, i_start, i_end, i_feat, SADWindowSize, sad32.data(), sad16_scratch.data());
				else
					computeSADvector(img_l, img_r, mrow, i_start, i_end, i_feat, SADWindowSize, sad32.data(), sad16_scratch.data());
				/* find local minima */
				int sad_min0, sad_min1, idx0, idx1;

				findLocalMinima<unsigned int>(sad32.data(), drange, &sad_min0, &sad_min1, &idx0, &idx1);

				float dispval = static_cast<float>(drange-idx0-1);
				
				/* find relative difference between min and second smallest sad value	*/
				/* decide if left-right consistency check should be performed			*/
				float delta_rel = FLT_MAX; //static_cast<float>(INT_MAX);

				if(idx1 > -1 & sad_min0 != 0)
				{ /* two local minima */
					delta_rel =static_cast<float>(sad_min1-sad_min0)/sad_min0;
				}

				bool cons_check_passed = true;
				if(delta_rel<UNIQUENESS_RATIO)
				{ /* left-right check should be performed */
					lr_check_cnt++;
					int i_feat_rev = i_start+idx0;
					int sad_min0_rev;
					
					memset(sad32.data(), 0, drange*sizeof(unsigned int));
					if (cpuHasAVX512())
						computeSADvector_AVX512(img_r, img_l, mrow, i_start, i_end, i_feat_rev, SADWindowSize, sad32.data(), sad16_scratch.data());
					else if (cpuHasAVX2())
						computeSADvector_AVX2(img_r, img_l, mrow, i_start, i_end, i_feat_rev, SADWindowSize, sad32.data(), sad16_scratch.data());
					else
						computeSADvector(img_r, img_l, mrow, i_start, i_end, i_feat_rev, SADWindowSize, sad32.data(), sad16_scratch.data());

					findLocalMinima<unsigned int>(sad32.data(), drange, &sad_min0_rev, &sad_min1, &idx0, &idx1);

					/* consistency check: sad_min0 of backward path must lie on left image feature point	*/
					/* i.e. idx0 must be drange-1*/
					if(idx0 == (drange-1))
					{
						cons_check_passed = true;
					}else
					{
						cons_check_passed = false;
					}

					//cons_check_passed = (abs(idx0-drange+1)<=CONSISTENCY_CHECK_TOLERANCE_PIXELS)?true:false;
	
				}
				if(cons_check_passed)
				{/* left-right consistency check passed - subpixel precision could go here */
					
					/* Subpixel precision by interpolation */
					if(subpixel_resolution)
						if (cpuHasAVX512())
							computeSubpixelDisparity_AVX512(img_l, img_r, mrow, i_feat, ipl_ws, sad_min0, dispval, subpixel_scratch.data());
						else if (cpuHasAVX2())
							computeSubpixelDisparity_AVX2(img_l, img_r, mrow, i_feat, ipl_ws, sad_min0, dispval, subpixel_scratch.data());
						else
							computeSubpixelDisparity(img_l, img_r, mrow, i_feat, ipl_ws, sad_min0, dispval, subpixel_scratch.data());

					disparity[idx] = static_cast<float>(-dispval);
					//matches.push_back(cv::Point(i_feat-dispval,mrow));

					//feat_xyd_pt = feat_xyd.ptr<cv::Vec3f>(idx);
					//*(feat_xyd_pt) = cv::Vec3f(	static_cast<float>(kpts[idx].pt.x),
					//							static_cast<float>(kpts[idx].pt.y),
					//							static_cast<float>(dispval));

				}else
				{/* left-right consistency check not passed - disparity is invalid */
					disparity[idx] = static_cast<float>(FLT_MAX);
					//matches.push_back(cv::Point(i_feat-dispval,mrow));

					//feat_xyd_pt = feat_xyd.ptr<cv::Vec3f>(idx);
					//*(feat_xyd_pt) = cv::Vec3f(	static_cast<float>(kpts[idx].pt.x),
					//							static_cast<float>(kpts[idx].pt.y),
					//							0.0);

					missmatch_cnt++;
				}
			}else
			{
				disparity[idx] = static_cast<float>(FLT_MAX);
				//matches.push_back(cv::Point(0,0));

				//feat_xyd_pt = feat_xyd.ptr<cv::Vec3f>(idx);
				//*(feat_xyd_pt) = cv::Vec3f(	static_cast<float>(kpts[idx].pt.x),
				//							static_cast<float>(kpts[idx].pt.y),
				//							0.0);

				missmatch_cnt++;

			}
		}	
		//std::cout << "lr_check_cnt: " << lr_check_cnt << std::endl;
		//std::cout << "loop_cnt: " << loop_cnt << std::endl;
		//std::cout << "missmatch_cnt: " << missmatch_cnt << std::endl;


	}




	template <class T> 
	void SparseStereoBM::findLocalMinima(T* sad, const int drange, int* _min0, int* _min1, int* _idx0, int* _idx1)
	{
		/*-------------------------------------------------------*/
		/*	Find the local minima in the array sad
		/*-------------------------------------------------------*/	
		/*	min0 smallest value in sad; at idx0
		/*	min1 second smallest value in sad; at idx1 
		/*	that qualifies as local minima 
		/*	i.e. sad[idx-1]>sad[idx] & sad[idx+1]>sad[idx]
		/*-------------------------------------------------------*/

		int min0=INT_MAX, min1=INT_MAX, idx0=-1, idx1=-1;

		min0 = sad[0];
		/* deal with first point of sad */
		if(sad[1]>sad[0])
		{
			min1 = min0;
			idx1 = idx0;
			min0 = sad[0];
			idx0 = 0;
		}
		for(int i=1; i<drange-1; i++)
		{
			if((sad[i-1]>sad[i]) & (sad[i+1]>sad[i]))
			{//local minimum at sad[i]
				if(sad[i]<min0)
				{//local min is smaller than min0
					min1 = min0;
					idx1 = idx0;
					min0 = sad[i];
					idx0 = i;
				}else
				{
					min1 = sad[i];
					idx1 = i;
				}
			}
		}
		/* deal with last point of sad */
		if(sad[drange-2]>sad[drange-1])
		{
			if(sad[drange-1]<min0)
			{//local min is smaller than min0
				min1 = min0;
				idx1 = idx0;
				min0 = sad[drange-1];
				idx0 = drange-1;
			}else if(sad[drange-1]<min1)
			{
				min1 = sad[drange-1];
				idx1 = drange-1;
			}
		}

		/* output */
		(*_min0) = min0;
		(*_min1) = min1;
		(*_idx0) = idx0;
		(*_idx1) = idx1;
	}

		
	void SparseStereoBM::computeSubpixelDisparity(const cv::Mat& img_l, const cv::Mat& img_r, const int mrow, const int i_feat, int ipl_ws, const unsigned int sad_min, float& dispval, unsigned short* sad16)
	{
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
			/* sad16 is a caller-provided scratch buffer (7*8 ushorts), so no
			 * allocation is needed here anymore; it is zeroed before use */
			memset(sad16, 0, 7*8*sizeof(ushort));

			// Lane index vector used to build the partial-chunk byte mask in
			// the column loop below (ipl_ws is a multiple of 8, so the last
			// 16-column chunk can be partial when ipl_ws = 8 or 24).
			const __m128i lane_idx = _mm_setr_epi8(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);

			for(int m=mrow-wsh+1; m<=mrow+wsh; m++)		//rows
			{
				const uchar* ptr_l = img_l.ptr<uchar>(m);	//points to start of current img row
				const uchar* ptr_r = img_r.ptr<uchar>(m); 

				__m128i z = _mm_setzero_si128();
				
				for(int d=0; d<ipl_ws; d+=16)	//cols
				{
					/* Partial-chunk mask: lanes beyond the window (ipl_ws = 8
					 * or 24) must contribute exactly zero. Without this the
					 * kernel accumulates 8 out-of-window columns, diverging
					 * from the scalar reference (and reading past the row end
					 * near the right image border). */
					const int valid = std::min(16, ipl_ws - d);
					const __m128i cmask = _mm_cmplt_epi8(lane_idx, _mm_set1_epi8((char)valid));

					__m128i v_l = _mm_and_si128(_mm_loadu_si128((__m128i*)(ptr_l+i_start+d)), cmask);	//load feature data

					for(int n=-1; n<2; n++)	//left-right-middle
					{
						__m128i ipl_v, ipl_vl, ipl_vr;
						__m128i sad_epu8, sad_epu8l, sad_epu8r, sad_epu16, sad_epu16l, sad_epu16r;
						if(n==1)
						{/* no interpolation; take right image values directly */
							ipl_v = _mm_and_si128(_mm_loadu_si128((__m128i*)(ptr_r+i_start-static_cast<int>(dispval)+d)), cmask);
							
							sad_epu8   = _mm_sad_epu8(v_l,ipl_v);
							sad_epu16  = _mm_load_si128((__m128i*)(sad16 + 8*(3*n+3)));
							
							sad_epu16 = _mm_add_epi16(sad_epu16, _mm_unpacklo_epi64(sad_epu8,z));
							sad_epu16 = _mm_add_epi16(sad_epu16, _mm_unpackhi_epi64(sad_epu8,z));

							_mm_store_si128((__m128i*)(sad16 + 8*(3*n+3)), sad_epu16);

							
						}else 
						{/* interpolate values */
							__m128i v1_r = _mm_and_si128(_mm_loadu_si128((__m128i*)(ptr_r+i_start-static_cast<int>(dispval)+n+d)), cmask);
							__m128i v2_r = _mm_and_si128(_mm_loadu_si128((__m128i*)(ptr_r+i_start-static_cast<int>(dispval)+n+d+1)), cmask);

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
			/* at indices (8*i), i.e. [0,8,16]	
			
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

			//if(min_idx==0 || min_idx==5)
			//	std::cout << "subpixel extreme " << min_idx << std::endl;

			if(min_idx<3)
			{//sad min lies left of i_feat
				dispval += static_cast<float>(-(min_idx-3))/4;
				//std::cout << "delta: " << static_cast<float>(min_idx-3)/4 << std::endl;
			}else if(min_idx<6)
			{//sad min lies right of i_feat
				dispval -= static_cast<float>(min_idx-2)/4;
				//std::cout << "delta: " << +0.5 << std::endl;
			}else
			{
				//std::cout << "delta: " << 0.0 << std::endl;
			}

			/* clean up: nothing to free, sad16 is owned by the caller */
		}
	}



	void SparseStereoBM::prefilterXSobel(const cv::Mat& src, cv::Mat& dst, int ftzero)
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
	    
	//#if CV_SSE2
	//	volatile bool useSIMD = checkHardwareSupport(CV_CPU_SSE2);
	//#endif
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


	/* public functions */
	void SparseStereoBM::init(int SADWindowSize, int nDisparities, bool subPixelDisparity)
	{
		CV_Assert( SADWindowSize%2 == 1 && SADWindowSize > 0 );
		CV_Assert( nDisparities%8 == 0 && nDisparities > 0 );

		_SADWindowSize = SADWindowSize;
		_nDisparities = nDisparities;
		_subPixelDisparity = subPixelDisparity;
	}

	void SparseStereoBM::operator()(const cv::Mat& left, const cv::Mat& right, const std::vector<cv::KeyPoint>&kpts, std::vector<float>&disparity, int prefilter) 
		{
			cv::Mat srcLeft;// = left; 
			cv::Mat srcRight;// = right;
			if(prefilter)
			{
				if (cpuHasAVX512())
				{
					prefilterXSobel_AVX512(left,  srcLeft, 31);
					prefilterXSobel_AVX512(right, srcRight, 31);
				}
				else if (cpuHasAVX2())
				{
					prefilterXSobel_AVX2(left,  srcLeft, 31);
					prefilterXSobel_AVX2(right, srcRight, 31);
				}
				else
				{
					prefilterXSobel(left,  srcLeft, 31);
					prefilterXSobel(right, srcRight, 31);
				}
			
			}else			
			{
				srcLeft = left;
				srcRight = right;
			}
#ifdef HAVE_TBB
			sampleCorrelationSAD_SSEParallel(srcLeft, srcRight, kpts, disparity, _SADWindowSize, _subPixelDisparity, _nDisparities);
#else
			/* NOTE (pre-existing bug, kept for behavior preservation):
			 * the sequential branch passes the raw images (left/right) and thus
			 * ignores the prefilter computed above, while the TBB branch uses
			 * srcLeft/srcRight. Fixing this to use srcLeft/srcRight changes the
			 * subpixel+prefilter results (verified: output differs in the sub_pre
			 * harness mode), so it is deliberately not part of the memory
			 * improvements. See review notes. */
			sampleCorrelationSAD_SSE(left, right, kpts, disparity, _SADWindowSize, _subPixelDisparity);
#endif

			
			
			

		}

	void SparseStereoBM::matchesRightImg(const std::vector<cv::KeyPoint>& kpts, const std::vector<float>& disparity, std::vector<cv::KeyPoint>& matches, int offsetX)
	{
		cv::KeyPoint tmp;

		matches.clear();
		matches.reserve(kpts.size());

		for(int i=0; i<kpts.size(); i++)
		{
			tmp = kpts[i];
			if(disparity[i] < 0)
			{
				tmp.pt.x += disparity[i] + offsetX;
			}else
			{
				tmp.pt.x = -1.0;
				tmp.pt.y = -1.0;
			}
			matches.push_back(tmp);
		}
	}

	void SparseStereoBM::reprojectPointsTo3d( const std::vector<cv::KeyPoint>& kpts, const std::vector<float>& disparity, const cv::Mat& Q, std::vector<cv::Point3f>& points_3d)
	{
		/* assamble homogenious point [u,v,d] */
		 std::vector< cv::Point3f > points_uvd;
		 points_uvd.reserve(kpts.size());
		 for( int i=0; i<kpts.size(); i++ )
		 {
			 points_uvd.push_back( cv::Point3f(kpts[i].pt.x, kpts[i].pt.y, -disparity[i]) );
		 }

		 /* reproject features to 3D */
		 cv::perspectiveTransform( points_uvd, points_3d, Q);
		 
	}
		
}