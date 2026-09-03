#include "SparseStereoBM.h"
#include "sparse_sbm/simd_dispatch.h"
#include "sparse_sbm/aligned_buffer.h"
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
		 * largest possible disparity range (dmax). 64-byte aligned (the SIMD kernels
		 * use 256/512-bit aligned loads/stores on them). */
		const int buf_size = (dmax > 0) ? dmax : 1;
		AlignedBuffer<unsigned int>  sad32(buf_size);
		AlignedBuffer<unsigned short> sad16_scratch(buf_size);
		AlignedBuffer<unsigned short> subpixel_scratch(7*8);

		/* SIMD kernels selected once per process (SSE2/AVX2/AVX-512) */
		const ssbm_simd::Ops& ops = ssbm_simd::ops();

			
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
				
				ops.computeSADvector(img_l, img_r, mrow, i_start, i_end, i_feat, SADWindowSize, sad32.data(), sad16_scratch.data()); 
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
					ops.computeSADvector(img_r, img_l, mrow, i_start, i_end, i_feat_rev, SADWindowSize, sad32.data(), sad16_scratch.data()); 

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
						ops.computeSubpixelDisparity(img_l, img_r, mrow, i_feat, ipl_ws, sad_min0, dispval, subpixel_scratch.data()); 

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
		 * largest possible disparity range (dmax). 64-byte aligned (the SIMD
		 * kernels use 256/512-bit aligned loads/stores on them). */
		const int buf_size = (dmax > 0) ? dmax : 1;
		AlignedBuffer<unsigned int>  sad32(buf_size);
		AlignedBuffer<unsigned short> sad16_scratch(buf_size);
		AlignedBuffer<unsigned short> subpixel_scratch(7*8);

		/* SIMD kernels selected once per process (SSE2/AVX2/AVX-512) */
		const ssbm_simd::Ops& ops = ssbm_simd::ops();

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
						
				ops.computeSADvector(img_l, img_r, mrow, i_start, i_end, i_feat, SADWindowSize, sad32.data(), sad16_scratch.data()); 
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
					ops.computeSADvector(img_r, img_l, mrow, i_start, i_end, i_feat_rev, SADWindowSize, sad32.data(), sad16_scratch.data()); 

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
						ops.computeSubpixelDisparity(img_l, img_r, mrow, i_feat, ipl_ws, sad_min0, dispval, subpixel_scratch.data()); 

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
				ssbm_simd::ops().prefilterXSobel(left,  srcLeft, 31);
				ssbm_simd::ops().prefilterXSobel(right, srcRight, 31);
			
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