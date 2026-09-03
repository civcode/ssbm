#include "SparseStereoBM.h"
#include "SimdKernels.h"
#include <opencv2/calib3d.hpp>

#ifdef HAVE_TBB
#include <oneapi/tbb/blocked_range.h>
#include <oneapi/tbb/enumerable_thread_specific.h>
#include <oneapi/tbb/parallel_for.h>
#include <oneapi/tbb/partitioner.h>
#endif

#include <array>
#include <algorithm>
#include <climits>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <vector>

namespace mycv
{
	struct SparseStereoBM::ScratchBuffers
	{
		explicit ScratchBuffers(std::size_t disparity_capacity)
			: sad32(disparity_capacity > 0 ? disparity_capacity : 1),
			  sad16(disparity_capacity > 0 ? disparity_capacity : 1),
			  subpixel{} {}

		std::vector<unsigned int> sad32;
		std::vector<unsigned short> sad16;
		std::array<unsigned short, 7 * 8> subpixel;
	};

	float SparseStereoBM::correlateKeypoint(const cv::Mat& img_l, const cv::Mat& img_r,
		const cv::KeyPoint& keypoint, int SADWindowSize, bool subpixel_resolution,
		int nDisparities, int simdLevel, ScratchBuffers& scratch)
	{
		const int wsh = SADWindowSize / 2;
		const int dmax = (nDisparities >> 4) << 4;
		if(!std::isfinite(keypoint.pt.x) || !std::isfinite(keypoint.pt.y) ||
			keypoint.pt.x < 0.0f || keypoint.pt.y < 0.0f ||
			keypoint.pt.x >= static_cast<float>(img_l.cols) ||
			keypoint.pt.y >= static_cast<float>(img_l.rows) ||
			wsh >= img_l.cols || wsh >= img_l.rows)
			return static_cast<float>(FLT_MAX);

		const int mrow = static_cast<int>(keypoint.pt.y);
		const int i_feat = static_cast<int>(keypoint.pt.x);
		if(mrow < wsh || mrow >= img_l.rows - wsh ||
			i_feat < wsh || i_feat >= img_l.cols - wsh)
			return static_cast<float>(FLT_MAX);

		int drange = ((i_feat - wsh) >> 4) << 4;
		if(drange > dmax)
			drange = dmax;
		if(drange <= 0)
			return static_cast<float>(FLT_MAX);

		const int i_start = i_feat - drange + 1;
		const int i_end = i_feat;
		std::fill_n(scratch.sad32.data(), drange, 0u);
		computeSADvectorForLevel(img_l, img_r, mrow, i_start, i_end, i_feat,
			SADWindowSize, scratch.sad32.data(), scratch.sad16.data(), simdLevel);

		unsigned int sad_min0, sad_min1;
		int idx0, idx1;
		findLocalMinima(scratch.sad32.data(), drange,
			&sad_min0, &sad_min1, &idx0, &idx1);
		float dispval = static_cast<float>(drange - idx0 - 1);

		float delta_rel = FLT_MAX;
		if(idx1 > -1 && sad_min0 != 0)
			delta_rel = static_cast<float>(sad_min1 - sad_min0) / sad_min0;

		if(delta_rel < UNIQUENESS_RATIO)
		{
			const int i_feat_rev = i_start + idx0;
			unsigned int sad_min0_rev;
			std::fill_n(scratch.sad32.data(), drange, 0u);
			computeSADvectorForLevel(img_r, img_l, mrow, i_start, i_end, i_feat_rev,
				SADWindowSize, scratch.sad32.data(), scratch.sad16.data(), simdLevel);
			findLocalMinima(scratch.sad32.data(), drange,
				&sad_min0_rev, &sad_min1, &idx0, &idx1);
			if(idx0 != drange - 1)
				return static_cast<float>(FLT_MAX);
		}

		if(subpixel_resolution)
			computeSubpixelDisparityForLevel(img_l, img_r, mrow, i_feat,
				SUB_PIXEL_DISPARITY_WINDOW_SIZE, sad_min0, dispval,
				scratch.subpixel.data(), simdLevel);
		return -dispval;
	}

#ifdef HAVE_TBB
	void SparseStereoBM::sampleCorrelationSADParallel(const cv::Mat& img_l, const cv::Mat& img_r,
		const std::vector<cv::KeyPoint>& kpts, std::vector<float>& disparity,
		int SADWindowSize, bool subpixel_resolution, int nDisparities, int simdLevel)
	{
		disparity.assign(kpts.size(), static_cast<float>(FLT_MAX));
		if(kpts.empty())
			return;

		const std::size_t capacity = static_cast<std::size_t>((nDisparities >> 4) << 4);
		oneapi::tbb::enumerable_thread_specific<ScratchBuffers> scratch(
			[capacity]() { return ScratchBuffers(capacity); });

		oneapi::tbb::parallel_for(
			oneapi::tbb::blocked_range<std::size_t>(0, kpts.size()),
			[&](const oneapi::tbb::blocked_range<std::size_t>& range)
			{
				ScratchBuffers& local = scratch.local();
				for(std::size_t idx = range.begin(); idx != range.end(); ++idx)
					disparity[idx] = correlateKeypoint(img_l, img_r, kpts[idx], SADWindowSize,
						subpixel_resolution, nDisparities, simdLevel, local);
			},
			oneapi::tbb::auto_partitioner{});
	}

	void SparseStereoBM::sampleCorrelationSAD_SSEParallel(const cv::Mat& img_l, const cv::Mat& img_r, const std::vector<cv::KeyPoint>& kpts, std::vector<float>& disparity, int SADWindowSize, bool subpixel_resolution, int nDisparities)
	{
		sampleCorrelationSADParallel(img_l, img_r, kpts, disparity, SADWindowSize, subpixel_resolution, nDisparities, static_cast<int>(detail::SimdLevel::SSE));
	}

	void SparseStereoBM::sampleCorrelationSAD_AVXParallel(const cv::Mat& img_l, const cv::Mat& img_r, const std::vector<cv::KeyPoint>& kpts, std::vector<float>& disparity, int SADWindowSize, bool subpixel_resolution, int nDisparities)
	{
		sampleCorrelationSADParallel(img_l, img_r, kpts, disparity, SADWindowSize, subpixel_resolution, nDisparities, static_cast<int>(detail::SimdLevel::AVX));
	}

	void SparseStereoBM::sampleCorrelationSAD_AVX2Parallel(const cv::Mat& img_l, const cv::Mat& img_r, const std::vector<cv::KeyPoint>& kpts, std::vector<float>& disparity, int SADWindowSize, bool subpixel_resolution, int nDisparities)
	{
		sampleCorrelationSADParallel(img_l, img_r, kpts, disparity, SADWindowSize, subpixel_resolution, nDisparities, static_cast<int>(detail::SimdLevel::AVX2));
	}

	void SparseStereoBM::sampleCorrelationSAD_AVX512Parallel(const cv::Mat& img_l, const cv::Mat& img_r, const std::vector<cv::KeyPoint>& kpts, std::vector<float>& disparity, int SADWindowSize, bool subpixel_resolution, int nDisparities)
	{
		sampleCorrelationSADParallel(img_l, img_r, kpts, disparity, SADWindowSize, subpixel_resolution, nDisparities, static_cast<int>(detail::SimdLevel::AVX512));
	}
#endif

	void SparseStereoBM::computeSADvector(const cv::Mat& img_feat, const cv::Mat& img_ref, const int mrow, const int i_start, const int i_end, const int i_feat, const int sad_ws, unsigned int* sad32, unsigned short* sad16)
	{
		const detail::SimdKernels& kernels = detail::kernelsForLevel(detail::SimdLevel::SSE);
		kernels.compute_sad(img_feat.data, img_feat.step[0], img_ref.data, img_ref.step[0],
			mrow, i_start, i_end, i_feat, sad_ws, sad32, sad16);
	}

	void SparseStereoBM::computeSADvectorForLevel(const cv::Mat& img_feat, const cv::Mat& img_ref, const int mrow, const int i_start, const int i_end, const int i_feat, const int sad_ws, unsigned int* sad32, unsigned short* sad16, int simdLevel)
	{
		const detail::SimdKernels& kernels = detail::kernelsForLevel(static_cast<detail::SimdLevel>(simdLevel));
		kernels.compute_sad(img_feat.data, img_feat.step[0], img_ref.data, img_ref.step[0],
			mrow, i_start, i_end, i_feat, sad_ws, sad32, sad16);
	}

	void SparseStereoBM::sampleCorrelationSAD(const cv::Mat& img_l, const cv::Mat& img_r, const std::vector<cv::KeyPoint>& kpts, std::vector<float>& disparity, int SADWindowSize, bool subpixel_resolution, int simdLevel)
	{
		disparity.assign(kpts.size(), static_cast<float>(FLT_MAX));
		if(kpts.empty())
			return;
		ScratchBuffers scratch(static_cast<std::size_t>((_nDisparities >> 4) << 4));
		for(std::size_t idx = 0; idx < kpts.size(); ++idx)
			disparity[idx] = correlateKeypoint(img_l, img_r, kpts[idx], SADWindowSize,
				subpixel_resolution, _nDisparities, simdLevel, scratch);
	}

	void SparseStereoBM::sampleCorrelationSAD_SSE(const cv::Mat& img_l, const cv::Mat& img_r, const std::vector<cv::KeyPoint>& kpts, std::vector<float>& disparity, int SADWindowSize, bool subpixel_resolution)
	{
		sampleCorrelationSAD(img_l, img_r, kpts, disparity, SADWindowSize, subpixel_resolution, static_cast<int>(detail::SimdLevel::SSE));
	}

	void SparseStereoBM::sampleCorrelationSAD_AVX(const cv::Mat& img_l, const cv::Mat& img_r, const std::vector<cv::KeyPoint>& kpts, std::vector<float>& disparity, int SADWindowSize, bool subpixel_resolution)
	{
		sampleCorrelationSAD(img_l, img_r, kpts, disparity, SADWindowSize, subpixel_resolution, static_cast<int>(detail::SimdLevel::AVX));
	}

	void SparseStereoBM::sampleCorrelationSAD_AVX2(const cv::Mat& img_l, const cv::Mat& img_r, const std::vector<cv::KeyPoint>& kpts, std::vector<float>& disparity, int SADWindowSize, bool subpixel_resolution)
	{
		sampleCorrelationSAD(img_l, img_r, kpts, disparity, SADWindowSize, subpixel_resolution, static_cast<int>(detail::SimdLevel::AVX2));
	}

	void SparseStereoBM::sampleCorrelationSAD_AVX512(const cv::Mat& img_l, const cv::Mat& img_r, const std::vector<cv::KeyPoint>& kpts, std::vector<float>& disparity, int SADWindowSize, bool subpixel_resolution)
	{
		sampleCorrelationSAD(img_l, img_r, kpts, disparity, SADWindowSize, subpixel_resolution, static_cast<int>(detail::SimdLevel::AVX512));
	}




	void SparseStereoBM::findLocalMinima(const unsigned int* sad, int drange,
		unsigned int* min0_out, unsigned int* min1_out, int* idx0_out, int* idx1_out)
	{
		unsigned int min0 = UINT_MAX;
		unsigned int min1 = UINT_MAX;
		int idx0 = -1;
		int idx1 = -1;

		min0 = sad[0];
		/* deal with first point of sad */
		if(sad[1] > sad[0])
		{
			min1 = min0;
			idx1 = idx0;
			min0 = sad[0];
			idx0 = 0;
		}
		for(int i = 1; i < drange - 1; ++i)
		{
			if(sad[i-1] > sad[i] && sad[i+1] > sad[i])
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
		if(sad[drange-2] > sad[drange-1])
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

		*min0_out = min0;
		*min1_out = min1;
		*idx0_out = idx0;
		*idx1_out = idx1;
	}

		
	void SparseStereoBM::computeSubpixelDisparity(const cv::Mat& img_l, const cv::Mat& img_r, const int mrow, const int i_feat, int ipl_ws, const unsigned int sad_min, float& dispval, unsigned short* sad16)
	{
		computeSubpixelDisparityForLevel(img_l, img_r, mrow, i_feat, ipl_ws, sad_min,
			dispval, sad16, static_cast<int>(detail::SimdLevel::SSE));
	}

	void SparseStereoBM::computeSubpixelDisparityForLevel(const cv::Mat& img_l, const cv::Mat& img_r, const int mrow, const int i_feat, int ipl_ws, const unsigned int sad_min, float& dispval, unsigned short* sad16, int simdLevel)
	{
		(void)sad_min; // Retained in the API for compatibility; the original code did not use it.
		int max_ipl_ws;
		int ipl_ws_vec[4] = {i_feat>>3, mrow>>3, (img_l.cols-i_feat-1)>>3, (img_l.rows-mrow-1)>>3};
		max_ipl_ws = std::min(ipl_ws_vec[0], ipl_ws_vec[1]);
		max_ipl_ws = std::min(max_ipl_ws, ipl_ws_vec[2]);
		max_ipl_ws = std::min(max_ipl_ws, ipl_ws_vec[3]);
		max_ipl_ws = max_ipl_ws << 3;
		ipl_ws = std::min(ipl_ws, max_ipl_ws);

		if(ipl_ws <= 0)
			return;

		const int i_start = i_feat - ipl_ws / 2 + 1;
		const detail::SimdKernels& kernels = detail::kernelsForLevel(static_cast<detail::SimdLevel>(simdLevel));
		kernels.compute_subpixel_costs(img_l.data, img_l.step[0], img_r.data, img_r.step[0],
			mrow, i_start, static_cast<int>(dispval), ipl_ws, sad16);

		int min_sad = sad16[8*6];
		int min_idx = 6;
		for(int i = 0; i < 6; ++i)
		{
			if(sad16[8*i] < min_sad)
			{
				min_sad = sad16[8*i];
				min_idx = i;
			}
		}

		if(min_idx < 3)
			dispval += static_cast<float>(-(min_idx-3))/4;
		else if(min_idx < 6)
			dispval -= static_cast<float>(min_idx-2)/4;
	}



	void SparseStereoBM::prefilterXSobel(const cv::Mat& src, cv::Mat& dst, int ftzero)
	{
		prefilterXSobelForLevel(src, dst, ftzero, static_cast<int>(detail::SimdLevel::SSE));
	}

	void SparseStereoBM::prefilterXSobelForLevel(const cv::Mat& src, cv::Mat& dst, int ftzero, int simdLevel)
	{
		int x, y;
		const int OFS = 256*4, TABSZ = OFS*2 + 256;
		uchar tab[TABSZ];
		cv::Size size = src.size();
		const detail::SimdKernels& kernels = detail::kernelsForLevel(static_cast<detail::SimdLevel>(simdLevel));

		/* initialize dst */
		dst.create(src.size(), src.type());
	    
		for( x = 0; x < TABSZ; x++ )
			tab[x] = (uchar)(x - OFS < -ftzero ? 0 : x - OFS > ftzero ? ftzero*2 : x - OFS + ftzero);
		uchar val0 = tab[0 + OFS];
	    
		for( y = 0; y < size.height-1; y += 2 )
		{
			const uchar* srow1 = src.ptr<uchar>(y);
			const uchar* srow0 = y > 0 ? srow1 - src.step : size.height > 1 ? srow1 + src.step : srow1;
			const uchar* srow2 = y < size.height-1 ? srow1 + src.step : size.height > 1 ? srow1 - src.step : srow1;
			const uchar* srow3 = y < size.height-2 ? srow1 + src.step*2 : srow1;
			uchar* dptr0 = dst.ptr<uchar>(y);
			uchar* dptr1 = dptr0 + dst.step;
	        
			dptr0[0] = dptr0[size.width-1] = dptr1[0] = dptr1[size.width-1] = val0;
			x = kernels.prefilter_row_pair(srow0, srow1, srow2, srow3,
				dptr0, dptr1, 1, size.width, ftzero);
	        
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
		_subPixelDisparityWindowSize = SUB_PIXEL_DISPARITY_WINDOW_SIZE;
		_subPixelDisparity = subPixelDisparity;
	}

	const char* SparseStereoBM::simdImplementation()
	{
		return detail::selectedSimdKernels().name;
	}

	void SparseStereoBM::operator()(const cv::Mat& left, const cv::Mat& right, const std::vector<cv::KeyPoint>&kpts, std::vector<float>&disparity, int prefilter) 
		{
			CV_Assert(!left.empty() && !right.empty());
			CV_Assert(left.type() == CV_8UC1 && right.type() == CV_8UC1);
			CV_Assert(left.size() == right.size());
			const detail::SimdLevel simdLevel = detail::selectedSimdKernels().level;
			cv::Mat srcLeft;// = left; 
			cv::Mat srcRight;// = right;
			if(prefilter)
			{
				prefilterXSobelForLevel(left,  srcLeft, 31, static_cast<int>(simdLevel));
				prefilterXSobelForLevel(right, srcRight, 31, static_cast<int>(simdLevel));
			
			}else			
			{
				srcLeft = left;
				srcRight = right;
			}
#ifdef HAVE_TBB
			switch(simdLevel)
			{
			case detail::SimdLevel::AVX512:
				sampleCorrelationSAD_AVX512Parallel(srcLeft, srcRight, kpts, disparity, _SADWindowSize, _subPixelDisparity, _nDisparities);
				break;
			case detail::SimdLevel::AVX2:
				sampleCorrelationSAD_AVX2Parallel(srcLeft, srcRight, kpts, disparity, _SADWindowSize, _subPixelDisparity, _nDisparities);
				break;
			case detail::SimdLevel::AVX:
				sampleCorrelationSAD_AVXParallel(srcLeft, srcRight, kpts, disparity, _SADWindowSize, _subPixelDisparity, _nDisparities);
				break;
			case detail::SimdLevel::SSE:
				sampleCorrelationSAD_SSEParallel(srcLeft, srcRight, kpts, disparity, _SADWindowSize, _subPixelDisparity, _nDisparities);
				break;
			}
#else
			/* NOTE (pre-existing bug, kept for behavior preservation):
			 * the sequential branch passes the raw images (left/right) and thus
			 * ignores the prefilter computed above, while the TBB branch uses
			 * srcLeft/srcRight. Fixing this to use srcLeft/srcRight changes the
			 * subpixel+prefilter results (verified: output differs in the sub_pre
			 * harness mode), so it is deliberately not part of the memory
			 * improvements. See review notes. */
			switch(simdLevel)
			{
			case detail::SimdLevel::AVX512:
				sampleCorrelationSAD_AVX512(left, right, kpts, disparity, _SADWindowSize, _subPixelDisparity);
				break;
			case detail::SimdLevel::AVX2:
				sampleCorrelationSAD_AVX2(left, right, kpts, disparity, _SADWindowSize, _subPixelDisparity);
				break;
			case detail::SimdLevel::AVX:
				sampleCorrelationSAD_AVX(left, right, kpts, disparity, _SADWindowSize, _subPixelDisparity);
				break;
			case detail::SimdLevel::SSE:
				sampleCorrelationSAD_SSE(left, right, kpts, disparity, _SADWindowSize, _subPixelDisparity);
				break;
			}
#endif

			
			
			

		}

	void SparseStereoBM::matchesRightImg(const std::vector<cv::KeyPoint>& kpts, const std::vector<float>& disparity, std::vector<cv::KeyPoint>& matches, int offsetX)
	{
		CV_Assert(disparity.size() == kpts.size());
		matches.resize(kpts.size());
		for(std::size_t i = 0; i < kpts.size(); ++i)
		{
			cv::KeyPoint& match = matches[i];
			match = kpts[i];
			if(disparity[i] < 0)
			{
				match.pt.x += disparity[i] + offsetX;
			}else
			{
				match.pt.x = -1.0;
				match.pt.y = -1.0;
			}
		}
	}

	void SparseStereoBM::reprojectPointsTo3d( const std::vector<cv::KeyPoint>& kpts, const std::vector<float>& disparity, const cv::Mat& Q, std::vector<cv::Point3f>& points_3d)
	{
		CV_Assert(disparity.size() == kpts.size());
		/* assamble homogenious point [u,v,d] */
		 std::vector<cv::Point3f> points_uvd(kpts.size());
		 for(std::size_t i = 0; i < kpts.size(); ++i)
			 points_uvd[i] = cv::Point3f(kpts[i].pt.x, kpts[i].pt.y, -disparity[i]);

		 /* reproject features to 3D */
		 cv::perspectiveTransform( points_uvd, points_3d, Q);
		 
	}
		
}
