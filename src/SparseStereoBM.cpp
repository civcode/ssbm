#include "SparseStereoBM.h"
#include <opencv2/opencv.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/calib3d.hpp>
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
#include <limits>

namespace mycv
{
	template <class T>
	void SparseStereoBM::findLocalMinima(T* sad, const int drange, int* _min0, int* _min1, int* _idx0, int* _idx1)
	{
		/*-------------------------------------------------------
		 * Find the local minima in the array sad
		 * min0 smallest value in sad; at idx0
		 * min1 second smallest value in sad; at idx1
		 * that qualifies as local minima
		 * i.e. sad[idx-1]>sad[idx] && sad[idx+1]>sad[idx]
		 * -------------------------------------------------------*/

		T min0 = sad[0], min1 = std::numeric_limits<T>::max();
		int idx0 = -1, idx1 = -1;

		/* deal with first point of sad */
		if (sad[1] > sad[0])
		{
			min1 = min0;
			idx1 = idx0;
			min0 = sad[0];
			idx0 = 0;
		}
		for (int i = 1; i < drange - 1; i++)
		{
			if ((sad[i - 1] > sad[i]) && (sad[i + 1] > sad[i]))
			{
				if (sad[i] < min0)
				{
					min1 = min0;
					idx1 = idx0;
					min0 = sad[i];
					idx0 = i;
				}
				else
				{
					min1 = sad[i];
					idx1 = i;
				}
			}
		}
		/* deal with last point of sad */
		if (sad[drange - 2] > sad[drange - 1])
		{
			if (sad[drange - 1] < min0)
			{
				min1 = min0;
				idx1 = idx0;
				min0 = sad[drange - 1];
				idx0 = drange - 1;
			}
			else if (sad[drange - 1] < min1)
			{
				min1 = sad[drange - 1];
				idx1 = drange - 1;
			}
		}

		(*_min0) = static_cast<int>(min0);
		(*_min1) = static_cast<int>(min1);
		(*_idx0) = idx0;
		(*_idx1) = idx1;
	}

	// Explicit instantiation for the only currently-used type across translation units.
	template void SparseStereoBM::findLocalMinima<unsigned int>(unsigned int*, const int, int*, int*, int*, int*);

	/* Scalar (non-SIMD) reference implementation. Mirrors the old public
	 * computeSADvector API exactly but ignores the u16 scratch buffer. */
	void SparseStereoBM::computeSADvector(const cv::Mat& img_feat, const cv::Mat& img_ref,
		const int mrow, const int i_start, const int i_end,
		const int i_feat, const int sad_ws,
		unsigned int* sad32, unsigned short* sad16)
	{
		(void)sad16;
		const int wsh = sad_ws / 2;
		const int drange = std::abs(i_end - i_start) + 1;
		const int h_shift = std::abs(i_feat - i_start);

		std::memset(sad32, 0, static_cast<size_t>(drange) * sizeof(unsigned int));

		for (int m = mrow - wsh; m <= mrow + wsh; m++)
		{
			const uchar* ptr_ref = img_ref.ptr<uchar>(m);
			const uchar* ptr_feat = img_feat.ptr<uchar>(m);
			for (int n = i_start - wsh; n <= i_start + wsh; n++)
			{
				const int fv = ptr_feat[n + h_shift];
				for (int d = 0; d < drange; d++)
				{
					const int diff = ptr_ref[n + d] - fv;
					sad32[d] += static_cast<unsigned int>(diff >= 0 ? diff : -diff);
				}
			}
		}
	}

	/* Scalar (non-SIMD) reference implementation. Mirrors the SIMD version's
	 * exact candidate shifts and chained 8-bit average semantics. */
	void SparseStereoBM::computeSubpixelDisparity(const cv::Mat& img_l, const cv::Mat& img_r,
		const int mrow, const int i_feat, int ipl_ws,
		const unsigned int sad_min, float& dispval, unsigned short* sad16)
	{
		(void)sad_min;
		const auto avg8 = [](int a, int b) { return (a + b + 1) >> 1; };

		int ipl_ws_vec[4] = { i_feat >> 3, mrow >> 3,
			(img_l.cols - i_feat - 1) >> 3,
			(img_l.rows - mrow - 1) >> 3 };
		int max_ipl_ws = std::min(ipl_ws_vec[0], ipl_ws_vec[1]);
		max_ipl_ws = std::min(max_ipl_ws, ipl_ws_vec[2]);
		max_ipl_ws = std::min(max_ipl_ws, ipl_ws_vec[3]);
		max_ipl_ws <<= 3;

		ipl_ws = std::min(ipl_ws, max_ipl_ws);
		if (ipl_ws <= 0)
			return;

		const int wsh = ipl_ws / 2;
		const int i_start = i_feat - wsh + 1;
		const int disp = static_cast<int>(dispval);

		std::memset(sad16, 0, 7 * 8 * sizeof(ushort));

		for (int m = mrow - wsh + 1; m <= mrow + wsh; m++)
		{
			const uchar* ptr_l = img_l.ptr<uchar>(m);
			const uchar* ptr_r = img_r.ptr<uchar>(m);
			for (int c = i_start; c < i_start + ipl_ws; c++)
			{
				const int fv = ptr_l[c];
				const int r0 = c - disp;

				{
					const int a = ptr_r[r0 - 1], b = ptr_r[r0];
					const int ipl = avg8(a, b);
					sad16[8 * 0] += static_cast<unsigned short>(std::abs(fv - avg8(a, ipl)));
					sad16[8 * 1] += static_cast<unsigned short>(std::abs(fv - ipl));
					sad16[8 * 2] += static_cast<unsigned short>(std::abs(fv - avg8(b, ipl)));
				}
				{
					const int a = ptr_r[r0], b = ptr_r[r0 + 1];
					const int ipl = avg8(a, b);
					sad16[8 * 3] += static_cast<unsigned short>(std::abs(fv - avg8(a, ipl)));
					sad16[8 * 4] += static_cast<unsigned short>(std::abs(fv - ipl));
					sad16[8 * 5] += static_cast<unsigned short>(std::abs(fv - avg8(b, ipl)));
				}
				{
					sad16[8 * 6] += static_cast<unsigned short>(std::abs(fv - ptr_r[r0]));
				}
			}
		}

		int min_sad = sad16[8 * 6];
		int min_idx = 6;
		for (int i = 0; i < 6; i++)
		{
			if (sad16[8 * i] < min_sad)
			{
				min_sad = sad16[8 * i];
				min_idx = i;
			}
		}

		if (min_idx < 3)
			dispval += static_cast<float>(-(min_idx - 3)) / 4;
		else if (min_idx < 6)
			dispval -= static_cast<float>(min_idx - 2) / 4;
	}

	/* public functions */

	void SparseStereoBM::init(int SADWindowSize, int nDisparities, bool subPixelDisparity)
	{
		CV_Assert(SADWindowSize % 2 == 1 && SADWindowSize > 0);
		CV_Assert(nDisparities % 8 == 0 && nDisparities > 0);

		_SADWindowSize = SADWindowSize;
		_nDisparities = nDisparities;
		_subPixelDisparity = subPixelDisparity;
	}

	void SparseStereoBM::operator()(const cv::Mat& left, const cv::Mat& right, const std::vector<cv::KeyPoint>& kpts, std::vector<float>& disparity, int prefilter)
	{
		cv::Mat srcLeft;
		cv::Mat srcRight;
		if (prefilter)
		{
			if (cpuHasAVX512())
			{
				prefilterXSobel_AVX512(left, srcLeft, 31);
				prefilterXSobel_AVX512(right, srcRight, 31);
			}
			else if (cpuHasAVX2())
			{
				prefilterXSobel_AVX2(left, srcLeft, 31);
				prefilterXSobel_AVX2(right, srcRight, 31);
			}
			else
			{
				prefilterXSobel(left, srcLeft, 31);
				prefilterXSobel(right, srcRight, 31);
			}
		}
		else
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
		 * harness mode), so it is deliberately not part of this refactor. */
		sampleCorrelationSAD_SSE(left, right, kpts, disparity, _SADWindowSize, _subPixelDisparity);
#endif
	}

	void SparseStereoBM::matchesRightImg(const std::vector<cv::KeyPoint>& kpts, const std::vector<float>& disparity, std::vector<cv::KeyPoint>& matches, int offsetX)
	{
		cv::KeyPoint tmp;

		matches.clear();
		matches.reserve(kpts.size());

		for (size_t i = 0; i < kpts.size(); i++)
		{
			tmp = kpts[i];
			if (disparity[i] < 0)
				tmp.pt.x += disparity[i] + offsetX;
			else
			{
				tmp.pt.x = -1.0f;
				tmp.pt.y = -1.0f;
			}
			matches.push_back(tmp);
		}
	}

	void SparseStereoBM::reprojectPointsTo3d(const std::vector<cv::KeyPoint>& kpts, const std::vector<float>& disparity, const cv::Mat& Q, std::vector<cv::Point3f>& points_3d)
	{
		std::vector<cv::Point3f> points_uvd;
		points_uvd.reserve(kpts.size());
		for (size_t i = 0; i < kpts.size(); i++)
			points_uvd.push_back(cv::Point3f(kpts[i].pt.x, kpts[i].pt.y, -disparity[i]));

		cv::perspectiveTransform(points_uvd, points_3d, Q);
	}

}
