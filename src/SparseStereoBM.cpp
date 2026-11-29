#include "SparseStereoBM.h"
#include "KernelBounds.h"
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
		detail::checkSad(img_feat, img_ref, mrow, i_start, i_end, i_feat, sad_ws, false);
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

		ipl_ws = detail::subpixelWidth(img_l, img_r, mrow, i_feat, ipl_ws, dispval);
		if (ipl_ws <= 0)
			return;

		const int wsh = ipl_ws / 2;
		const int i_start = i_feat - wsh + 1;
		const int disp = static_cast<int>(dispval);

		std::memset(sad16, 0, 7 * 8 * sizeof(ushort));
    unsigned costs[7] = {};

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
					costs[0] += static_cast<unsigned int>(std::abs(fv - avg8(a, ipl)));
					costs[1] += static_cast<unsigned int>(std::abs(fv - ipl));
					costs[2] += static_cast<unsigned int>(std::abs(fv - avg8(b, ipl)));
				}
				{
					const int a = ptr_r[r0], b = ptr_r[r0 + 1];
					const int ipl = avg8(a, b);
					costs[3] += static_cast<unsigned int>(std::abs(fv - avg8(a, ipl)));
					costs[4] += static_cast<unsigned int>(std::abs(fv - ipl));
					costs[5] += static_cast<unsigned int>(std::abs(fv - avg8(b, ipl)));
				}
				{
					costs[6] += static_cast<unsigned int>(std::abs(fv - ptr_r[r0]));
				}
			}
		}

		for (int i=0; i<7; ++i) sad16[8*i] = static_cast<unsigned short>(costs[i]);
    unsigned min_sad = costs[6];
		int min_idx = 6;
		for (int i = 0; i < 6; i++)
		{
			if (costs[i] < min_sad)
			{
				min_sad = costs[i];
				min_idx = i;
			}
		}

		if (min_idx < 3)
			dispval += static_cast<float>(-(min_idx - 3)) / 4;
		else if (min_idx < 6)
			dispval -= static_cast<float>(min_idx - 2) / 4;
	}

	void SparseStereoBM::prefilterXSobel(const cv::Mat& src, cv::Mat& dst, int ftzero)
	{
		int x, y;
		const int OFS = 256 * 4, TABSZ = OFS * 2 + 256;
		uchar tab[TABSZ];
		cv::Size size = src.size();

		dst.create(src.size(), src.type());

		for (x = 0; x < TABSZ; x++)
			tab[x] = (uchar)(x - OFS < -ftzero ? 0 : x - OFS > ftzero ? ftzero * 2 : x - OFS + ftzero);
		uchar val0 = tab[0 + OFS];

		for (y = 0; y < size.height - 1; y += 2)
		{
			const uchar* srow1 = src.ptr<uchar>(y);
			const uchar* srow0 = y > 0 ? srow1 - src.step : size.height > 1 ? srow1 + src.step : srow1;
			const uchar* srow2 = y < size.height - 1 ? srow1 + src.step : size.height > 1 ? srow1 - src.step : srow1;
			const uchar* srow3 = y < size.height - 2 ? srow1 + src.step * 2 : srow1;
			uchar* dptr0 = dst.ptr<uchar>(y);
			uchar* dptr1 = dptr0 + dst.step;

			dptr0[0] = dptr0[size.width - 1] = dptr1[0] = dptr1[size.width - 1] = val0;
			x = 1;

			for (; x < size.width - 1; x++)
			{
				int d0 = srow0[x + 1] - srow0[x - 1], d1 = srow1[x + 1] - srow1[x - 1],
					d2 = srow2[x + 1] - srow2[x - 1], d3 = srow3[x + 1] - srow3[x - 1];
				int v0 = tab[d0 + d1 * 2 + d2 + OFS];
				int v1 = tab[d1 + d2 * 2 + d3 + OFS];
				dptr0[x] = (uchar)v0;
				dptr1[x] = (uchar)v1;
			}
		}

		for (; y < size.height; y++)
		{
			uchar* dptr = dst.ptr<uchar>(y);
			for (x = 0; x < size.width; x++)
				dptr[x] = val0;
		}
	}

	void SparseStereoBM::sampleCorrelationSAD(const cv::Mat& img_l, const cv::Mat& img_r, const std::vector<cv::KeyPoint>& kpts, std::vector<float>& disparity, int SADWindowSize, bool subpixel_resolution)
	{
		const bool has_avx512 = cpuHasAVX512();
		const bool has_avx2 = !has_avx512 && cpuHasAVX2();
		const bool has_sse2 = !has_avx512 && !has_avx2 && cpuHasSSE2();

		using SadKernel = void (*)(const cv::Mat&, const cv::Mat&, int, int, int, int, int, unsigned int*, unsigned short*);
		using SubpixelKernel = void (*)(const cv::Mat&, const cv::Mat&, int, int, int, const unsigned int, float&, unsigned short*);
		SadKernel sad_kernel = nullptr;
		SubpixelKernel subpixel_kernel = nullptr;

		if (has_avx512)
		{
			sad_kernel = &SparseStereoBM::computeSADvector_AVX512;
			subpixel_kernel = &SparseStereoBM::computeSubpixelDisparity_AVX512;
		}
		else if (has_avx2)
		{
			sad_kernel = &SparseStereoBM::computeSADvector_AVX2;
			subpixel_kernel = &SparseStereoBM::computeSubpixelDisparity_AVX2;
		}
		else if (has_sse2)
		{
			sad_kernel = &SparseStereoBM::computeSADvector_SSE;
			subpixel_kernel = &SparseStereoBM::computeSubpixelDisparity_SSE;
		}
		else
		{
			sad_kernel = &SparseStereoBM::computeSADvector;
			subpixel_kernel = &SparseStereoBM::computeSubpixelDisparity;
		}

		const int wsh = SADWindowSize / 2;
		const int ipl_ws = SUB_PIXEL_DISPARITY_WINDOW_SIZE;
		const int dmax = (_nDisparities >> 4) << 4;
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

			int ndisp = (i_feat - wsh) >> 4;
			int drange = ndisp << 4;
			if (drange > dmax)
			{
				ndisp = dmax >> 4;
				drange = dmax;
			}
			if (drange < 0)
				drange = 0;

			const int i_start = i_feat - drange + 1;
			const int i_end = i_feat;

			std::memset(sad32.data(), 0, static_cast<size_t>(drange) * sizeof(unsigned int));

			if (drange > 0)
			{
				(*sad_kernel)(img_l, img_r, mrow, i_start, i_end, i_feat, SADWindowSize, sad32.data(), sad16_scratch.data());

				int sad_min0, sad_min1, back_idx0, idx1;
				findLocalMinima<unsigned int>(sad32.data(), drange, &sad_min0, &sad_min1, &back_idx0, &idx1);

				float dispval = static_cast<float>(drange - back_idx0 - 1);
				float delta_rel = FLT_MAX;
				if ((idx1 > -1) && (sad_min0 != 0))
					delta_rel = static_cast<float>(sad_min1 - sad_min0) / sad_min0;

				bool is_consistency_check_passed = true;
				if (delta_rel < UNIQUENESS_RATIO)
				{
					const int i_feat_rev = i_start + back_idx0;
					std::memset(sad32.data(), 0, static_cast<size_t>(drange) * sizeof(unsigned int));
					(*sad_kernel)(img_r, img_l, mrow, i_start, i_end, i_feat_rev, SADWindowSize, sad32.data(), sad16_scratch.data());

					findLocalMinima<unsigned int>(sad32.data(), drange, &sad_min0, &sad_min1, &back_idx0, &idx1);
					is_consistency_check_passed = (back_idx0 == (drange - 1));
				}

				if (is_consistency_check_passed)
				{
					if (subpixel_resolution)
						(*subpixel_kernel)(img_l, img_r, mrow, i_feat, ipl_ws, sad_min0, dispval, subpixel_scratch.data());
					disparity[idx] = static_cast<float>(-dispval);
				}
				else
					disparity[idx] = static_cast<float>(FLT_MAX);
			}
			else
				disparity[idx] = static_cast<float>(FLT_MAX);
		}
	}

	/* public functions */

	void SparseStereoBM::init(int SADWindowSize, int nDisparities, bool subPixelDisparity)
	{
		CV_Assert(SADWindowSize % 2 == 1 && SADWindowSize > 0 && SADWindowSize <= 257);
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
			else if (cpuHasSSE2())
			{
				prefilterXSobel_SSE(left, srcLeft, 31);
				prefilterXSobel_SSE(right, srcRight, 31);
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
		sampleCorrelationSAD(left, right, kpts, disparity, _SADWindowSize, _subPixelDisparity);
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
