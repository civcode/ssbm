#ifndef SPARSE_STEREO_BM_H
#define SPARSE_STEREO_BM_H

#include <opencv2/opencv.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/calib3d.hpp>
#include <tbb/tbb.h>
#include <tbb/parallel_for.h>
#include <tbb/blocked_range.h>
#include <tbb/spin_mutex.h>
#include <iostream>
#include <vector>
#include <string>
#include <cstdlib>
#include <climits>
#include <cfloat>

#include "tbb/parallel_for.h"
#include "tbb/blocked_range.h"
#include "tbb/spin_mutex.h"

#define SUB_PIXEL_DISPARITY_WINDOW_SIZE 32
#define UNIQUENESS_RATIO 15 // percent relative cost difference (strict threshold)

namespace mycv
{
	class SparseStereoBM
	{
	public:
#ifdef HAVE_TBB
		typedef tbb::spin_mutex SampleCorrelationMutexType;
		class ComputeSampleCorrelationParallelTBB
		{
		public:
			const cv::Mat& img_l;
			const cv::Mat& img_r;
			const std::vector<cv::KeyPoint>& kpts;
			std::vector<float>& disparity;
			int SADWindowSize;
			bool subpixel_resolution;
			int nDisparities;

			ComputeSampleCorrelationParallelTBB(const cv::Mat& _img_l, const cv::Mat& _img_r, const std::vector<cv::KeyPoint>& _kpts, std::vector<float>& _disparity, int _SADWindowSize, bool _subpixel_resolution, int _nDisparities) :
			img_l(_img_l), img_r(_img_r), kpts(_kpts), disparity(_disparity), SADWindowSize(_SADWindowSize), subpixel_resolution(_subpixel_resolution), nDisparities(_nDisparities)
			{}
			void operator()(const tbb::blocked_range<int>& range) const;
		};
#endif
		int _SADWindowSize;
		int _nDisparities;
		bool _subPixelDisparity;

#ifdef HAVE_TBB
		static SampleCorrelationMutexType SampleCorrelationMutex;
#endif

		template <class T>
		static void findLocalMinima(T* sad, const int drange, int* _min0, int* _min1, int* _idx0, int* _idx1);

		static void computeSADvector(const cv::Mat& img_feat, const cv::Mat& img_ref, const int mrow, const int i_start, const int i_end, const int i_feat, const int sad_ws, unsigned int* sad32, unsigned short* sad16);
		void sampleCorrelationSAD(const cv::Mat& img_l, const cv::Mat& img_r, const std::vector<cv::KeyPoint>& kpts, std::vector<float>& disparity, int SADWindowSize, bool subpixel_resolution);
		void sampleCorrelationSAD_AVX2(const cv::Mat& img_l, const cv::Mat& img_r, const std::vector<cv::KeyPoint>& kpts, std::vector<float>& disparity, int SADWindowSize, bool subpixel_resolution);
		static void computeSubpixelDisparity(const cv::Mat& img_l, const cv::Mat& img_r, const int mrow, const int i_feat, int ipl_ws, const unsigned int sad_min, float& dispval, unsigned short* sad16);
		static void prefilterXSobel(const cv::Mat& src, cv::Mat& dst, int ftzero);

		static void computeSADvector_SSE(const cv::Mat& img_feat, const cv::Mat& img_ref, const int mrow, const int i_start, const int i_end, const int i_feat, const int sad_ws, unsigned int* sad32, unsigned short* sad16);
		static void computeSubpixelDisparity_SSE(const cv::Mat& img_l, const cv::Mat& img_r, const int mrow, const int i_feat, int ipl_ws, const unsigned int sad_min, float& dispval, unsigned short* sad16);
		static void prefilterXSobel_SSE(const cv::Mat& src, cv::Mat& dst, int ftzero);

		static void computeSADvector_AVX2(const cv::Mat& img_feat, const cv::Mat& img_ref, const int mrow, const int i_start, const int i_end, const int i_feat, const int sad_ws, unsigned int* sad32, unsigned short* sad16);
		static void computeSubpixelDisparity_AVX2(const cv::Mat& img_l, const cv::Mat& img_r, const int mrow, const int i_feat, int ipl_ws, const unsigned int sad_min, float& dispval, unsigned short* sad16);
		static void prefilterXSobel_AVX2(const cv::Mat& src, cv::Mat& dst, int ftzero);

		static void computeSADvector_AVX512(const cv::Mat& img_feat, const cv::Mat& img_ref, const int mrow, const int i_start, const int i_end, const int i_feat, const int sad_ws, unsigned int* sad32, unsigned short* sad16);
		static void computeSubpixelDisparity_AVX512(const cv::Mat& img_l, const cv::Mat& img_r, const int mrow, const int i_feat, int ipl_ws, const unsigned int sad_min, float& dispval, unsigned short* sad16);
		static void prefilterXSobel_AVX512(const cv::Mat& src, cv::Mat& dst, int ftzero);
		void sampleCorrelationSAD_AVX512(const cv::Mat& img_l, const cv::Mat& img_r, const std::vector<cv::KeyPoint>& kpts, std::vector<float>& disparity, int SADWindowSize, bool subpixel_resolution);

	private:
		void sampleCorrelationSAD_SSEParallel(const cv::Mat& img_l, const cv::Mat& img_r, const std::vector<cv::KeyPoint>& kpts, std::vector<float>& disparity, int SADWindowSize, bool subpixel_resolution, int nDisparities);

	public:
		SparseStereoBM(int SADWindowSize, int nDisparities, bool subPixelDisparity = true) { init(SADWindowSize, nDisparities, subPixelDisparity); }
		void init(int SADWindowSize, int nDisparities, bool subPixelDisparity = true);
		void operator()(const cv::Mat& left, const cv::Mat& right, const std::vector<cv::KeyPoint>&kpts, std::vector<float>&disparity, int prefilterXSobel = 1);
		void matchesRightImg(const std::vector<cv::KeyPoint>& kpts, const std::vector<float>& disparity, std::vector<cv::KeyPoint>& matches, int offsetX = 0);
		void reprojectPointsTo3d( const std::vector<cv::KeyPoint>& kpts, const std::vector<float>& disparity, const cv::Mat& Q, std::vector<cv::Point3f>& points_3d);
	};

	bool cpuHasSSE2();
	bool cpuHasAVX2();
	bool cpuHasAVX512();
}
#endif
