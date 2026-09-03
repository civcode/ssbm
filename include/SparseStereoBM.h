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
//#include "tbb/mutex.h"

//#define CONSISTENCY_CHECK_TOLERANCE_PIXELS 0
//#define COMPUTE_SUB_PIXEL_DISPARITY true
#define SUB_PIXEL_DISPARITY_WINDOW_SIZE 32//16//16 //32

#define UNIQUENESS_RATIO 15 //0.5 //FLT_MAX//0.3 //1.0 //INT_MAX //2.0
// delta_rel =(float)(sad_min1-sad_min0)/sad_min0;
// 2.0 means max1 = (1+2.0)*max0
// 1.0 means max1 = (1+1.0)*max0
// 0.5 means max1 = (1+0.5)*max0
// Cd = (C2-C1)/C1
// Cd = 1	... C2=2*C1
// Cd = 3	... C2=3*C1
// Cd = 0.5 ... C2=1.5*C1

//#define BM_MIN_DISPARITY 0


namespace mycv
{
	class SparseStereoBM
	{

	private:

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
			img_l(_img_l),
			img_r(_img_r),
			kpts(_kpts),
			disparity(_disparity),
			SADWindowSize(_SADWindowSize),
			subpixel_resolution(_subpixel_resolution),
			nDisparities(_nDisparities)
			{}

			void operator()(const tbb::blocked_range<int>& range) const;
		};
#endif

		int _SADWindowSize;
		int _nDisparities;
		int _subPixelDisparityWindowSize;
		bool _subPixelDisparity;

#ifdef HAVE_TBB
		static SampleCorrelationMutexType SampleCorrelationMutex;
		void sampleCorrelationSAD_SSEParallel(const cv::Mat& img_l, const cv::Mat& img_r, const std::vector<cv::KeyPoint>& kpts, std::vector<float>& disparity, int SADWindowSize, bool subpixel_resolution, int nDisparities);
#endif

		template <class T> 
		static void findLocalMinima(T* sad, const int drange, int* _min0, int* _min1, int* _idx0, int* _idx1);

		static void computeSADvector(const cv::Mat& img_feat, const cv::Mat& img_ref, const int mrow, const int i_start, const int i_end, const int i_feat, const int sad_ws, unsigned int* sad32, unsigned short* sad16);

		void sampleCorrelationSAD_SSE(const cv::Mat& img_l, const cv::Mat& img_r, const std::vector<cv::KeyPoint>& kpts, std::vector<float>& disparity, int SADWindowSize, bool subpixel_resolution);
	
		static void computeSubpixelDisparity(const cv::Mat& img_l, const cv::Mat& img_r, const int mrow, const int i_feat, int ipl_ws, const unsigned int sad_min, float& dispval, unsigned short* sad16);

		static void prefilterXSobel(const cv::Mat& src, cv::Mat& dst, int ftzero);

		// AVX2 variants of the SIMD kernels above, bit-exact with the SSE
		// versions. Selected at runtime via cpuHasAVX2(); see
		// src/SparseStereoBM_AVX2.cpp.
		static void computeSADvector_AVX2(const cv::Mat& img_feat, const cv::Mat& img_ref, const int mrow, const int i_start, const int i_end, const int i_feat, const int sad_ws, unsigned int* sad32, unsigned short* sad16);
		static void computeSubpixelDisparity_AVX2(const cv::Mat& img_l, const cv::Mat& img_r, const int mrow, const int i_feat, int ipl_ws, const unsigned int sad_min, float& dispval, unsigned short* sad16);
		static void prefilterXSobel_AVX2(const cv::Mat& src, cv::Mat& dst, int ftzero);

	public:
		SparseStereoBM(int SADWindowSize, int nDisparities, bool subPixelDisparity = true)
		{
			init(SADWindowSize, nDisparities, subPixelDisparity);
		}

		void init(int SADWindowSize, int nDisparities, bool subPixelDisparity = true);

		void operator()(const cv::Mat& left, const cv::Mat& right, const std::vector<cv::KeyPoint>&kpts, std::vector<float>&disparity, int prefilterXSobel = 1);

		void matchesRightImg(const std::vector<cv::KeyPoint>& kpts, const std::vector<float>& disparity, std::vector<cv::KeyPoint>& matches, int offsetX = 0);

		void reprojectPointsTo3d( const std::vector<cv::KeyPoint>& kpts, const std::vector<float>& disparity, const cv::Mat& Q, std::vector<cv::Point3f>& points_3d); 

	};

	//
	// Returns true if the current CPU supports AVX2 (and the library was
	// built with the AVX2 kernels enabled). Used for runtime kernel
	// dispatch.
	//
	bool cpuHasAVX2();
}

#endif // SPARSE_STEREO_BM_H








