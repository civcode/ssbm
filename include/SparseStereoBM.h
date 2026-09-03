#ifndef SPARSE_STEREO_BM_H
#define SPARSE_STEREO_BM_H

#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>

#include <vector>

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
		struct ScratchBuffers;

		int _SADWindowSize;
		int _nDisparities;
		int _subPixelDisparityWindowSize;
		bool _subPixelDisparity;

		void sampleCorrelationSAD_SSEParallel(const cv::Mat& img_l, const cv::Mat& img_r, const std::vector<cv::KeyPoint>& kpts, std::vector<float>& disparity, int SADWindowSize, bool subpixel_resolution, int nDisparities);
		void sampleCorrelationSAD_AVXParallel(const cv::Mat& img_l, const cv::Mat& img_r, const std::vector<cv::KeyPoint>& kpts, std::vector<float>& disparity, int SADWindowSize, bool subpixel_resolution, int nDisparities);
		void sampleCorrelationSAD_AVX2Parallel(const cv::Mat& img_l, const cv::Mat& img_r, const std::vector<cv::KeyPoint>& kpts, std::vector<float>& disparity, int SADWindowSize, bool subpixel_resolution, int nDisparities);
		void sampleCorrelationSAD_AVX512Parallel(const cv::Mat& img_l, const cv::Mat& img_r, const std::vector<cv::KeyPoint>& kpts, std::vector<float>& disparity, int SADWindowSize, bool subpixel_resolution, int nDisparities);
		void sampleCorrelationSADParallel(const cv::Mat& img_l, const cv::Mat& img_r, const std::vector<cv::KeyPoint>& kpts, std::vector<float>& disparity, int SADWindowSize, bool subpixel_resolution, int nDisparities, int simdLevel);

		static void findLocalMinima(const unsigned int* sad, int drange,
			unsigned int* min0, unsigned int* min1, int* idx0, int* idx1);

		static void computeSADvector(const cv::Mat& img_feat, const cv::Mat& img_ref, const int mrow, const int i_start, const int i_end, const int i_feat, const int sad_ws, unsigned int* sad32, unsigned short* sad16);
		static void computeSADvectorForLevel(const cv::Mat& img_feat, const cv::Mat& img_ref, const int mrow, const int i_start, const int i_end, const int i_feat, const int sad_ws, unsigned int* sad32, unsigned short* sad16, int simdLevel);

		void sampleCorrelationSAD_SSE(const cv::Mat& img_l, const cv::Mat& img_r, const std::vector<cv::KeyPoint>& kpts, std::vector<float>& disparity, int SADWindowSize, bool subpixel_resolution);
		void sampleCorrelationSAD_AVX(const cv::Mat& img_l, const cv::Mat& img_r, const std::vector<cv::KeyPoint>& kpts, std::vector<float>& disparity, int SADWindowSize, bool subpixel_resolution);
		void sampleCorrelationSAD_AVX2(const cv::Mat& img_l, const cv::Mat& img_r, const std::vector<cv::KeyPoint>& kpts, std::vector<float>& disparity, int SADWindowSize, bool subpixel_resolution);
		void sampleCorrelationSAD_AVX512(const cv::Mat& img_l, const cv::Mat& img_r, const std::vector<cv::KeyPoint>& kpts, std::vector<float>& disparity, int SADWindowSize, bool subpixel_resolution);
		void sampleCorrelationSAD(const cv::Mat& img_l, const cv::Mat& img_r, const std::vector<cv::KeyPoint>& kpts, std::vector<float>& disparity, int SADWindowSize, bool subpixel_resolution, int simdLevel);
		static float correlateKeypoint(const cv::Mat& img_l, const cv::Mat& img_r,
			const cv::KeyPoint& keypoint, int SADWindowSize, bool subpixel_resolution,
			int nDisparities, int simdLevel, ScratchBuffers& scratch);
	
		static void computeSubpixelDisparity(const cv::Mat& img_l, const cv::Mat& img_r, const int mrow, const int i_feat, int ipl_ws, const unsigned int sad_min, float& dispval, unsigned short* sad16);
		static void computeSubpixelDisparityForLevel(const cv::Mat& img_l, const cv::Mat& img_r, const int mrow, const int i_feat, int ipl_ws, const unsigned int sad_min, float& dispval, unsigned short* sad16, int simdLevel);

		static void prefilterXSobel(const cv::Mat& src, cv::Mat& dst, int ftzero);
		static void prefilterXSobelForLevel(const cv::Mat& src, cv::Mat& dst, int ftzero, int simdLevel);

	public:
		SparseStereoBM(int SADWindowSize, int nDisparities, bool subPixelDisparity = true)
		{
			init(SADWindowSize, nDisparities, subPixelDisparity);
		}

		void init(int SADWindowSize, int nDisparities, bool subPixelDisparity = true);

		// Name of the implementation selected by CPUID/XGETBV runtime dispatch.
		// SSBM_SIMD=sse|avx|avx2|avx512 can cap it for testing and benchmarking.
		static const char* simdImplementation();

		void operator()(const cv::Mat& left, const cv::Mat& right, const std::vector<cv::KeyPoint>&kpts, std::vector<float>&disparity, int prefilterXSobel = 1);

		void matchesRightImg(const std::vector<cv::KeyPoint>& kpts, const std::vector<float>& disparity, std::vector<cv::KeyPoint>& matches, int offsetX = 0);

		void reprojectPointsTo3d( const std::vector<cv::KeyPoint>& kpts, const std::vector<float>& disparity, const cv::Mat& Q, std::vector<cv::Point3f>& points_3d); 

	};
}

#endif // SPARSE_STEREO_BM_H





