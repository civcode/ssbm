// Edge cases: keypoint windows outside the image or non-finite coordinates.
#include "SparseStereoBM.h"
#include <cstdio>
#include <limits>

int main()
{
	const int W = 320, H = 240, SADWS = 15, NDISP = 120;
	cv::Mat left(H, W, CV_8UC1), right(H, W, CV_8UC1);
	unsigned seed = 12345;
	for (int y = 0; y < H; y++)
		for (int x = 0; x < W; x++)
		{
			seed = seed * 1103515245u + 12345u;
			left.at<uchar>(y, x) = (uchar)((seed >> 16) & 0xff);
		}
	right = left.clone();

	std::vector<cv::KeyPoint> kpts;
	kpts.push_back(cv::KeyPoint(4.0f, 120.0f, 0.0));   // x < wsh -> negative drange
	kpts.push_back(cv::KeyPoint(6.0f, 60.0f, 0.0));    // x < wsh
	kpts.push_back(cv::KeyPoint(128.0f, 4.0f, 0.0));   // top window outside image
	kpts.push_back(cv::KeyPoint(128.0f, 236.0f, 0.0)); // bottom window outside image
	kpts.push_back(cv::KeyPoint(316.0f, 120.0f, 0.0)); // right window outside image
	kpts.push_back(cv::KeyPoint(-2.0f, 120.0f, 0.0));  // negative coordinate
	kpts.push_back(cv::KeyPoint(
		std::numeric_limits<float>::quiet_NaN(), 120.0f, 0.0)); // non-finite coordinate
	kpts.push_back(cv::KeyPoint(128.0f, 120.0f, 0.0)); // normal

	mycv::SparseStereoBM bm(SADWS, NDISP, false);
	std::vector<float> disp;
	bm(left, right, kpts, disp, 0);
	printf("edge ok\n");
	for (size_t i = 0; i < disp.size(); i++)
		printf("%zu %.6f\n", i, disp[i]);
	return 0;
}
