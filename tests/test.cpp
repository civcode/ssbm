// Behavior-preservation harness for SparseStereoBM memory-management changes.
// Deterministic synthetic stereo pair + keypoint grid; prints disparity,
// matches and 3D reprojection so original vs modified builds can be diffed.
#include "SparseStereoBM.h"
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

int main(int argc, char** argv)
{
	const int W = 320, H = 240;
	const int SADWS = 15;      // odd, as required
	const int NDISP = 120;     // %8==0; dmax rounds to 112 (exercises (>>4)<<4)

	// args: any of "sub" "pre" (x is a positional no-op), and
	// "--backend sse2|avx2|avx512" to force the SIMD backend (sets SSBM_SIMD
	// before the library selects its backend).
	bool subpixel = false;
	int prefilter = 0;
	for (int i = 1; i < argc; i++)
	{
		std::string a = argv[i];
		if (a == "sub") subpixel = true;
		else if (a == "pre") prefilter = 1;
		else if (a == "--backend" && i + 1 < argc) setenv("SSBM_SIMD", argv[++i], 1);
	}

	cv::Mat left(H, W, CV_8UC1), right(H, W, CV_8UC1);

	// deterministic pseudo-random noise background (identical in both images)
	unsigned seed = 12345;
	for (int y = 0; y < H; y++)
		for (int x = 0; x < W; x++)
		{
			seed = seed * 1103515245u + 12345u;
			left.at<uchar>(y, x) = (uchar)((seed >> 16) & 0xff);
		}
	right = left.clone();

	// object in left: rectangle with structured pattern at x=[120,140), y=[40,200)
	for (int y = 40; y < 200; y++)
		for (int x = 120; x < 140; x++)
			left.at<uchar>(y, x) = (uchar)(200 - (x - 120));
	// same object in right shifted 15 px to the left (true disparity 15)
	for (int y = 40; y < 200; y++)
		for (int x = 105; x < 125; x++)
			right.at<uchar>(y, x) = (uchar)(200 - (x - 105));
	// second object: small square with pattern, true disparity 32
	for (int y = 30; y < 40; y++)
		for (int x = 200; x < 212; x++)
			left.at<uchar>(y, x) = (uchar)(60 + ((x * 7 + y * 3) % 195));
	for (int y = 30; y < 40; y++)
		for (int x = 168; x < 180; x++)
			right.at<uchar>(y, x) = (uchar)(60 + ((x * 7 + y * 3) % 195));

	std::vector<cv::KeyPoint> kpts;
	// grid, all x,y >= 16 (keeps x >= SADWS/2 so original code stays in valid range)
	for (int y = 16; y < H - 15; y += 16)
		for (int x = 16; x < W - 15; x += 16)
			kpts.push_back(cv::KeyPoint((float)x, (float)y, 0.0));
	// a few extra points, still x >= 16
	kpts.push_back(cv::KeyPoint(128.0f, 120.0f, 0.0));
	kpts.push_back(cv::KeyPoint(130.0f, 44.0f, 0.0));
	kpts.push_back(cv::KeyPoint(205.0f, 33.0f, 0.0));
	kpts.push_back(cv::KeyPoint(17.0f, 16.0f, 0.0));
	kpts.push_back(cv::KeyPoint(303.0f, 223.0f, 0.0));

	mycv::SparseStereoBM bm(SADWS, NDISP, subpixel);
	std::vector<float> disp;
	bm(left, right, kpts, disp, prefilter);

	printf("mode: subpixel=%d prefilter=%d npts=%zu\n", subpixel ? 1 : 0, prefilter, kpts.size());
	if (disp.size() != kpts.size())
	{
		printf("SIZE MISMATCH disp=%zu kpts=%zu\n", disp.size(), kpts.size());
		return 2;
	}
	for (size_t i = 0; i < disp.size(); i++)
		printf("%zu %.6f\n", i, disp[i]);

	std::vector<cv::KeyPoint> matches;
	bm.matchesRightImg(kpts, disp, matches, 0);
	for (size_t i = 0; i < matches.size(); i++)
		printf("M %.6f %.6f\n", matches[i].pt.x, matches[i].pt.y);

	// 3D reprojection (Q of 4x4 with identity scale)
	cv::Mat Q = cv::Mat::eye(4, 4, CV_32F);
	std::vector<cv::Point3f> pts3d;
	bm.reprojectPointsTo3d(kpts, disp, Q, pts3d);
	for (size_t i = 0; i < pts3d.size(); i++)
		printf("P %.6f %.6f %.6f\n", pts3d[i].x, pts3d[i].y, pts3d[i].z);

	return 0;
}
