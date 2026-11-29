// Regression test for the SAD u16-overflow flush path (SADWindowSize >= 17).
//
// Same deterministic synthetic scene as tests/test.cpp, but run with
// SADWindowSize = 31 (default) and 17 (argv[1] == "17"); optional
// subpixel mode via argv[2] == "sub".
//
// IMPORTANT: the expected outputs in tests/expected/<seq|tbb>_sad31.txt and
// <seq|tbb>_sad17.txt were generated from tests/sad31_oracle.cpp — an
// INDEPENDENT scalar full-window reference (32-bit accumulation, no flush
// logic) — NOT from the library output. Deriving them from the library
// would re-encode the flush/final-copy bug fixed by P0-1.
//
// Usage: ./test_sad31 [SADWS] [sub]   (SADWS defaults to 31)
#include "SparseStereoBM.h"
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

int main(int argc, char** argv)
{
	const int W = 320, H = 240;
	int SADWS = 31;
	if (argc > 1)
	{
		SADWS = std::atoi(argv[1]);
		if (SADWS <= 0) SADWS = 31;
	}
	const int NDISP = 120;     // exact candidate count, including disparity zero
	const bool subpixel = (argc > 2 && std::string(argv[2]) == "sub");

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
	// grid, all x,y >= 16 (keeps x >= SADWS/2 so the code stays in valid range)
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
	bm(left, right, kpts, disp, 0);

	printf("mode: sadws=%d subpixel=%d npts=%zu\n", SADWS, subpixel ? 1 : 0, kpts.size());
	if (disp.size() != kpts.size())
	{
		printf("SIZE MISMATCH disp=%zu kpts=%zu\n", disp.size(), kpts.size());
		return 2;
	}
	for (size_t i = 0; i < disp.size(); i++)
		printf("%zu %.6f\n", i, disp[i]);

	return 0;
}
