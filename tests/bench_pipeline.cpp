// End-to-end benchmark: full SparseStereoBM::operator() over the same
// synthetic stereo pair and 271 keypoints as tests/test.cpp.
//
// To compare SSE vs AVX2, build the library twice and run this in both:
//   cmake -S . -B build_seq       -DCMAKE_BUILD_TYPE=Release            (AVX2)
//   cmake -S . -B build_seq_sse   -DCMAKE_BUILD_TYPE=Release -DUSE_AVX2=OFF (SSE only)
//   cmake -S . -B build_tbb       -DCMAKE_BUILD_TYPE=Release -DUSE_TBB=ON (AVX2 + TBB)
//   cmake -S . -B build_tbb_sse   -DCMAKE_BUILD_TYPE=Release -DUSE_TBB=ON -DUSE_AVX2=OFF
//
// Usage: ./bench_pipeline [sub] [pre] [iters=100] [W=320 H=240]
#include "SparseStereoBM.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;

int main(int argc, char** argv)
{
	const bool subpixel = (argc > 1 && std::string(argv[1]) == "sub");
	const int prefilter = (argc > 2 && std::string(argv[2]) == "pre") ? 1 : 0;
	const int iters = (argc > 3) ? std::atoi(argv[3]) : 100;
	const int W = (argc > 4) ? std::atoi(argv[4]) : 320;
	const int H = (argc > 5) ? std::atoi(argv[5]) : 240;

	const int SADWS = 15, NDISP = 120;
	// scale the reference 320x240 scene to W x H
	const float sx = (float)W / 320.0f, sy = (float)H / 240.0f;

	cv::Mat left(H, W, CV_8UC1), right(H, W, CV_8UC1);

	// identical deterministic pair to tests/test.cpp
	unsigned seed = 12345;
	for (int y = 0; y < H; y++)
		for (int x = 0; x < W; x++)
		{
			seed = seed * 1103515245u + 12345u;
			left.at<uchar>(y, x) = (uchar)((seed >> 16) & 0xff);
		}
	right = left.clone();
	const int y0 = 40, y1 = 200, x0 = 120, w1 = 20, shift = 15;
	for (int y = y0; y < y1; y++)
		for (int x = (int)(x0 * sx); x < (int)((x0 + w1) * sx); x++)
			left.at<uchar>(y, x) = (uchar)(200 - (x - (int)(x0 * sx)));
	for (int y = y0; y < y1; y++)
		for (int x = (int)((x0 - shift) * sx); x < (int)((x0 - shift + w1) * sx); x++)
			right.at<uchar>(y, x) = (uchar)(200 - (x - (int)((x0 - shift) * sx)));
	for (int y = (int)(30 * sy); y < (int)(40 * sy); y++)
		for (int x = (int)(200 * sx); x < (int)(212 * sx); x++)
			left.at<uchar>(y, x) = (uchar)(60 + ((x * 7 + y * 3) % 195));
	for (int y = (int)(30 * sy); y < (int)(40 * sy); y++)
		for (int x = (int)(168 * sx); x < (int)(180 * sx); x++)
			right.at<uchar>(y, x) = (uchar)(60 + ((x * 7 + y * 3) % 195));

	std::vector<cv::KeyPoint> kpts;
	for (int y = 16; y < H - 15; y += 16)
		for (int x = 16; x < W - 15; x += 16)
			kpts.push_back(cv::KeyPoint((float)x, (float)y, 0.0));
	kpts.push_back(cv::KeyPoint(128.0f * sx, 120.0f * sy, 0.0));
	kpts.push_back(cv::KeyPoint(130.0f * sx, 44.0f * sy, 0.0));
	kpts.push_back(cv::KeyPoint(205.0f * sx, 33.0f * sy, 0.0));
	kpts.push_back(cv::KeyPoint(17.0f, 16.0f, 0.0));
	kpts.push_back(cv::KeyPoint((float)(W - 17), (float)(H - 17), 0.0));

	mycv::SparseStereoBM bm(SADWS, NDISP, subpixel);
	std::vector<float> disp;

	// warmup (first call pays for allocations / page faults)
	bm(left, right, kpts, disp, prefilter);

	std::vector<double> ms;
	ms.reserve(iters);
	for (int i = 0; i < iters; i++)
	{
		auto t0 = Clock::now();
		bm(left, right, kpts, disp, prefilter);
		auto t1 = Clock::now();
		ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
	}
	std::sort(ms.begin(), ms.end());
	double sum = 0;
	for (double v : ms)
		sum += v;

	printf("pipeline: size=%dx%d npts=%zu subpixel=%d prefilter=%d avx2=%d tbb=%d iters=%d | "
	       "best %8.3f ms   median %8.3f ms   avg %8.3f ms\n",
		W, H, kpts.size(), subpixel ? 1 : 0, prefilter, mycv::cpuHasAVX2() ? 1 : 0,
#ifdef HAVE_TBB
		1
#else
		0
#endif
		, iters, ms.front(), ms[ms.size() / 2], sum / iters);
	return 0;
}
