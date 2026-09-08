// Regression test for the SAD flush/final-copy bug (P0-1).
//
// With SADWindowSize = 31 the u16 SAD accumulator overflows after 8/16/24
// rows of 31 and the rows accumulated AFTER the last flush used to be
// silently dropped (the final sad32[i] = sad16[i] copy was skipped). Both
// scenarios below make the lost rows carry the only reliable matching cue,
// so the full-window SAD argmin is unreachable without the fix.
//
// The right image is shifted 20 px left of the left one, so the reported
// disparity (left - right, see the header) is -20 in both scenarios —
// verified against the scalar full-window SAD. On the unfixed kernel
// scenario A reports -170 (argmin over the kept rows only) and scenario B
// reports -111 (flat kept rows -> degenerate argmin at d=0).
//
// Usage: ./test_flush_repro
#include "SparseStereoBM.h"
#include <cmath>
#include <cstdio>
#include <vector>

static bool check(const char* name, float disp, float expected)
{
	printf("%s: %.6f\n", name, disp);
	return std::fabs(disp - expected) < 1e-4f;
}

int main()
{
	const int W = 640, H = 480;
	int failures = 0;

	{
		// Scenario A ("argmin flip", probe9): kept rows 85..108 match best at
		// disparity 5, lost rows 109..115 (full noise) match best at 20 with a
		// stronger cue.
		cv::Mat left(H, W, CV_8UC1), right(H, W, CV_8UC1);
		unsigned seed = 42;
		auto rnd = [&]() { seed = seed * 1103515245u + 12345u; return (uchar)((seed >> 16) & 0xff); };
		for (int y = 0; y < H; y++)
			for (int x = 0; x < W; x++)
			{
				if (y >= 85 && y <= 108) left.at<uchar>(y, x) = (uchar)(124 + rnd() % 9);
				else if (y >= 109 && y <= 115) left.at<uchar>(y, x) = rnd();
				else left.at<uchar>(y, x) = 128;
			}
		for (int y = 0; y < H; y++)
			for (int x = 0; x < W; x++)
			{
				if (y >= 85 && y <= 108) right.at<uchar>(y, x) = (x + 5 < W) ? left.at<uchar>(y, x + 5) : 128;
				else if (y >= 109 && y <= 115) right.at<uchar>(y, x) = (x + 20 < W) ? left.at<uchar>(y, x + 20) : 128;
				else right.at<uchar>(y, x) = 128;
			}

		std::vector<cv::KeyPoint> kpts(1, cv::KeyPoint(200.0f, 100.0f, 0.0f));
		mycv::SparseStereoBM bm(31, 120, false);
		std::vector<float> disp;
		bm(left, right, kpts, disp, false);
		failures += check("argmin_flip", disp[0], -20.0f) ? 0 : 1;
	}

	{
		// Scenario B ("lost rows are the only cue", probe8): flat 128
		// background; only the lost rows 109..115 (noise in left, shifted 20
		// px in right) carry any cue.
		cv::Mat left(H, W, CV_8UC1, cv::Scalar(128)), right(H, W, CV_8UC1, cv::Scalar(128));
		unsigned seed = 42;
		for (int y = 109; y <= 115; y++)
			for (int x = 0; x < W; x++)
			{
				seed = seed * 1103515245u + 12345u;
				left.at<uchar>(y, x) = (uchar)((seed >> 16) & 0xff);
			}
		for (int y = 109; y <= 115; y++)
			for (int x = 0; x < W; x++)
				right.at<uchar>(y, x) = (x + 20 < W) ? left.at<uchar>(y, x + 20) : 128;

		std::vector<cv::KeyPoint> kpts(1, cv::KeyPoint(200.0f, 100.0f, 0.0f));
		mycv::SparseStereoBM bm(31, 120, false);
		std::vector<float> disp;
		bm(left, right, kpts, disp, false);
		failures += check("lost_rows_only", disp[0], -20.0f) ? 0 : 1;
	}

	printf(failures ? "flush_repro FAIL (%d)\n" : "flush_repro ok\n", failures);
	return failures ? 1 : 0;
}
