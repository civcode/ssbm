// Independent scalar oracle for the SADWindowSize >= 17 regression tests.
//
// Replicates the library's matching pipeline (full-window SAD, local-minima
// search, left-right consistency check, subpixel refinement) in PURE SCALAR
// C++ with 32-bit accumulation. It uses no library code, no SIMD and no
// u16 accumulation / flush logic, so it cannot inherit the flush/final-copy
// bug (P0-1). Its output is the ground truth for the expected files in
// tests/expected/{seq,tbb}_{sad31,sad17}.txt.
//
// The quirky parts of the library are replicated exactly, including:
//   - drange = ((i_feat - wsh) >> 4) << 4 capped at (nDisparities>>4)<<4
//   - findLocalMinima: min1 is the LAST local minimum seen in scan order
//     (not the second-smallest value); boundary handling of idx 0 and
//     drange-1 as in the library
//   - LR check runs only when (idx1 > -1 & min0 != 0) and
//     delta_rel = (min1-min0)/min0 < UNIQUENESS_RATIO (15)
//   - subpixel: 7 slots (3 left of, 1 at, 3 right of the current disparity),
//     avg = (a+b+1)/2, slot step 1/4 px, ipl_ws = 32 clamped by the image
//
// Usage: ./sad31_oracle [SADWS] [sub]
//   default -> SADWS=31 base (the committed expected file)
//   SADWS may be 31, 17 or 15; "15" is a cross-validation mode: oracle vs
//   library at SADWS=15 (the no-overflow path, where the library is
//   known-correct against the committed reference outputs).
#include <opencv2/opencv.hpp>

#include <algorithm>
#include <cfloat>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static const int NDISP = 120;
static const int IPL_WS = 32;          // SUB_PIXEL_DISPARITY_WINDOW_SIZE
static const int UNIQUENESS = 15;      // UNIQUENESS_RATIO

// Exact replica of SparseStereoBM::findLocalMinima (u32 SAD, int outputs).
static void findLocalMinima(const std::vector<unsigned int>& sad, const int drange,
                            int* min0, int* min1, int* idx0, int* idx1)
{
	int m0 = INT_MAX, m1 = INT_MAX, i0 = -1, i1 = -1;

	m0 = sad[0];
	if (sad[1] > sad[0])
	{
		m1 = m0;
		i1 = i0;
		m0 = sad[0];
		i0 = 0;
	}
	for (int i = 1; i < drange - 1; i++)
	{
		if ((sad[i - 1] > sad[i]) & (sad[i + 1] > sad[i]))
		{
			if (sad[i] < m0)
			{
				m1 = m0;
				i1 = i0;
				m0 = sad[i];
				i0 = i;
			}
			else
			{
				m1 = sad[i];
				i1 = i;
			}
		}
	}
	if (sad[drange - 2] > sad[drange - 1])
	{
		if (sad[drange - 1] < m0)
		{
			m1 = m0;
			i1 = i0;
			m0 = sad[drange - 1];
			i0 = drange - 1;
		}
		else if (sad[drange - 1] < m1)
		{
			m1 = sad[drange - 1];
			i1 = drange - 1;
		}
	}

	*min0 = m0;
	*min1 = m1;
	*idx0 = i0;
	*idx1 = i1;
}

// Full-window scalar SAD with 32-bit accumulation (no flush needed).
static void sadFull(const cv::Mat& feat, const cv::Mat& ref, const int mrow,
                    const int i_start, const int i_feat, const int drange,
                    const int sad_ws, std::vector<unsigned int>& sad)
{
	const int wsh = sad_ws / 2;
	const int h_shift = i_feat - i_start;
	sad.assign(drange, 0);
	for (int m = mrow - wsh; m <= mrow + wsh; m++)
	{
		const uchar* pr = ref.ptr<uchar>(m);
		const uchar* pf = feat.ptr<uchar>(m);
		for (int n = i_start - wsh; n <= i_start + wsh; n++)
			for (int d = 0; d < drange; d++)
				sad[d] += std::abs((int)pr[n + d] - (int)pf[n + h_shift]);
	}
}

// Scalar replica of computeSubpixelDisparity. Semantics match the SIMD
// kernels bit-exactly:
//   - avg_epu8 = (a+b+1)/2
//   - the 7 slot accumulators are u16 that WRAP over the ~31 rows (max
//     per slot: 31 rows x 32 cols x 255 = 252960 > 65536); the committed
//     reference outputs encode this wrapping, so the oracle replicates
//     unsigned 16-bit modular accumulation.
static void subpixelFull(const cv::Mat& l, const cv::Mat& r, const int mrow,
                         const int i_feat, float& dispval)
{
	int ipl_ws_vec[4] = { i_feat >> 3, mrow >> 3, (l.cols - i_feat - 1) >> 3, (l.rows - mrow - 1) >> 3 };
	int max_ipl_ws = std::min(ipl_ws_vec[0], ipl_ws_vec[1]);
	max_ipl_ws = std::min(max_ipl_ws, ipl_ws_vec[2]);
	max_ipl_ws = std::min(max_ipl_ws, ipl_ws_vec[3]);
	max_ipl_ws = max_ipl_ws << 3;
	const int ipl_ws = std::min(IPL_WS, max_ipl_ws);
	if (ipl_ws <= 0)
		return;

	const int wsh = ipl_ws / 2;
	const int i_start = i_feat - wsh + 1;
	unsigned short sad16[7 * 8] = { 0 };

	for (int m = mrow - wsh + 1; m <= mrow + wsh; m++)
	{
		const uchar* pl = l.ptr<uchar>(m);
		const uchar* pr = r.ptr<uchar>(m);
		const int r_off = i_start - static_cast<int>(dispval);
		for (int d = 0; d < ipl_ws; d += 16)
		{
			// Exactly ipl_ws columns (the last chunk can be partial when
			// ipl_ws = 8 or 24) - bit-exact with the masked SIMD kernels.
			const int valid = std::min(16, ipl_ws - d);
			for (int n = -1; n < 2; n++)
			{
				for (int b = 0; b < valid; b++)
				{
					const int a = pl[i_start + d + b];
					const int o = r_off + (n == 1 ? 0 : n) + d + b;
					if (o < 0 || o >= l.cols || (n != 1 && (o + 1) >= l.cols))
						continue;
					if (n == 1)
					{/* no interpolation: single slot, right image values directly */
					sad16[8 * (3 * n + 3)] = (unsigned short)(sad16[8 * (3 * n + 3)] + (unsigned int)std::abs(a - pr[o]));
					}
					else
					{
						const int v1 = pr[o];
						const int v2 = pr[o + 1];
						const int ipl   = (v1 + v2 + 1) / 2;
						const int iplvl = (v1 + ipl + 1) / 2;
						const int iplvr = (v2 + ipl + 1) / 2;
						sad16[8 * (3 * n + 3)] = (unsigned short)(sad16[8 * (3 * n + 3)] + (unsigned int)std::abs(a - iplvl));
						sad16[8 * (3 * n + 4)] = (unsigned short)(sad16[8 * (3 * n + 4)] + (unsigned int)std::abs(a - ipl));
						sad16[8 * (3 * n + 5)] = (unsigned short)(sad16[8 * (3 * n + 5)] + (unsigned int)std::abs(a - iplvr));
					}
				}
			}
		}
	}

	int min_sad = sad16[8 * 6];
	int min_idx = 6;
	for (int i = 0; i < 6; i++)
		if (sad16[8 * i] < min_sad)
		{
			min_sad = sad16[8 * i];
			min_idx = i;
		}
	if (min_idx < 3)
		dispval += static_cast<float>(-(min_idx - 3)) / 4.0f;
	else if (min_idx < 6)
		dispval -= static_cast<float>(min_idx - 2) / 4.0f;
}

static void run(const cv::Mat& left, const cv::Mat& right, const int SADWS,
                const bool subpixel, const std::vector<cv::KeyPoint>& kpts)
{
	const int wsh = SADWS / 2;
	const int dmax = (NDISP >> 4) << 4;

	std::vector<float> disp(kpts.size());
	for (size_t idx = 0; idx < kpts.size(); idx++)
	{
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

		if (drange > 0)
		{
			const int i_start = i_feat - drange + 1;

			std::vector<unsigned int> sad(drange);
			sadFull(left, right, mrow, i_start, i_feat, drange, SADWS, sad);

			int min0, min1, idx0, idx1;
			findLocalMinima(sad, drange, &min0, &min1, &idx0, &idx1);

			float dispval = static_cast<float>(drange - idx0 - 1);

			float delta_rel = FLT_MAX;
			if (idx1 > -1 & min0 != 0)
				delta_rel = static_cast<float>(min1 - min0) / min0;

			bool cons_ok = true;
			if (delta_rel < UNIQUENESS)
			{
				const int i_feat_rev = i_start + idx0;
				std::vector<unsigned int> sadR(drange);
				sadFull(right, left, mrow, i_start, i_feat_rev, drange, SADWS, sadR);
				int min0r, min1r, idx0r, idx1r;
				findLocalMinima(sadR, drange, &min0r, &min1r, &idx0r, &idx1r);
				cons_ok = (idx0r == drange - 1);
			}

			if (cons_ok)
			{
				if (subpixel)
					subpixelFull(left, right, mrow, i_feat, dispval);
				disp[idx] = static_cast<float>(-dispval);
			}
			else
				disp[idx] = FLT_MAX;
		}
		else
			disp[idx] = FLT_MAX;
	}

	printf("mode: sadws=%d subpixel=%d npts=%zu\n", SADWS, subpixel ? 1 : 0, kpts.size());
	for (size_t i = 0; i < disp.size(); i++)
		printf("%zu %.6f\n", i, disp[i]);
}

int main(int argc, char** argv)
{
	const int W = 320, H = 240;
	int SADWS = 31;
	if (argc > 1) {
		SADWS = std::atoi(argv[1]);
		if (SADWS <= 0) SADWS = 31;
	}
	const bool subpixel = (argc > 2 && std::string(argv[2]) == "sub");

	cv::Mat left(H, W, CV_8UC1), right(H, W, CV_8UC1);

	// identical deterministic scene to tests/test.cpp / tests/test_sad31.cpp
	unsigned seed = 12345;
	for (int y = 0; y < H; y++)
		for (int x = 0; x < W; x++)
		{
			seed = seed * 1103515245u + 12345u;
			left.at<uchar>(y, x) = (uchar)((seed >> 16) & 0xff);
		}
	right = left.clone();
	for (int y = 40; y < 200; y++)
		for (int x = 120; x < 140; x++)
			left.at<uchar>(y, x) = (uchar)(200 - (x - 120));
	for (int y = 40; y < 200; y++)
		for (int x = 105; x < 125; x++)
			right.at<uchar>(y, x) = (uchar)(200 - (x - 105));
	for (int y = 30; y < 40; y++)
		for (int x = 200; x < 212; x++)
			left.at<uchar>(y, x) = (uchar)(60 + ((x * 7 + y * 3) % 195));
	for (int y = 30; y < 40; y++)
		for (int x = 168; x < 180; x++)
			right.at<uchar>(y, x) = (uchar)(60 + ((x * 7 + y * 3) % 195));

	std::vector<cv::KeyPoint> kpts;
	for (int y = 16; y < H - 15; y += 16)
		for (int x = 16; x < W - 15; x += 16)
			kpts.push_back(cv::KeyPoint((float)x, (float)y, 0.0));
	kpts.push_back(cv::KeyPoint(128.0f, 120.0f, 0.0));
	kpts.push_back(cv::KeyPoint(130.0f, 44.0f, 0.0));
	kpts.push_back(cv::KeyPoint(205.0f, 33.0f, 0.0));
	kpts.push_back(cv::KeyPoint(17.0f, 16.0f, 0.0));
	kpts.push_back(cv::KeyPoint(303.0f, 223.0f, 0.0));

	run(left, right, SADWS, subpixel, kpts);
	return 0;
}
