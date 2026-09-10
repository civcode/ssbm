// tmp_dl1_subpx: per-keypoint A/B of the library's SSE / AVX2 SAD+subpixel
// kernels against the scalar reference mirrors (verbatim copies of the
// computeSADvector_scalar / computeSubpixelDisparity_scalar functions in
// src/ssbm_visualize.cpp), on the exact image/shift/pipeline used in the
// failing ssbm_visualize run (dl1.jpg, shift 17.5, pre=1, ws=15, ndisp=64).
//
// Build (from the project root):
//   g++ -O2 -std=c++17 -mavx2 tmp_dl1_subpx.cpp -o tmp_dl1_subpx \
//       $(pkg-config --cflags --libs opencv4) -Iinclude -Lbuild -lSparseStereoBM -pthread
//   LD_LIBRARY_PATH=build ./tmp_dl1_subpx dl1.jpg 17.5 1
#include "SparseStereoBM.h"
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <vector>
#include <string>
#include <algorithm>

using namespace mycv;

/* --------------------------------------------------------------------------
 * Scalar reference mirrors - VERBATIM from src/ssbm_visualize.cpp
 * ------------------------------------------------------------------------ */
void computeSADvector_scalar(const cv::Mat& img_feat, const cv::Mat& img_ref,
                             const int mrow, const int i_start, const int i_end,
                             const int i_feat, const int sad_ws,
                             unsigned int* sad32)
{
    const int wsh = sad_ws / 2;
    const int drange = std::abs(i_end - i_start) + 1;
    const int h_shift = std::abs(i_feat - i_start);

    std::memset(sad32, 0, static_cast<size_t>(drange) * sizeof(unsigned int));

    for (int m = mrow - wsh; m <= mrow + wsh; m++)            // rows
    {
        const uchar* ptr_ref = img_ref.ptr<uchar>(m);
        const uchar* ptr_feat = img_feat.ptr<uchar>(m);
        for (int n = i_start - wsh; n <= i_start + wsh; n++)  // cols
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

void computeSubpixelDisparity_scalar(const cv::Mat& img_l, const cv::Mat& img_r,
                                     const int mrow, const int i_feat, int ipl_ws,
                                     const unsigned int /*sad_min*/,
                                     float& dispval, unsigned short* sad16)
{
    const auto avg8 = [](int a, int b) { return (a + b + 1) >> 1; }; // _mm_avg_epu8

    int ipl_ws_vec[4] = { i_feat >> 3, mrow >> 3,
                          (img_l.cols - i_feat - 1) >> 3,
                          (img_l.rows - mrow - 1) >> 3 };
    int max_ipl_ws = std::min(ipl_ws_vec[0], ipl_ws_vec[1]);
    max_ipl_ws = std::min(max_ipl_ws, ipl_ws_vec[2]);
    max_ipl_ws = std::min(max_ipl_ws, ipl_ws_vec[3]);
    max_ipl_ws = max_ipl_ws << 3;

    ipl_ws = std::min(ipl_ws, max_ipl_ws);
    if (ipl_ws <= 0)
        return;

    const int wsh = ipl_ws / 2;
    const int i_start = i_feat - wsh + 1;
    const int disp = static_cast<int>(dispval); // integer disparity at entry

    std::memset(sad16, 0, 7 * 8 * sizeof(ushort));

    for (int m = mrow - wsh + 1; m <= mrow + wsh; m++)        // rows
    {
        const uchar* ptr_l = img_l.ptr<uchar>(m);
        const uchar* ptr_r = img_r.ptr<uchar>(m);
        for (int c = i_start; c < i_start + ipl_ws; c++)      // cols
        {
            const int fv = ptr_l[c];
            const int r0 = c - disp; // right column at the integer disparity

            { // n = -1: a = right[r0-1], b = right[r0] -> slots 0,1,2 (-0.75/-0.5/-0.25)
                const int a = ptr_r[r0 - 1], b = ptr_r[r0];
                const int ipl = avg8(a, b);
                sad16[8 * 0] += static_cast<unsigned short>(std::abs(fv - avg8(a, ipl)));
                sad16[8 * 1] += static_cast<unsigned short>(std::abs(fv - ipl));
                sad16[8 * 2] += static_cast<unsigned short>(std::abs(fv - avg8(b, ipl)));
            }
            { // n = 0: a = right[r0], b = right[r0+1] -> slots 3,4,5 (+0.25/+0.5/+0.75)
                const int a = ptr_r[r0], b = ptr_r[r0 + 1];
                const int ipl = avg8(a, b);
                sad16[8 * 3] += static_cast<unsigned short>(std::abs(fv - avg8(a, ipl)));
                sad16[8 * 4] += static_cast<unsigned short>(std::abs(fv - ipl));
                sad16[8 * 5] += static_cast<unsigned short>(std::abs(fv - avg8(b, ipl)));
            }
            { // n = 1: no interpolation -> slot 6 (unshifted)
                sad16[8 * 6] += static_cast<unsigned short>(std::abs(fv - ptr_r[r0]));
            }
        }
    }

    /* find min sad and adjust disparity value (same logic as the library) */
    int min_sad = sad16[8 * 6]; // sad at the original disparity value
    int min_idx = 6;
    for (int i = 0; i < 6; i++)
    {
        if (sad16[8 * i] < min_sad)
        {
            min_sad = sad16[8 * i];
            min_idx = i;
        }
    }

    if (min_idx < 3)
    { // sad min lies left of i_feat -> true disparity is larger
        dispval += static_cast<float>(-(min_idx - 3)) / 4;
    }
    else if (min_idx < 6)
    { // sad min lies right of i_feat -> true disparity is smaller
        dispval -= static_cast<float>(min_idx - 2) / 4;
    }
}

int main(int argc, char** argv)
{
    const std::string image = (argc > 1) ? argv[1] : "dl1.jpg";
    const double shift = (argc > 2) ? std::atof(argv[2]) : 17.5;
    const int pre = (argc > 3) ? std::atoi(argv[3]) : 1;

    const int sad_ws = 15, nDisparities = 64, MAX_KPTS = 10000;
    const int wsh = sad_ws / 2;

    cv::Mat src = cv::imread(image);
    if (src.channels() == 3)
        cv::cvtColor(src, src, cv::COLOR_BGR2GRAY);
    src = src.clone();
    const int W = src.cols, H = src.rows;

    /* same warped right view as ssbm_visualize */
    cv::Mat M(2, 3, CV_64F, cv::Scalar::all(0));
    M.at<double>(0, 2) = -shift;
    M.at<double>(1, 1) = 1.0;
    cv::Mat right;
    cv::warpAffine(src, right, M, src.size(), cv::INTER_LINEAR, cv::BORDER_CONSTANT);

    cv::Mat left_match, right_match;
    if (pre)
    {
        SparseStereoBM::prefilterXSobel(src, left_match, 31);
        SparseStereoBM::prefilterXSobel(right, right_match, 31);
    }
    else
    {
        left_match = src;
        right_match = right;
    }

    /* same Harris detection + cap as ssbm_visualize */
    cv::Mat resp;
    cv::cornerHarris(src, resp, 3, 3, 0.04);
    double maxVal = 0;
    cv::minMaxIdx(resp, nullptr, &maxVal);
    const double thr = 0.1 * maxVal;
    std::vector<cv::KeyPoint> kpts;
    for (int y = wsh; y < H - wsh; y++)
        for (int x = wsh; x < W - wsh; x++)
            if (resp.at<float>(y, x) > thr)
                kpts.push_back(cv::KeyPoint(static_cast<float>(x), static_cast<float>(y), 8.0f));
    if (static_cast<int>(kpts.size()) > MAX_KPTS)
    {
        const size_t stride = (kpts.size() + MAX_KPTS - 1) / MAX_KPTS;
        std::vector<cv::KeyPoint> thinned;
        for (size_t i = 0; i < kpts.size(); i += stride)
            thinned.push_back(kpts[i]);
        kpts.swap(thinned);
    }
    std::printf("image %s %dx%d  kpts: %zu  pre=%d\n", image.c_str(), W, H, kpts.size(), pre);

    const int dmax = (nDisparities >> 4) << 4;
    std::vector<unsigned int>   sad32(dmax > 0 ? dmax : 1);
    std::vector<unsigned short> sad16(dmax > 0 ? dmax : 1);
    std::vector<unsigned short> sp16(7 * 8);
    std::vector<unsigned int>   ref_sad(dmax > 0 ? dmax : 1);

    long sad_mm = 0, sp_mm_sse = 0, sp_mm_avx2 = 0;
    size_t first_sad_mm = (size_t)-1, first_sp_mm = (size_t)-1;
    int shown = 0, checked = 0;

    for (size_t idx = 0; idx < kpts.size(); idx++)
    {
        const int mrow = static_cast<int>(kpts[idx].pt.y);
        const int i_feat = static_cast<int>(kpts[idx].pt.x);

        int drange = ((i_feat - wsh) >> 4) << 4;
        if (drange > dmax) drange = dmax;
        if (drange < 0) drange = 0;
        if (drange == 0) continue;
        const int i_start = i_feat - drange + 1, i_end = i_feat;

        /* ---- 1. SAD: library SSE vs scalar mirror ---- */
        std::memset(sad32.data(), 0, static_cast<size_t>(drange) * sizeof(unsigned int));
        SparseStereoBM::computeSADvector(left_match, right_match, mrow, i_start, i_end, i_feat,
                                         sad_ws, sad32.data(), sad16.data());
        computeSADvector_scalar(left_match, right_match, mrow, i_start, i_end, i_feat,
                                sad_ws, ref_sad.data());
        const bool sad_ok = std::memcmp(sad32.data(), ref_sad.data(), drange * sizeof(unsigned int)) == 0;
        if (!sad_ok)
        {
            sad_mm++;
            if (first_sad_mm == (size_t)-1) first_sad_mm = idx;
            if (shown < 8)
            {
                shown++;
                std::printf("SAD mismatch kpt %zu (mrow=%d i_feat=%d drange=%d): first 8 entries\n",
                            idx, mrow, i_feat, drange);
                for (int d = 0; d < std::min(drange, 8); d++)
                    std::printf("  d=%2d lib=%u scalar=%u diff=%ld\n", d, sad32[d], ref_sad[d],
                                (long)sad32[d] - (long)ref_sad[d]);
            }
        }

        /* ---- min + LR consistency (library path, as in visualize) ---- */
        int sad_min0, sad_min1, idx0, idx1;
        SparseStereoBM::findLocalMinima<unsigned int>(sad32.data(), drange, &sad_min0, &sad_min1, &idx0, &idx1);
        float dispval = static_cast<float>(drange - idx0 - 1);
        float delta_rel = FLT_MAX;
        if (idx1 > -1 && sad_min0 != 0)
            delta_rel = static_cast<float>(sad_min1 - sad_min0) / static_cast<float>(sad_min0);
        if (delta_rel < UNIQUENESS_RATIO)
        {
            const int i_feat_rev = i_start + idx0;
            std::memset(sad32.data(), 0, static_cast<size_t>(drange) * sizeof(unsigned int));
            SparseStereoBM::computeSADvector(right_match, left_match, mrow, i_start, i_end, i_feat_rev,
                                             sad_ws, sad32.data(), sad16.data());
            int sad_min0_rev;
            SparseStereoBM::findLocalMinima<unsigned int>(sad32.data(), drange, &sad_min0_rev, &sad_min1, &idx0, &idx1);
            if (idx0 != drange - 1)
                continue; // invalid in library path too
        }
        checked++;

        /* ---- 2. subpixel: SSE vs AVX2 vs scalar, same input ---- */
        const int ipl_ws_vec[4] = { i_feat >> 3, mrow >> 3,
                                    (left_match.cols - i_feat - 1) >> 3,
                                    (left_match.rows - mrow - 1) >> 3 };
        int max_ipl_ws = std::min(std::min(ipl_ws_vec[0], ipl_ws_vec[1]),
                                  std::min(ipl_ws_vec[2], ipl_ws_vec[3])) << 3;
        const int ipl_ws_eff = std::min(32, max_ipl_ws);

        float d_sse = dispval;
        std::vector<ushort> s_sse(56);
        SparseStereoBM::computeSubpixelDisparity(left_match, right_match, mrow, i_feat, 32, sad_min0, d_sse, sp16.data());
        s_sse.assign(sp16.begin(), sp16.end());

        float d_avx2 = dispval;
        std::vector<ushort> s_avx2(56);
        SparseStereoBM::computeSubpixelDisparity_AVX2(left_match, right_match, mrow, i_feat, 32, sad_min0, d_avx2, sp16.data());
        s_avx2.assign(sp16.begin(), sp16.end());

        float d_scalar = dispval;
        std::vector<ushort> s_scalar(56);
        computeSubpixelDisparity_scalar(left_match, right_match, mrow, i_feat, 32, 0, d_scalar, sp16.data());
        s_scalar.assign(sp16.begin(), sp16.end());

        const bool sse_ok  = std::memcmp(s_sse.data(),  s_scalar.data(), 56 * sizeof(ushort)) == 0 && d_sse  == d_scalar;
        const bool avx2_ok = std::memcmp(s_avx2.data(), s_scalar.data(), 56 * sizeof(ushort)) == 0 && d_avx2 == d_scalar;
        if (!sse_ok)  sp_mm_sse++;
        if (!avx2_ok) sp_mm_avx2++;

        if ((!sse_ok || !avx2_ok) && first_sp_mm == (size_t)-1)
            first_sp_mm = idx;
        if (!sse_ok && shown < 8)
        {
            shown++;
            std::printf("SUBPIXEL mismatch kpt %zu (mrow=%d i_feat=%d ipl_ws=%d in_d=%.1f):\n",
                        idx, mrow, i_feat, ipl_ws_eff, dispval);
            std::printf("  slot  SSE      AVX2     scalar   delta(disp)\n");
            for (int i = 0; i < 7; i++)
                std::printf("  %d   %6u   %6u   %6u    %.3f %.3f %.3f\n", i,
                            (unsigned)s_sse[8 * i], (unsigned)s_avx2[8 * i], (unsigned)s_scalar[8 * i],
                            d_sse, d_avx2, d_scalar);
        }
    }

    std::printf("\nchecked %d valid keypoints\n", checked);
    std::printf("SAD mismatches      : %ld (first kpt %zu)\n", sad_mm, first_sad_mm);
    std::printf("subpixel mismatches : SSE %ld (first %zu)   AVX2 %ld\n",
                sp_mm_sse, first_sp_mm, sp_mm_avx2);
    return 0;
}
