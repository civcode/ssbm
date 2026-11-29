/**
 * ssbm_visualize.cpp
 *
 * Visualizes the SSBM (Sparse Stereo Block Matching) algorithm implemented
 * in include/SparseStereoBM.h.
 *
 * Pipeline:
 *  1. Load a single image from a file (this becomes the LEFT view).
 *  2. Create the RIGHT view of the stereo pair by shifting the left view
 *     horizontally to the right by `shift` pixels. The shift may be
 *     fractional (e.g. 8.25, 8.5, 8.75 px): it is realised with a bilinear
 *     warp (cv::warpAffine, INTER_LINEAR), so any sub-pixel shift is
 *     possible - in particular the discrete steps 0.25 / 0.5 / 0.75 px.
 *  3. Apply the Sobel filter to the image:
 *       - a plain cv::Sobel gradient-magnitude image (saved as an extra
 *         debug image, showing the Sobel step of the pipeline);
 *       - the SSBM Sobel-based X-prefilter (SparseStereoBM::prefilterXSobel,
 *         threshold 31) applied to both views before matching.
 *  4. Detect features with the Harris corner detector (cv::cornerHarris).
 *  5. Compute the disparity of every feature with the SSBM sample-
 *     correlation routine (SAD block matching + local-minima search +
 *     uniqueness-ratio left-right consistency check + 0.25-px subpixel
 *     refinement - the library's ComputeSampleCorrelation logic) with four
 *     implementations and compare the results:
 *       - sequential: pure scalar C++ reference (same window/SAD semantics)
 *       - SSE:        SparseStereoBM::computeSADvector / computeSubpixelDisparity
 *       - AVX2:       SparseStereoBM::computeSADvector_AVX2 / computeSubpixelDisparity_AVX2
 *       - AVX-512:    SparseStereoBM::computeSADvector_AVX512 / computeSubpixelDisparity_AVX512
 *     As a cross-check the public library entry points
 *     SparseStereoBM::sampleCorrelationSAD (runtime kernel dispatch) and
 *     SparseStereoBM::sampleCorrelationSAD_AVX512 are run as well.
 *  6. Draw the stereo pair as one image (LEFT = input, RIGHT = shifted) and
 *     draw a line between every detected keypoint and the corresponding
 *     feature found by SSBM in the right view. Save the result and (optionally)
 *     show it in a window.
 *
 * Usage:
 *   ssbm_visualize [image] [shift_px] [out.png] [sub:0/1] [pre:0/1]
 *                  [nDisparities] [SADWindowSize] [show]
 *   defaults: image=sample.jpg, shift=8.25, out=ssbm_visualization.png,
 *             sub=1, pre=1, nDisparities=32, SADWindowSize=15, show=auto
 *   show: 0 = never open a window, 1/other = always open a window,
 *         omitted = open a window only if DISPLAY is set.
 *   examples:
 *     ./ssbm_visualize sample.jpg 8.00 out.png           # integer shift
 *     ./ssbm_visualize sample.jpg 8.25 out.png           # 1/4-px sub-pixel shift
 *     ./ssbm_visualize sample.jpg 8.50 out.png 0 0 48 15 show
 */

#include "SparseStereoBM.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

using namespace mycv;

namespace
{

enum class Kernel { Seq, Sse, Avx2, Avx512 };

const char* kernelName(Kernel k)
{
    switch (k)
    {
    case Kernel::Seq:    return "sequential (scalar)";
    case Kernel::Sse:    return "SSE";
    case Kernel::Avx2:   return "AVX2";
    case Kernel::Avx512: return "AVX-512";
    }
    return "?";
}

/* --------------------------------------------------------------------------
 * Scalar (non-SIMD) reference implementations with exactly the same
 * window/SAD semantics as the library kernels. Used as the "sequential"
 * implementation in the A/B comparison.
 * -------------------------------------------------------------------------- */

/* Mirror of SparseStereoBM::computeSADvector: full SADWindowSize x
 * SADWindowSize window, per-disparity SAD, 32-bit accumulation. */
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

/* Mirror of SparseStereoBM::computeSubpixelDisparity: same candidate shifts
 * (-0.75 .. +0.75 px around the integer disparity in 0.25 px steps) and the
 * same 7x8 u16 scratch layout - slot 8*i holds the SAD at relative shift
 * (i-3)*0.25 px for i = 0..5, slot 48 holds the unshifted value. The library
 * builds the interpolated values with chained 8-bit averages (_mm_avg_epu8 =
 * (a+b+1)/2), which is reproduced exactly here. */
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
    const long long right0 = static_cast<long long>(i_start) - disp;
    if (right0 < 1 || right0 + ipl_ws >= img_r.cols || mrow + wsh >= img_r.rows) return;

    std::memset(sad16, 0, 7 * 8 * sizeof(ushort));
    unsigned costs[7] = {};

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
                costs[0] += static_cast<unsigned int>(std::abs(fv - avg8(a, ipl)));
                costs[1] += static_cast<unsigned int>(std::abs(fv - ipl));
                costs[2] += static_cast<unsigned int>(std::abs(fv - avg8(b, ipl)));
            }
            { // n = 0: a = right[r0], b = right[r0+1] -> slots 3,4,5 (+0.25/+0.5/+0.75)
                const int a = ptr_r[r0], b = ptr_r[r0 + 1];
                const int ipl = avg8(a, b);
                costs[3] += static_cast<unsigned int>(std::abs(fv - avg8(a, ipl)));
                costs[4] += static_cast<unsigned int>(std::abs(fv - ipl));
                costs[5] += static_cast<unsigned int>(std::abs(fv - avg8(b, ipl)));
            }
            { // n = 1: no interpolation -> slot 6 (unshifted)
                costs[6] += static_cast<unsigned int>(std::abs(fv - ptr_r[r0]));
            }
        }
    }

    /* find min sad and adjust disparity value (same logic as the library) */
    for (int i=0; i<7; ++i) sad16[8*i] = static_cast<unsigned short>(costs[i]);
    unsigned min_sad = costs[6]; // sad at the original disparity value
    int min_idx = 6;
    for (int i = 0; i < 6; i++)
    {
        if (costs[i] < min_sad)
        {
            min_sad = costs[i];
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

/* --------------------------------------------------------------------------
 * Per-keypoint SSBM sample-correlation matcher with the SAD / subpixel
 * kernel forced to a single implementation. Mirrors the per-keypoint logic of
 * the library's ComputeSampleCorrelation routine
 * (SparseStereoBM::sampleCorrelationSAD): disparity range from the left
 * image border (rounded to a multiple of 16), SAD vector, local minima
 * search, uniqueness-ratio left-right consistency check and the 0.25-px
 * subpixel refinement.
 * -------------------------------------------------------------------------- */

void runSAD(const cv::Mat& img_feat, const cv::Mat& img_ref, const int mrow,
            const int i_start, const int i_end, const int i_feat, const int sad_ws,
            unsigned int* sad32, unsigned short* sad16, Kernel kernel)
{
    switch (kernel)
    {
    case Kernel::Seq:
        computeSADvector_scalar(img_feat, img_ref, mrow, i_start, i_end, i_feat, sad_ws, sad32);
        break;
    case Kernel::Sse:
        SparseStereoBM::computeSADvector_SSE(img_feat, img_ref, mrow, i_start, i_end, i_feat, sad_ws, sad32, sad16);
        break;
    case Kernel::Avx2:
        SparseStereoBM::computeSADvector_AVX2(img_feat, img_ref, mrow, i_start, i_end, i_feat, sad_ws, sad32, sad16);
        break;
    case Kernel::Avx512:
        SparseStereoBM::computeSADvector_AVX512(img_feat, img_ref, mrow, i_start, i_end, i_feat, sad_ws, sad32, sad16);
        break;
    }
}

void runSubpixel(const cv::Mat& img_l, const cv::Mat& img_r, const int mrow,
                 const int i_feat, int ipl_ws, const unsigned int sad_min,
                 float& dispval, unsigned short* sad16, Kernel kernel)
{
    switch (kernel)
    {
    case Kernel::Seq:
        computeSubpixelDisparity_scalar(img_l, img_r, mrow, i_feat, ipl_ws, sad_min, dispval, sad16);
        break;
    case Kernel::Sse:
        SparseStereoBM::computeSubpixelDisparity_SSE(img_l, img_r, mrow, i_feat, ipl_ws, sad_min, dispval, sad16);
        break;
    case Kernel::Avx2:
        SparseStereoBM::computeSubpixelDisparity_AVX2(img_l, img_r, mrow, i_feat, ipl_ws, sad_min, dispval, sad16);
        break;
    case Kernel::Avx512:
        SparseStereoBM::computeSubpixelDisparity_AVX512(img_l, img_r, mrow, i_feat, ipl_ws, sad_min, dispval, sad16);
        break;
    }
}

void sampleCorrelationForced(const cv::Mat& img_l, const cv::Mat& img_r,
                             const std::vector<cv::KeyPoint>& kpts,
                             std::vector<float>& disparity,
                             int sad_ws, bool subpixel, int nDisparities,
                             Kernel kernel)
{
    const int wsh = sad_ws / 2;
    const int ipl_ws = SUB_PIXEL_DISPARITY_WINDOW_SIZE;

    /* round maxDisparity to closest factor of 16 (as in the library) */
    const int dmax = (nDisparities >> 4) << 4;
    const int buf = (dmax > 0) ? dmax : 1;

    std::vector<unsigned int> sad32(buf);
    std::vector<unsigned short> sad16(buf);
    std::vector<unsigned short> sp16(7 * 8);

    disparity.clear();
    disparity.resize(kpts.size());

    for (size_t idx = 0; idx < kpts.size(); idx++)
    {
        const int mrow = static_cast<int>(kpts[idx].pt.y);
        const int i_feat = static_cast<int>(kpts[idx].pt.x);

        int drange = ((i_feat - wsh) >> 4) << 4; // max range w.r.t. left border
        if (drange > dmax)
            drange = dmax;
        if (drange < 0)
            drange = 0; // keypoint too close to the left image border

        const int i_start = i_feat - drange + 1;
        const int i_end = i_feat;

        if (drange == 0)
        {
            disparity[idx] = FLT_MAX; // invalid, as in the library
            continue;
        }

        std::memset(sad32.data(), 0, static_cast<size_t>(drange) * sizeof(unsigned int));

        /* forward path: left feature window vs right reference window */
        runSAD(img_l, img_r, mrow, i_start, i_end, i_feat, sad_ws,
               sad32.data(), sad16.data(), kernel);

        int sad_min0, sad_min1, idx0, idx1;
        SparseStereoBM::findLocalMinima<unsigned int>(sad32.data(), drange,
                                                      &sad_min0, &sad_min1, &idx0, &idx1);
        if (idx0 < 0) { disparity[idx] = FLT_MAX; continue; }
        float dispval = static_cast<float>(drange - idx0 - 1);

        /* relative difference between min and second-smallest sad value;
         * below UNIQUENESS_RATIO a left-right consistency check is required */
        float delta_rel = FLT_MAX;
        if (idx1 > -1 && sad_min0 != 0)
            delta_rel = static_cast<float>(sad_min1 - sad_min0) / static_cast<float>(sad_min0);

        bool cons_ok = true;
        if (delta_rel < UNIQUENESS_RATIO)
        {
            const int i_feat_rev = i_start + idx0;
            std::memset(sad32.data(), 0, static_cast<size_t>(drange) * sizeof(unsigned int));
            runSAD(img_r, img_l, mrow, i_start, i_end, i_feat_rev, sad_ws,
                   sad32.data(), sad16.data(), kernel);

            int sad_min0_rev;
            SparseStereoBM::findLocalMinima<unsigned int>(sad32.data(), drange,
                                                          &sad_min0_rev, &sad_min1, &idx0, &idx1);
            /* consistency: the backward-path minimum must lie on the left
             * feature point (idx0 == drange-1) */
            cons_ok = (idx0 == drange - 1);
        }

        if (!cons_ok)
        {
            disparity[idx] = FLT_MAX; // failed left-right consistency check
            continue;
        }

        /* subpixel precision: refine in 0.25 px steps around the integer d */
        if (subpixel)
            runSubpixel(img_l, img_r, mrow, i_feat, ipl_ws, sad_min0, dispval,
                        sp16.data(), kernel);

        disparity[idx] = -dispval; // stored negative, as in the library
    }
}

/* --------------------------------------------------------------------------
 * Helpers
 * -------------------------------------------------------------------------- */

struct ImplResult
{
    std::string name;
    double best_ms = 0.0;
    int valid = 0;
    int invalid = 0;
    double max_abs_diff_vs_ref = 0.0;
    bool identical = false;
    std::vector<float> disparity;
};

template <typename RunFn>
ImplResult benchmarkImpl(std::string name, const cv::Mat& img_l, const cv::Mat& img_r,
                         const std::vector<cv::KeyPoint>& kpts, int sad_ws,
                         bool subpixel, int nDisparities, const std::vector<float>& ref_disp,
                         int rounds, RunFn&& run)
{
    ImplResult r;
    r.name = std::move(name);

    /* one warm-up run (also serves as the result run) */
    run(r.disparity);

    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < rounds; i++)
        run(r.disparity);
    const auto t1 = std::chrono::steady_clock::now();
    r.best_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / rounds;

    for (float d : r.disparity)
    {
        if (d < 0)
            r.valid++;
        else
            r.invalid++;
    }
    /* the reference run itself has no vector to compare against */
    if (!ref_disp.empty())
    {
        for (size_t i = 0; i < r.disparity.size(); i++)
            r.max_abs_diff_vs_ref = std::max(r.max_abs_diff_vs_ref,
                                             std::fabs(static_cast<double>(r.disparity[i] - ref_disp[i])));
        r.identical = (r.max_abs_diff_vs_ref == 0.0);
    }
    else
    {
        r.max_abs_diff_vs_ref = 0.0;
        r.identical = true;
    }
    return r;
}

void drawTextOnBlack(cv::Mat& img, const std::string& text, cv::Point p,
                     float scale, int thickness)
{
    cv::Size sz = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, scale, thickness, nullptr);
    cv::rectangle(img, cv::Point(p.x - 3, p.y - sz.height),
                  cv::Point(p.x + sz.width + 3, p.y + 4), cv::Scalar(0, 0, 0), cv::FILLED);
    cv::putText(img, text, p, cv::FONT_HERSHEY_SIMPLEX, scale, cv::Scalar(255, 255, 255),
                thickness);
}

} // namespace

static void print_usage(FILE* f, const char* prog)
{
    std::fprintf(f,
                 "usage: %s [image] [shift_px] [out.png] [sub:0/1] [pre:0/1]\n"
                 "          [nDisparities] [SADWindowSize] [show:0/1]\n"
                 "  defaults: sample.jpg 8.25 ssbm_visualization.png 1 1 32 15 auto\n"
                 "  show: 0 = never show, 1 = always show, omitted = show if DISPLAY is set\n"
                 "  examples:\n"
                 "    %s sample.jpg 8.25 out.png\n"
                 "    %s sample.jpg 8.00 out.png\n"
                 "    %s my.jpg 12.50 out.png 0 1 48 15 1\n",
                 prog, prog, prog, prog);
}

int main(int argc, char** argv)
{
    const char* prog = (argc > 0 && argv[0] && argv[0][0]) ? argv[0] : "ssbm_visualize";
    auto fail = [prog](const std::string& msg) -> int
    {
        std::fprintf(stderr, "error: %s\n", msg.c_str());
        print_usage(stderr, prog);
        return 1;
    };

    if (argc == 1)
    {
        print_usage(stdout, prog);
        std::printf("\nno arguments given -> running with defaults\n\n");
    }

    std::string image_path, out_path;
    double shift;
    int nDisparities, sad_ws;
    bool subpixel, prefilter;
    int show; // -1: never, 0: auto (show if DISPLAY is set), 1: always

    try
    {
        image_path = (argc > 1) ? argv[1] : "sample.jpg";
        shift = (argc > 2) ? std::stod(argv[2]) : 8.25;
        out_path = (argc > 3) ? argv[3] : "ssbm_visualization.png";
        subpixel = (argc > 4) ? (std::string(argv[4]) != "0") : true;
        prefilter = (argc > 5) ? (std::string(argv[5]) != "0") : true;
        nDisparities = (argc > 6) ? std::stoi(argv[6]) : 32;
        sad_ws = (argc > 7) ? std::stoi(argv[7]) : 15;
        show = (argc > 8) ? ((std::string(argv[8]) == "0") ? -1 : 1) : 0;
    }
    catch (const std::exception&)
    {
        return fail("bad command line argument");
    }

    if (shift <= 0.0)
        return fail("shift must be > 0 px");
    if (sad_ws % 2 != 1 || sad_ws < 3)
        return fail("SADWindowSize must be an odd number >= 3");
    if (nDisparities % 8 != 0 || nDisparities < 8)
        return fail("nDisparities must be a multiple of 8 and >= 8");

    /* ------------------------------------------------------------- load --- */
    cv::Mat src = cv::imread(image_path);
    if (src.empty())
        return fail("could not load image: " + image_path);
    if (src.channels() == 3)
        cv::cvtColor(src, src, cv::COLOR_BGR2GRAY);
    src = src.clone();

    const int W = src.cols;
    const int H = src.rows;
    const int wsh = sad_ws / 2;

    if (W < 2 * wsh + 16 || H < 2 * wsh + 16)
        return fail("image too small for SADWindowSize " + std::to_string(sad_ws));
    if (shift >= W - 2 * wsh - 1)
        return fail("shift too large for this image width (needs " +
                    std::to_string(W - 2 * wsh - 1) + " px max)");

    /* nDisparities must cover the shift (plus some margin) */
    const int need = (static_cast<int>(shift) / 8 + 2) * 8;
    if (nDisparities < need)
    {
        std::printf("note: raising nDisparities %d -> %d to cover the shift\n",
                    nDisparities, need);
        nDisparities = need;
    }

    std::printf("==========================================================\n");
    std::printf(" SSBM visualization - Sparse Stereo Block Matching\n");
    std::printf("==========================================================\n");
    std::printf(" input image        : %s (%d x %d)\n", image_path.c_str(), W, H);
    {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.2f", shift);
        std::printf(" shift (right view) : %s px (bilinear warp -> any sub-pixel shift\n", buf);
        std::printf("                       e.g. the discrete steps 0.25/0.5/0.75 px)\n");
    }
    std::printf(" sobel filter       : cv::Sobel magnitude -> ssbm_sobel.png\n");
    std::printf("                       SSBM X-prefilter (prefilterXSobel, ft=31): %s\n",
                prefilter ? "on" : "off");
    std::printf(" harris corners     : block=3, ksize=3, k=0.04, thr=0.1*max\n");
    std::printf(" matching           : SAD window %d, nDisparities %d, subpixel: %s\n",
                sad_ws, nDisparities, subpixel ? "on" : "off");
    std::printf(" cpu simd           : AVX2: %s, AVX-512: %s\n",
                cpuHasAVX2() ? "yes" : "no", cpuHasAVX512() ? "yes" : "no");

    /* -------------------------------------------------------- sobel ------- */
    cv::Mat gx, gy, mag, sobel_mag, src_f;
    src.convertTo(src_f, CV_32F); // Sobel needs a float (or 16S) source
    cv::Sobel(src_f, gx, CV_32F, 1, 0, 3);
    cv::Sobel(src_f, gy, CV_32F, 0, 1, 3);
    cv::magnitude(gx, gy, mag);
    mag.convertTo(sobel_mag, CV_8U);
    cv::imwrite("ssbm_sobel.png", sobel_mag);

    /* ------------------------------------- right view (sub-pixel shifted) ---
     * SSBM convention: the right image is the left image with its content
     * shifted to the LEFT (the right camera sits to the right of the left
     * one, so scene content appears further left in the right image and the
     * disparity is x_left - x_right > 0). The exposed right edge becomes a
     * black band of width `shift` px. */
    cv::Mat M(2, 3, CV_64F, cv::Scalar::all(0));
    M.at<double>(0, 0) = 1.0;
    M.at<double>(0, 2) = -shift;  // content moves to the left by `shift` px
    M.at<double>(1, 1) = 1.0;
    cv::Mat right;
    cv::warpAffine(src, right, M, src.size(), cv::INTER_LINEAR, cv::BORDER_CONSTANT);

    /* ------------------------------------------------------- prefilter ----- */
    cv::Mat left_match, right_match;
    if (prefilter)
    {
        /* SSBM Sobel-based X-prefilter (threshold 31), as used by
         * SparseStereoBM::operator() with prefilter=1 */
        if (cpuHasAVX512())
        {
            SparseStereoBM::prefilterXSobel_AVX512(src, left_match, 31);
            SparseStereoBM::prefilterXSobel_AVX512(right, right_match, 31);
        }
        else if (cpuHasAVX2())
        {
            SparseStereoBM::prefilterXSobel_AVX2(src, left_match, 31);
            SparseStereoBM::prefilterXSobel_AVX2(right, right_match, 31);
        }
        else if (cpuHasSSE2())
        {
            SparseStereoBM::prefilterXSobel_SSE(src, left_match, 31);
            SparseStereoBM::prefilterXSobel_SSE(right, right_match, 31);
        }
        else
        {
            SparseStereoBM::prefilterXSobel(src, left_match, 31);
            SparseStereoBM::prefilterXSobel(right, right_match, 31);
        }
    }
    else
    {
        left_match = src;
        right_match = right;
    }

    /* --------------------------------------------- harris corner detection --- */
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

    const int MAX_KPTS = 10000; //600;
    if (static_cast<int>(kpts.size()) > MAX_KPTS)
    {
        const size_t stride = (kpts.size() + MAX_KPTS - 1) / MAX_KPTS;
        std::vector<cv::KeyPoint> thinned;
        for (size_t i = 0; i < kpts.size(); i += stride)
            thinned.push_back(kpts[i]);
        kpts.swap(thinned);
    }

    std::printf(" keypoints          : %zu detected (capped at %d)\n", kpts.size(), MAX_KPTS);

    if (kpts.empty())
        return fail("no Harris corners detected - lower the threshold or use a richer image");

    /* ------------------------------------- sample correlation: 4 impls ------ */
    const int ROUNDS = 5;
    std::vector<ImplResult> results;

    auto runSeq = [&](std::vector<float>& d) {
        sampleCorrelationForced(left_match, right_match, kpts, d, sad_ws, subpixel, nDisparities, Kernel::Seq);
    };
    auto runSse = [&](std::vector<float>& d) {
        sampleCorrelationForced(left_match, right_match, kpts, d, sad_ws, subpixel, nDisparities, Kernel::Sse);
    };
    auto runAvx2 = [&](std::vector<float>& d) {
        sampleCorrelationForced(left_match, right_match, kpts, d, sad_ws, subpixel, nDisparities, Kernel::Avx2);
    };
    auto runAvx512 = [&](std::vector<float>& d) {
        sampleCorrelationForced(left_match, right_match, kpts, d, sad_ws, subpixel, nDisparities, Kernel::Avx512);
    };

    /* reference result: sequential (scalar) implementation */
    results.push_back(benchmarkImpl("sequential (scalar)", left_match, right_match, kpts,
                                    sad_ws, subpixel, nDisparities, {}, ROUNDS, runSeq));
    const std::vector<float>& ref_disp = results.back().disparity;

    results.push_back(benchmarkImpl("SSE", left_match, right_match, kpts,
                                    sad_ws, subpixel, nDisparities, ref_disp, ROUNDS, runSse));

    /* The forced-kernel rows bypass the library's CPUID dispatch and call
     * the SIMD entry points directly - only run them on CPUs that actually
     * support the ISA (otherwise the first 512-bit opcode is a SIGILL). */
    if (cpuHasAVX2())
        results.push_back(benchmarkImpl("AVX2", left_match, right_match, kpts,
                                        sad_ws, subpixel, nDisparities, ref_disp, ROUNDS, runAvx2));
    else
        std::printf(" AVX2 row skipped   : CPU has no AVX2 (forced kernel would be an illegal instruction)\n");

    if (cpuHasAVX512())
        results.push_back(benchmarkImpl("AVX-512", left_match, right_match, kpts,
                                        sad_ws, subpixel, nDisparities, ref_disp, ROUNDS, runAvx512));
    else
        std::printf(" AVX-512 row skipped: CPU has no AVX-512 (forced kernel would be an illegal instruction)\n");

    /* cross-checks with the public library entry points (ComputeSampleCorrelation) */
    {
        SparseStereoBM sbm(sad_ws, nDisparities, subpixel);
        auto runLibSse = [&](std::vector<float>& d) {
            sbm.sampleCorrelationSAD(left_match, right_match, kpts, d, sad_ws, subpixel);
        };
        results.push_back(benchmarkImpl("lib sampleCorrelationSAD",
                                        left_match, right_match, kpts,
                                        sad_ws, subpixel, nDisparities, ref_disp, ROUNDS, runLibSse));
        /* The _AVX512 entry point now carries its own runtime guard (it
         * forwards to the SSE matcher on non-AVX-512 CPUs), so it is safe
         * to run unconditionally - but a timing row labelled "AVX-512" on a
         * CPU without AVX-512 would be misleading, so skip it. */
        if (cpuHasAVX512())
        {
            auto runLibAvx512 = [&](std::vector<float>& d) {
                sbm.sampleCorrelationSAD_AVX512(left_match, right_match, kpts, d, sad_ws, subpixel);
            };
            results.push_back(benchmarkImpl("lib sampleCorrelationSAD_AVX512",
                                            left_match, right_match, kpts,
                                            sad_ws, subpixel, nDisparities, ref_disp, ROUNDS, runLibAvx512));
        }
        else
            std::printf(" lib AVX-512 row skipped: CPU has no AVX-512\n");
    }

    std::printf("\n sample-correlation results (%zu keypoints, %d rounds each)\n",
                kpts.size(), ROUNDS);
    std::printf(" %-36s %8s %8s %8s %14s %10s\n",
                "implementation", "ms", "valid", "invalid", "max|d-seq|", "identical");
    std::printf(" %-36s %8s %8s %8s %14s %10s\n",
                "----------------------------------------", "--------", "--------",
                "--------", "--------------", "----------");
    for (const ImplResult& r : results)
    {
        std::printf(" %-36s %8.2f %8d %8d %14.4f %10s\n",
                    r.name.c_str(), r.best_ms, r.valid, r.invalid,
                    r.max_abs_diff_vs_ref, r.name == "sequential (scalar)" ? "-" : (r.identical ? "yes" : "NO"));
    }

    /* ------------------------------------------------- disparity statistics */
    const ImplResult& ref = results.front();
    double sum = 0, dmin = FLT_MAX, dmaxv = -FLT_MAX;
    int nv = 0;
    for (float d : ref.disparity)
    {
        if (d < 0)
        {
            const double dd = -d;
            sum += dd;
            dmin = std::min(dmin, dd);
            dmaxv = std::max(dmaxv, dd);
            nv++;
        }
    }
    std::printf("\n disparity statistics (sequential reference)\n");
    std::printf(" valid matches      : %d / %zu\n", nv, ref.disparity.size());
    if (nv > 0)
        std::printf(" mean disparity     : %.3f px  (applied shift: %.2f px)\n", sum / nv, shift);
    if (nv > 1)
        std::printf(" min / max          : %.3f / %.3f px\n", dmin, dmaxv);

    /* ------------------------------------------------------ visualization --- */
    cv::Mat left_bgr, right_bgr;
    cv::cvtColor(src, left_bgr, cv::COLOR_GRAY2BGR);
    cv::cvtColor(right, right_bgr, cv::COLOR_GRAY2BGR);

    cv::Mat canvas;
    cv::hconcat(left_bgr, right_bgr, canvas);

    /* match points in the right view (library helper) */
    std::vector<cv::KeyPoint> matches;
    SparseStereoBM sbm(sad_ws, nDisparities, subpixel);
    sbm.matchesRightImg(kpts, ref.disparity, matches);

    const cv::Scalar colorValid(0, 220, 0);     // green:  line + match
    const cv::Scalar colorKpt(0, 0, 255);       // red:    keypoint
    const cv::Scalar colorBad(0, 0, 200);       // dark red: invalid keypoint
    const cv::Scalar colorMatch(255, 180, 0);   // cyan:   match in right view

    for (size_t i = 0; i < kpts.size(); i++)
    {
        const cv::Point2f p = kpts[i].pt;
        cv::circle(canvas, cv::Point(cvRound(p.x), cvRound(p.y)), 2, colorKpt, 2);

        if (matches[i].pt.x < 0)
        {
            /* invalid match: mark the keypoint with an X, no line */
            const int x = cvRound(p.x), y = cvRound(p.y);
            cv::line(canvas, cv::Point(x - 5, y - 5), cv::Point(x + 5, y + 5), colorBad, 2);
            cv::line(canvas, cv::Point(x - 5, y + 5), cv::Point(x + 5, y - 5), colorBad, 2);
        }
        else
        {
            const cv::Point q(cvRound(W + matches[i].pt.x), cvRound(matches[i].pt.y));
            cv::line(canvas, cv::Point(cvRound(p.x), cvRound(p.y)), q, colorValid, 1);
            cv::circle(canvas, q, 2, colorMatch, 2);
        }
    }

    /* panel titles */
    {
        char t[96];
        std::snprintf(t, sizeof(t), "LEFT: input image - %zu Harris keypoints", kpts.size());
        drawTextOnBlack(canvas, t, cv::Point(8, 18), 0.55f, 1);
        std::snprintf(t, sizeof(t), "RIGHT: shifted left by %.2f px (sub-pixel)", shift);
        drawTextOnBlack(canvas, t, cv::Point(W + 8, 18), 0.55f, 1);
        std::snprintf(t, sizeof(t), "green line = SSBM match (valid %d / %zu)",
                      ref.valid, kpts.size());
        drawTextOnBlack(canvas, t, cv::Point(8, 40), 0.55f, 1);
        std::snprintf(t, sizeof(t), "red X = failed consistency check");
        drawTextOnBlack(canvas, t, cv::Point(8, 62), 0.55f, 1);
    }

    /* results table (implementation comparison) */
    {
        int y = H - 14 - static_cast<int>(results.size()) * 16;
        drawTextOnBlack(canvas, "implementation            ms      valid   max|d-seq|  identical",
                        cv::Point(8, y), 0.45f, 1);
        y += 16;
        for (const ImplResult& r : results)
        {
            char t[96];
            std::snprintf(t, sizeof(t), "%-24s %8.2f %8d  %11.4f  %s",
                          r.name.c_str(), r.best_ms, r.valid, r.max_abs_diff_vs_ref,
                          r.name == "sequential (scalar)" ? "-" : (r.identical ? "yes" : "NO"));
            drawTextOnBlack(canvas, t, cv::Point(8, y), 0.45f, 1);
            y += 16;
        }
    }

    cv::line(canvas, cv::Point(W, 0), cv::Point(W, H), cv::Scalar(128, 128, 128), 1);
    cv::imwrite(out_path, canvas);
    std::printf("\n written:\n  %s   (stereo pair + SSBM match lines)\n", out_path.c_str());
    std::printf("  ssbm_sobel.png   (Sobel gradient magnitude)\n");

    /* ----------------------------------------------------------- show ----- */
    if (show == 1 || (show == 0 && std::getenv("DISPLAY")))
    {
        cv::namedWindow("ssbm_visualize", cv::WINDOW_NORMAL);
        cv::imshow("ssbm_visualize", canvas);
        cv::waitKey(0); // any key closes the window
        cv::destroyWindow("ssbm_visualize");
    }

    return 0;
}
