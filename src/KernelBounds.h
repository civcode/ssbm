#pragma once
#include "SparseStereoBM.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <climits>
#include <cstdlib>

namespace mycv { namespace detail {

// The legacy API uses i_start plus abs(i_feat-i_start) as the feature centre.
// Keep that interpretation, but validate the actual footprint before loading.
inline void checkSad(const cv::Mat& feat, const cv::Mat& ref, int y,
                     int start, int end, int center, int ws, bool simd)
{
    CV_Assert(ws > 0 && ws <= 257 && (ws & 1));
    CV_Assert(feat.type() == CV_8UC1 && ref.type() == CV_8UC1);
    const std::int64_t range = std::abs(std::int64_t(end) - start) + 1;
    const std::int64_t fc = std::int64_t(start) + std::abs(std::int64_t(center) - start);
    const int h = ws / 2;
    CV_Assert(!simd || (range % 16 == 0));
    CV_Assert(range <= INT_MAX && std::abs(std::int64_t(center) - start) <= INT_MAX);
    CV_Assert(y >= h && y < feat.rows - h && y < ref.rows - h);
    CV_Assert(std::int64_t(start) >= h && std::int64_t(start) + range - 1 + h < ref.cols);
    CV_Assert(fc >= h && fc + h < feat.cols);
}

inline bool validKeypoint(const cv::Mat& l, const cv::Mat& r,
                          const cv::Point2f& p, int h)
{
    return std::isfinite(p.x) && std::isfinite(p.y) &&
           p.x >= h && p.y >= h &&
           double(p.x) < std::min(l.cols, r.cols) - h &&
           double(p.y) < std::min(l.rows, r.rows) - h;
}

// Preserve the historic width clamping for in-bounds inputs. If the
// shifted right footprint is not valid, retain integer disparity instead
// of reading a neighbouring row/allocation. The returned width is 0 or 8..32.
inline int subpixelWidth(const cv::Mat& l, const cv::Mat& r, int y, int x,
                         int requested, float disparity)
{
    CV_Assert(requested >= 0 && requested <= 32 && requested % 8 == 0);
    CV_Assert(l.type() == CV_8UC1 && r.type() == CV_8UC1);
    if (!validKeypoint(l, r, cv::Point2f(float(x), float(y)), 0) ||
        !std::isfinite(disparity) || double(disparity) < INT_MIN ||
        double(disparity) > INT_MAX) return 0;
    const int border = std::min({x, y, l.cols - x - 1, l.rows - y - 1});
    const int w = std::min(requested, (border / 8) * 8);
    if (!w) return 0;
    const int h = w / 2;
    const std::int64_t left = std::int64_t(x) - h + 1;
    const std::int64_t right = left - static_cast<int>(disparity);
    if (y - h + 1 < 0 || std::int64_t(y) + h >= r.rows ||
        right - 1 < 0 || right + w >= r.cols) return 0;
    return w;
}

// Masking after a full load cannot prevent an invalid read. Call scalar
// fallback if the padded load footprint does not fit the logical row.
inline bool subpixelVectorFits(const cv::Mat& l, const cv::Mat& r, int x,
                               int w, float disparity)
{
    const std::int64_t left = std::int64_t(x) - w / 2 + 1;
    const std::int64_t right = left - static_cast<int>(disparity);
    const int rounded = (w + 15) / 16 * 16;
    return left + rounded <= l.cols && right + rounded < r.cols;
}

} }
