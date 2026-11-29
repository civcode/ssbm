#pragma once
#include <climits>
#include <cstdint>

namespace mycv { namespace detail {
struct Minima { int first=INT_MAX, second=INT_MAX, firstIndex=-1, secondIndex=-1; };

// Each maximal run of equal values is one candidate if both existing
// neighbors are strictly higher. A completely flat curve (including a
// singleton) has no discriminating minimum. Scan left to right, so ties
// retain the lower index (larger disparity in the matcher).
template<class T> inline Minima localMinima(const T* sad,int count)
{
    Minima out;
    for(int i=0;i<count;) {
        int j=i+1;
        while(j<count && sad[j]==sad[i]) ++j;
        if ((i>0 || j<count) && (i==0 || sad[i-1]>sad[i]) &&
            (j==count || sad[j]>sad[i])) {
            // Image SAD <= 257*257*255, safely representable in int.
            const int cost=static_cast<int>(sad[i]);
            if(out.firstIndex<0 || cost<out.first) {
                out.second=out.first; out.secondIndex=out.firstIndex;
                out.first=cost; out.firstIndex=i;
            } else if(out.secondIndex<0 || cost<out.second) {
                out.second=cost; out.secondIndex=i;
            }
        }
        i=j;
    }
    return out;
}
// Percent, not a fractional multiplier. Zero-cost ties are ambiguous,
// while a unique exact zero-cost match is not. Strict threshold comparison.
inline bool needsConsistency(int best,int second,int secondIndex,int percent)
{
    if(secondIndex<0) return false;
    if(best==0) return second==0;
    return 100 * (std::int64_t(second)-best) < std::int64_t(percent)*best;
}
} }
