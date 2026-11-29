#pragma once
#include <algorithm>

namespace mycv { namespace detail {
// Under the corrected plateau/tie rule, the last index wins iff its
// cost is strictly lower than every earlier cost. Singleton/flat curves
// have no minimum. The reduction needs no second-minimum tracking.
inline bool reverseLastWins(const unsigned* costs,int count)
{
    if(count<2) return false;
    const unsigned last=costs[count-1];
    unsigned best=costs[0];
    for(int i=1;i<count-1;++i) best=std::min(best,costs[i]);
    return last<best;
}
} }
