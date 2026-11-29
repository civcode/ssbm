#pragma once
#include <array>
#include <cstddef>
#include <memory>

namespace mycv { namespace detail {
// All current SAD kernels overwrite every requested output (the scalar
// kernel initializes internally). No reads before the first write.
// Keep storage private to the current range/task, never thread-local.
class MatcherScratch {
    std::array<unsigned,256> local_;
    std::unique_ptr<unsigned[]> heap_;
public:
    explicit MatcherScratch(std::size_t n)
        : heap_(n>local_.size()?new unsigned[n]:nullptr) {}
    unsigned* data() { return heap_?heap_.get():local_.data(); }
};
} }
