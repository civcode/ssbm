#pragma once
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>

namespace mycv { namespace detail {
// Diagnostic-only counters; caller owns storage and uses one sequential
// matcher range. Never share a ProfileData across concurrent workers.
enum class ProfileStage : std::size_t {
    Prefilter, ForwardSad, ForwardMinimum, ReverseSad, ReverseMinimum,
    Subpixel, Count
};
struct ProfileSample { std::uint64_t nanoseconds=0, calls=0; };
struct ProfileData {
    std::array<ProfileSample,static_cast<std::size_t>(ProfileStage::Count)> samples{};
    ProfileSample& at(ProfileStage stage) { return samples[static_cast<std::size_t>(stage)]; }
};
class StageTimer {
    using Clock=std::chrono::steady_clock;
    ProfileSample* sample_;
    Clock::time_point start_{};
public:
    StageTimer(ProfileData* data,ProfileStage stage)
        : sample_(data?&data->at(stage):nullptr) {
        if(sample_) start_=Clock::now();
    }
    StageTimer(const StageTimer&)=delete;
    StageTimer& operator=(const StageTimer&)=delete;
    ~StageTimer() {
        if(sample_) {
            const auto elapsed=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start_).count();
            sample_->nanoseconds+=static_cast<std::uint64_t>(elapsed);
            ++sample_->calls;
        }
    }
};
} }
