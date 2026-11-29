#include "../src/MatcherProfile.h"
#include <cassert>
#include <cstdio>
using namespace mycv::detail;
int main(){ProfileData p;for(int i=0;i<10000;++i){StageTimer t(&p,ProfileStage::ForwardSad);}for(int i=0;i<10000;++i){StageTimer t(nullptr,ProfileStage::ReverseSad);}assert(p.at(ProfileStage::ForwardSad).calls==10000);assert(p.at(ProfileStage::ReverseSad).calls==0);for(int i=0;i<100;++i){StageTimer t(&p,ProfileStage::Subpixel);}assert(p.at(ProfileStage::Subpixel).calls==100);p={};for(auto s:p.samples)assert(s.calls==0&&s.nanoseconds==0);puts("stage timer checks passed");}
