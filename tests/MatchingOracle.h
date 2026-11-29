#pragma once
// Independent, intentionally slow reference for approved matcher semantics.
// No SSBM headers, ISA intrinsics, shared production helpers or library calls.
#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>
#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <utility>
#include <vector>

namespace ssbm_oracle {
inline cv::Mat prefilter(const cv::Mat& a)
{
    cv::Mat result(a.rows,a.cols,CV_8UC1,cv::Scalar(31));
    for(int y=0;y+1<a.rows;y+=2) {
        const int rows[4]={y==0?1:y-1,y,y+1,y+2<a.rows?y+2:y};
        for(int x=1;x+1<a.cols;++x) {
            int g[4];
            for(int j=0;j<4;++j)
                g[j]=int(a.at<uchar>(rows[j],x+1))-int(a.at<uchar>(rows[j],x-1));
            result.at<uchar>(y,x)=static_cast<uchar>(std::clamp(g[0]+2*g[1]+g[2]+31,0,62));
            result.at<uchar>(y+1,x)=static_cast<uchar>(std::clamp(g[1]+2*g[2]+g[3]+31,0,62));
        }
    }
    return result;
}

inline std::vector<unsigned> costs(const cv::Mat& feature,const cv::Mat& ref,
                                   int y,int center,int start,int count,int ws)
{
    std::vector<unsigned> result(count);
    for(int d=0;d<count;++d)
        for(int dy=-ws/2;dy<=ws/2;++dy)
            for(int dx=-ws/2;dx<=ws/2;++dx)
                result[d]+=std::abs(int(feature.at<uchar>(y+dy,center+dx))-
                                    int(ref.at<uchar>(y+dy,start+d+dx)));
    return result;
}

// Enumerate each possible leftmost plateau representative, then sort
// candidates by cost/index; deliberately not the production streaming pair.
inline std::vector<std::pair<unsigned,int>> ranked(const std::vector<unsigned>& v)
{
    std::vector<std::pair<unsigned,int>> result;
    for(int i=0;i<int(v.size());++i) {
        if(i>0 && v[i-1]<=v[i]) continue;
        int end=i;
        while(end+1<int(v.size()) && v[end+1]==v[i]) ++end;
        if(i==0 && end+1==int(v.size())) continue;
        if(end+1<int(v.size()) && v[end+1]<=v[i]) continue;
        result.emplace_back(v[i],i);
    }
    std::sort(result.begin(),result.end());
    return result;
}

inline float refine(const cv::Mat& l,const cv::Mat& r,int y,int x,float disp)
{
    const int w=std::min(32,8*(std::min({x,y,l.cols-1-x,l.rows-1-y})/8));
    if(w<=0) return disp;
    const int left=x-w/2+1,right=left-static_cast<int>(disp);
    if(right<1 || right+w>=r.cols || y+w/2>=r.rows) return disp;
    std::array<unsigned,7> total{};
    auto avg=[](int a,int b){return (a+b+1)/2;};
    for(int j=y-w/2+1;j<=y+w/2;++j)
        for(int k=0;k<w;++k) {
            int a=r.at<uchar>(j,right+k-1), b=r.at<uchar>(j,right+k), c=r.at<uchar>(j,right+k+1);
            int m=avg(a,b),p=avg(b,c);
            const int v[7]={avg(a,m),m,avg(b,m),avg(b,p),p,avg(c,p),b};
            for(int s=0;s<7;++s) total[s]+=std::abs(int(l.at<uchar>(j,left+k))-v[s]);
        }
    const unsigned best=*std::min_element(total.begin(),total.end());
    // Original integer candidate wins a tie, then lowest fractional slot.
    const int slot=total[6]==best?6:int(std::find(total.begin(),total.end(),best)-total.begin());
    const float correction[7]={.75f,.5f,.25f,-.25f,-.5f,-.75f,0.f};
    return disp+correction[slot];
}

struct Counts { unsigned searched=0, noMinimum=0, reverse=0, rejectedReverse=0; };
inline std::vector<float> match(const cv::Mat& l,const cv::Mat& r,
                    const std::vector<cv::KeyPoint>& points,int ws,int ndisp,
                    bool sub,Counts* counts=nullptr)
{
    std::vector<float> output(points.size(),FLT_MAX);
    const int h=ws/2;
    for(size_t k=0;k<points.size();++k) {
        const auto p=points[k].pt;
        if(!std::isfinite(p.x)||!std::isfinite(p.y)||p.x<h||p.y<h||
           double(p.x)>=std::min(l.cols,r.cols)-h||
           double(p.y)>=std::min(l.rows,r.rows)-h) continue;
        const int x=int(p.x),y=int(p.y);
        const int start=std::max(h,x-ndisp+1),count=x-start+1;
        if(counts) ++counts->searched;
        auto forward=ranked(costs(l,r,y,x,start,count,ws));
        if(forward.empty()) {if(counts) ++counts->noMinimum; continue;}
        const int center=start+forward[0].second;
        // Compare 100*second < 115*best for positive costs; equal zeros
        // also trigger the reverse check. No competitor means no check.
        const bool reverse=forward.size()>1 &&
            (forward[0].first==0 ? forward[1].first==0 :
             100ull*forward[1].first < 115ull*forward[0].first);
        if(reverse) {
            if(counts) ++counts->reverse;
            auto back=ranked(costs(r,l,y,center,start,count,ws));
            if(back.empty() || back[0].second!=count-1) {
                if(counts) ++counts->rejectedReverse;
                continue;
            }
        }
        float d=float(x-center);
        if(sub) d=refine(l,r,y,x,d);
        output[k]=-d;
    }
    return output;
}
}
