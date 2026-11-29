// Independent expected-output generator for milestone D.
// Uses the same deterministic scenes, not production implementation.
// Usage: sad31_oracle [31|17|15] [sub]
//        sad31_oracle stereo [x|sub] [pre]
#include <opencv2/opencv.hpp>
#include "MatchingOracle.h"
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static void run(const cv::Mat& left,const cv::Mat& right,int ws,bool sub,
                const std::vector<cv::KeyPoint>& kpts,bool stereo,bool pre)
{
    const auto l=pre?ssbm_oracle::prefilter(left):left;
    const auto r=pre?ssbm_oracle::prefilter(right):right;
    const auto disp=ssbm_oracle::match(l,r,kpts,ws,120,sub);
    if(stereo) std::printf("mode: subpixel=%d prefilter=%d npts=%zu\n",sub?1:0,pre?1:0,kpts.size());
    else std::printf("mode: sadws=%d subpixel=%d npts=%zu\n",ws,sub?1:0,kpts.size());
    for(size_t i=0;i<disp.size();++i) std::printf("%zu %.6f\n",i,disp[i]);
    if(stereo) {
        for(size_t i=0;i<disp.size();++i)
            std::printf("M %.6f %.6f\n",disp[i]<0?kpts[i].pt.x+disp[i]:-1.f,disp[i]<0?kpts[i].pt.y:-1.f);
        std::vector<cv::Point3f> input, output;
        for(size_t i=0;i<disp.size();++i) input.emplace_back(kpts[i].pt.x,kpts[i].pt.y,-disp[i]);
        cv::perspectiveTransform(input,output,cv::Mat::eye(4,4,CV_32F));
        for(const auto& pt:output) std::printf("P %.6f %.6f %.6f\n",pt.x,pt.y,pt.z);
    }
}

int main(int argc, char** argv)
{
	const int W = 320, H = 240;
	const bool stereo=argc>1 && std::string(argv[1])=="stereo";
	int SADWS = stereo?15:31;
	if (argc > 1 && !stereo) {
		SADWS = std::atoi(argv[1]);
		if (SADWS <= 0) SADWS = 31;
	}
	const bool subpixel = (argc > 2 && std::string(argv[2]) == "sub");
	const bool pre=stereo && argc>3 && std::string(argv[3])=="pre";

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

	run(left,right,SADWS,subpixel,kpts,stereo,pre);
	return 0;
}
