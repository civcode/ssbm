#include "SparseStereoBM.h"

#include <future>
#include <vector>

namespace
{

bool sameDisparities(const std::vector<float>& expected, const std::vector<float>& actual)
{
	return expected == actual;
}

} // namespace

int main()
{
	const int width = 256;
	const int height = 160;
	cv::Mat left(height, width, CV_8UC1);
	cv::Mat right(height, width, CV_8UC1);
	unsigned seed = 12345;
	for(int y = 0; y < height; ++y)
	{
		for(int x = 0; x < width; ++x)
		{
			seed = seed * 1103515245u + 12345u;
			left.at<uchar>(y, x) = static_cast<uchar>((seed >> 16) & 0xff);
		}
	}
	right = left.clone();

	std::vector<cv::KeyPoint> keypoints;
	for(int y = 16; y < height - 16; y += 8)
		for(int x = 16; x < width - 16; x += 8)
			keypoints.emplace_back(static_cast<float>(x), static_cast<float>(y), 0.0f);

	mycv::SparseStereoBM matcher(15, 120, true);
	for(const int prefilter : {0, 1})
	{
		std::vector<float> expected;
		matcher(left, right, keypoints, expected, prefilter);

		for(int repetition = 0; repetition < 4; ++repetition)
		{
			std::vector<std::future<std::vector<float>>> futures;
			for(int task = 0; task < 4; ++task)
			{
				futures.emplace_back(std::async(std::launch::async, [&, prefilter]()
				{
					std::vector<float> result;
					matcher(left, right, keypoints, result, prefilter);
					return result;
				}));
			}
			for(auto& future : futures)
				if(!sameDisparities(expected, future.get()))
					return 1;
		}
	}

	std::vector<cv::KeyPoint> empty_keypoints;
	std::vector<float> empty_result(16, 1.0f);
	matcher(left, right, empty_keypoints, empty_result, 0);
	return empty_result.empty() ? 0 : 2;
}
