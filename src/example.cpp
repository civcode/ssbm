#include <opencv2/opencv.hpp>                                                                                                                                                   
#include "SparseStereoBM.h"                                                                                                                                                     
                                                                                                                                                                                
int main()                                                                                                                                                                      
{                                                                                                                                                                               
    cv::Mat left  = cv::imread("left.png",  cv::IMREAD_GRAYSCALE);                                                                                                              
    cv::Mat right = cv::imread("right.png", cv::IMREAD_GRAYSCALE);                                                                                                              
    if (left.empty() || right.empty())                                                                                                                                          
        return 1;                                                                                                                                                               
                                                                                                                                                                                
    std::vector<cv::KeyPoint> kpts;                                                                                                                                             
    kpts.emplace_back(cv::Point2f(100.0f, 80.0f), 1.0f);                                                                                                                        
    kpts.emplace_back(cv::Point2f(150.0f, 120.0f), 1.0f);                                                                                                                       
                                                                                                                                                                                
    mycv::SparseStereoBM bm(/*SADWindowSize=*/15, /*nDisparities=*/32, /*subPixelDisparity=*/true);                                                                             
                                                                                                                                                                                
    std::vector<float> disparity;                                                                                                                                               
    bm(left, right, kpts, disparity, /*prefilter=*/1);                                                                                                                          
     
    for (size_t i = 0; i < disparity.size(); ++i)                                                                                                                               
        std::cout << "kp " << i << " disparity = " << disparity[i] << "\n";                                                                                                     
                                                                                                                                                                                
}