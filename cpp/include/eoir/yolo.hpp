#pragma once
#include <opencv2/core.hpp>
#include <vector>

namespace eoir {
constexpr int side = 640, anchors = 8400, classes = 5;
constexpr int inputSize = 3 * side * side, outputSize = (4 + classes) * anchors;

struct Detection {
    cv::Rect2f box;
    float score;
    int label;
    int id = 0;
};

struct Letterbox {
    cv::Size original;
    float scale;
    int left, top;
};

Letterbox prepare(const cv::Mat& frame, float* input);
std::vector<Detection> decode(const float* output, const Letterbox& transform);
float iou(const cv::Rect2f& a, const cv::Rect2f& b);
}
