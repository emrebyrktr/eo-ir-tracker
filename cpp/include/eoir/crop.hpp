#pragma once
#include "eoir/yolo.hpp"
#include <optional>

namespace eoir {
// Offline 2x digital crop. The detector always sees the original frame.
class Crop {
    cv::Size size;
    cv::Point2f center;
    int selected;
    int missing = 0;
public:
    Crop(cv::Size size, int id) : size(size), center(size.width / 2.f, size.height / 2.f), selected(id) {}
    cv::Rect advance(const std::vector<Detection>& tracks);
    std::optional<cv::Point2f> error;
};
}
