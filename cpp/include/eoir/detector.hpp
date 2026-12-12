#pragma once
#include "eoir/yolo.hpp"
#include <filesystem>
#include <memory>

namespace eoir {
struct Timing {
    double read = 0, prepare = 0, inference = 0, nms = 0, tracking = 0, total = 0;
    float upload = 0, gpu = 0, download = 0;
};

class Detector {
    struct Runtime;
    std::unique_ptr<Runtime> rt;
public:
    explicit Detector(const std::filesystem::path& path);
    ~Detector();
    std::vector<Detection> run(const cv::Mat& frame, Timing& timing);
};
}
