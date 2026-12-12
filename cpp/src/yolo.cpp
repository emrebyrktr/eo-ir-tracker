#include "eoir/yolo.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>

namespace eoir {
Letterbox prepare(const cv::Mat& frame, float* input) {
    CV_Assert(frame.type() == CV_8UC3);
    const float scale = float(side) / std::max(frame.cols, frame.rows);
    const cv::Size size(cvRound(frame.cols * scale), cvRound(frame.rows * scale));
    const int left = (side - size.width) / 2, top = (side - size.height) / 2;
    cv::Mat resized, padded;
    if (frame.size() == size) resized = frame;
    else cv::resize(frame, resized, size);
    cv::copyMakeBorder(resized, padded, top, side - top - size.height, left,
                       side - left - size.width, cv::BORDER_CONSTANT, cv::Scalar::all(114));
    // Input is BGR, the engine expects planar RGB normalized to [0, 1].
    for (int y = 0; y < side; ++y) {
        const auto* row = padded.ptr<cv::Vec3b>(y);
        for (int x = 0; x < side; ++x)
            for (int c = 0; c < 3; ++c)
                input[c * side * side + y * side + x] = row[x][2 - c] * (1.f / 255.f);
    }
    return {frame.size(), scale, left, top};
}

float iou(const cv::Rect2f& a, const cv::Rect2f& b) {
    const float overlap = (a & b).area();
    return overlap > 0 ? overlap / (a.area() + b.area() - overlap) : 0;
}

std::vector<Detection> decode(const float* output, const Letterbox& t) {
    std::vector<Detection> candidates, selected;
    for (int i = 0; i < anchors; ++i) {
        auto value = [&](int row) { return output[row * anchors + i]; };
        int label = 0;
        for (int c = 1; c < classes; ++c)
            if (value(4 + c) > value(4 + label)) label = c;
        const float score = value(4 + label);
        if (score <= .1f) continue;
        const float w = value(2), h = value(3);
        candidates.push_back({{value(0) - w / 2, value(1) - h / 2, w, h}, score, label});
    }
    std::stable_sort(candidates.begin(), candidates.end(),
                     [](auto& a, auto& b) { return a.score > b.score; });
    for (const auto& det : candidates) {
        const bool suppressed = std::any_of(selected.begin(), selected.end(), [&](const auto& prev) {
            return prev.label == det.label && iou(prev.box, det.box) > .7f;
        });
        if (!suppressed) selected.push_back(det);
        if (selected.size() == 300) break;
    }
    for (auto& det : selected) {
        auto& b = det.box;
        b = cv::Rect2f((b.x - t.left) / t.scale, (b.y - t.top) / t.scale,
                       b.width / t.scale, b.height / t.scale) &
            cv::Rect2f(0, 0, float(t.original.width), float(t.original.height));
    }
    return selected;
}
}
