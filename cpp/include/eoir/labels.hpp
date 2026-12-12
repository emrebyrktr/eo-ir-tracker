#pragma once
#include <opencv2/core.hpp>
#include <algorithm>
#include <vector>

namespace eoir {

// Try the previous anchor first, then search above, below and beside the box.
inline cv::Rect placeLabel(cv::Rect box, cv::Size size, cv::Size frame,
                           const std::vector<cv::Rect>& occupied, int& anchor) {
    if (size.width > frame.width || size.height > frame.height) return {};
    const int left = box.x - size.width - 3, right = box.br().x + 3;
    const int above = box.y - size.height - 3, below = box.br().y + 3;
    auto candidate = [&](int slot) {
        const int shift = slot / 8 * (size.height + 3);
        const cv::Point positions[] = {
            {box.x, above - shift}, {box.br().x - size.width, above - shift},
            {box.x, below + shift}, {box.br().x - size.width, below + shift},
            {left - shift, box.y}, {right + shift, box.y},
            {left - shift, box.br().y - size.height}, {right + shift, box.br().y - size.height}
        };
        auto p = positions[slot % 8];
        p.x = std::clamp(p.x, 0, frame.width - size.width);
        p.y = std::clamp(p.y, 0, frame.height - size.height);
        return cv::Rect(p, size);
    };
    auto fits = [&](cv::Rect tag) {
        tag += cv::Size(4, 4);
        tag -= cv::Point(2, 2);
        return std::none_of(occupied.begin(), occupied.end(),
                            [&](const auto& r) { return !(r & tag).empty(); });
    };
    if (anchor < 8 && fits(candidate(anchor))) return candidate(anchor);
    for (int slot = 0; slot < 8 * 10; ++slot) {
        auto tag = candidate(slot);
        if (fits(tag)) {
            anchor = slot;
            return tag;
        }
    }
    return {};
}
}
