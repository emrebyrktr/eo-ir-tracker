#include "eoir/crop.hpp"
#include <algorithm>

namespace eoir {
cv::Rect Crop::advance(const std::vector<Detection>& tracks) {
    cv::Point2f desired(size.width / 2.f, size.height / 2.f);
    const auto found = std::find_if(tracks.begin(), tracks.end(), [&](auto& t) { return t.id == selected; });
    if (found != tracks.end()) {
        const auto& b = found->box;
        desired = {b.x + b.width / 2, b.y + b.height / 2};
        missing = 0;
    } else if (++missing <= 10) desired = center;

    const int w = size.width / 2, h = size.height / 2;
    auto delta = desired - center;
    const double distance = cv::norm(delta);
    if (distance > 0) center += delta * std::min(.25, 12.0 / distance);
    center.x = std::clamp(center.x, w / 2.f, size.width - w / 2.f);
    center.y = std::clamp(center.y, h / 2.f, size.height - h / 2.f);
    const cv::Rect view(cvRound(center.x - w / 2.f), cvRound(center.y - h / 2.f), w, h);
    error.reset();
    if (found != tracks.end()) error = desired - cv::Point2f(view.x + w / 2.f, view.y + h / 2.f);
    return view;
}
}
