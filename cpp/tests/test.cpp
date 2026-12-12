#include "eoir/bytetrack.hpp"
#include "eoir/crop.hpp"
#include "eoir/labels.hpp"
#include <stdexcept>
#include <iostream>

using namespace eoir;

void expect(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

int main() try {
    std::vector<float> input(inputSize), output(outputSize);
    cv::Mat frame(480, 640, CV_8UC3, cv::Scalar(0, 128, 255));
    auto transform = prepare(frame, input.data());
    expect(transform.top == 80 && std::abs(input[0] - 114.f / 255) < 1e-7f, "letterbox");
    expect(input[80 * side] == 1 && input[2 * side * side + 80 * side] == 0, "RGB planes");
    for (int i = 0; i < 3; ++i) {
        output[i] = 120;
        output[anchors + i] = 180;
        output[2 * anchors + i] = 40;
        output[3 * anchors + i] = 60;
        output[(i == 2 ? 5 : 4) * anchors + i] = .9f - i * .1f;
    }
    auto boxes = decode(output.data(), transform);
    expect(boxes.size() == 2 && boxes[1].label == 1, "class-aware NMS");
    auto a = boxes[0];
    expect(a.box == cv::Rect2f(100, 70, 40, 60), "padding inversion");
    auto low = a;
    low.score = .2f;
    ByteTrack tracker;
    expect(tracker.update({a}).at(0).id == 1, "first frame");
    expect(tracker.update({low}).at(0).id == 1, "low score association");
    expect(tracker.update({}).empty() && tracker.update({a}).at(0).id == 1, "reactivation");
    for (int i = 0; i < 31; ++i) tracker.update({});
    expect(tracker.update({a}).empty() && tracker.update({a}).at(0).id == 2, "expiry and confirmation");
    ByteTrack fresh;
    expect(fresh.update({low}).empty() && fresh.update({a}).empty(), "low score cannot start a track");
    auto b = a;
    b.box.x += 200;
    ByteTrack pair;
    pair.update({a, b});
    auto reordered = pair.update({b, a});
    expect(reordered.size() == 2 && reordered[0].id == 1 && reordered[0].box.x < 200, "box order");
    const cv::Rect box(8, 2, 35, 48);
    std::vector<cv::Rect> occupied{box};
    for (int i = 0; i < 4; ++i) {
        int anchor = 0;
        auto tag = placeLabel(box, {80, 19}, frame.size(), occupied, anchor);
        expect(!tag.empty() && (tag & cv::Rect(cv::Point(), frame.size())) == tag, "label inside frame");
        for (auto r : occupied) expect((tag & r).empty(), "label overlap");
        occupied.push_back(tag);
    }
    int anchor = 0;
    cv::Rect edge(120, 60, 170, 148);
    auto tag = placeLabel(edge, {80, 19}, {320, 208}, {edge, {0, 0, 320, 60}, {32, 60, 88, 20}}, anchor);
    expect(!tag.empty() && tag.br().x <= edge.x, "side placement near bottom edge");
    expect(placeLabel(edge, {80, 19}, {64, 48}, {}, anchor).empty(), "label too wide");
    Crop crop(frame.size(), 1);
    a.id = 1;
    auto first = crop.advance({a});
    expect(first.x < 160 && crop.error.has_value(), "digital pan");
    expect(crop.advance({}) == first && !crop.error, "hold when absent");
    for (int i = 0; i < 60; ++i) crop.advance({a});
    expect(crop.advance({a}).x == 0, "edge clipping");
    for (int i = 0; i < 60; ++i) crop.advance({});
    expect(crop.advance({}).x == 160, "return to center");
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
