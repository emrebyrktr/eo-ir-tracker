#include "eoir/bytetrack.hpp"
#include <algorithm>
#include <limits>

namespace eoir {
namespace {
double square(double x) { return x * x; }

std::array<double, 4> xyah(const cv::Rect2f& b) {
    return {b.x + b.width / 2, b.y + b.height / 2, b.width / b.height, b.height};
}

// Rectangular Hungarian assignment. One dummy column per track lets it stay unmatched.
std::vector<int> assign(const std::vector<std::vector<double>>& cost, double limit) {
    const int rows = int(cost.size()), cols = int(cost.front().size()), n = cols + rows;
    std::vector<double> u(rows + 1), v(n + 1);
    std::vector<int> owner(n + 1), prev(n + 1), result(rows, -1);
    for (int i = 1; i <= rows; ++i) {
        owner[0] = i;
        int col = 0;
        std::vector<double> dist(n + 1, std::numeric_limits<double>::infinity());
        std::vector<bool> used(n + 1);
        do {
            used[col] = true;
            const int row = owner[col];
            double delta = std::numeric_limits<double>::infinity();
            int next = 0;
            for (int j = 1; j <= n; ++j) {
                if (used[j]) continue;
                const double price = j <= cols ? cost[row - 1][j - 1] : limit;
                const double d = price - u[row] - v[j];
                if (d < dist[j]) { dist[j] = d; prev[j] = col; }
                if (dist[j] < delta) { delta = dist[j]; next = j; }
            }
            for (int j = 0; j <= n; ++j) {
                if (used[j]) { u[owner[j]] += delta; v[j] -= delta; }
                else dist[j] -= delta;
            }
            col = next;
        } while (owner[col]);
        while (col) {
            owner[col] = owner[prev[col]];
            col = prev[col];
        }
    }
    for (int j = 1; j <= cols; ++j)
        if (owner[j]) result[owner[j] - 1] = j - 1;
    return result;
}
}

void ByteTrack::Axis::predict(double motion, double drift) {
    pos += vel;
    pp += 2 * pv + vv + square(motion);
    pv += vv;
    vv += square(drift);
}

void ByteTrack::Axis::correct(double observation, double noise) {
    const double residual = observation - pos, variance = pp + square(noise);
    const double kp = pp / variance, kv = pv / variance;
    pos += kp * residual;
    vel += kv * residual;
    vv -= kv * pv;
    pv -= kp * pv;
    pp -= kp * pp;
}

ByteTrack::Track::Track(Detection detection, int id, int frame)
    : det(detection), first(frame), last(frame), confirmed(frame == 1) {
    det.id = id;
    const auto z = xyah(det.box);
    for (int i = 0; i < 4; ++i)
        axes[i] = {z[i], 0, square(i == 2 ? .01 : z[3] / 10), 0, square(i == 2 ? 1e-5 : z[3] / 16)};
}

void ByteTrack::Track::predict(bool lost) {
    const double h = axes[3].pos;
    if (lost) axes[3].vel = 0;
    for (int i = 0; i < 4; ++i)
        axes[i].predict(i == 2 ? .01 : h / 20, i == 2 ? 1e-5 : h / 160);
    updateBox();
}

void ByteTrack::Track::correct(const Detection& detection, int frame) {
    const auto z = xyah(detection.box);
    const double h = axes[3].pos;
    for (int i = 0; i < 4; ++i) axes[i].correct(z[i], i == 2 ? .1 : h / 20);
    updateBox();
    last = frame;
    confirmed = true;
    det.score = detection.score;
    det.label = detection.label;
}

void ByteTrack::Track::updateBox() {
    const double h = axes[3].pos, w = axes[2].pos * h;
    det.box = cv::Rect2d(axes[0].pos - w / 2, axes[1].pos - h / 2, w, h);
}

void ByteTrack::match(const std::vector<int>& pool, std::vector<Detection>& boxes, double limit, bool fuse) {
    if (pool.empty() || boxes.empty()) return;
    std::vector<std::vector<double>> cost(pool.size(), std::vector<double>(boxes.size()));
    for (size_t i = 0; i < pool.size(); ++i)
        for (size_t j = 0; j < boxes.size(); ++j) {
            const double overlap = iou(tracks[pool[i]].det.box, boxes[j].box);
            cost[i][j] = 1 - overlap * (fuse ? boxes[j].score : 1);
        }
    auto matches = assign(cost, limit);
    for (size_t i = 0; i < pool.size(); ++i) {
        if (matches[i] < 0) continue;
        auto& detection = boxes[matches[i]];
        tracks[pool[i]].correct(detection, frame);
        detection.score = 0;
    }
    boxes.erase(std::remove_if(boxes.begin(), boxes.end(), [](auto& b) { return b.score == 0; }), boxes.end());
}

std::vector<Detection> ByteTrack::update(const std::vector<Detection>& detections) {
    ++frame;
    std::vector<Detection> high, low, visible;
    for (auto& det : detections)
        if (det.score > .1f && det.box.width > 0 && det.box.height > 0)
            (det.score >= .25f ? high : low).push_back(det);

    std::vector<int> pool, pending, active;
    for (int i = 0; i < int(tracks.size()); ++i) {
        auto& track = tracks[i];
        if (!track.confirmed) pending.push_back(i);
        else {
            track.predict(track.last < frame - 1);
            pool.push_back(i);
        }
    }
    match(pool, high, .8, true);
    for (int i : pool)
        if (tracks[i].last == frame - 1) active.push_back(i);
    match(active, low, .5, false);
    match(pending, high, .7, true);
    for (auto& det : high) tracks.emplace_back(det, nextId++, frame);

    auto expired = [&](auto& t) { return frame - t.last > 30 || (!t.confirmed && t.last != frame); };
    tracks.erase(std::remove_if(tracks.begin(), tracks.end(), expired), tracks.end());

    // Remove the shorter history when an active and a lost track describe the same box.
    for (auto& a : tracks) if (a.last == frame)
        for (auto& b : tracks) if (b.last != frame && iou(a.det.box, b.det.box) > .85f)
            (a.last - a.first > b.last - b.first ? b : a).det.id = 0;
    auto duplicate = [](auto& t) { return t.det.id == 0; };
    tracks.erase(std::remove_if(tracks.begin(), tracks.end(), duplicate), tracks.end());
    for (auto& t : tracks)
        if (t.last == frame && t.confirmed) visible.push_back(t.det);
    return visible;
}
}
