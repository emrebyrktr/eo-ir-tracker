#pragma once
#include "eoir/yolo.hpp"
#include <array>

namespace eoir {
class ByteTrack {
    // With diagonal noise the XYAH filter separates into four 2x2 systems.
    struct Axis {
        double pos, vel, pp, pv, vv;
        void predict(double motion, double drift);
        void correct(double observation, double noise);
    };
    struct Track {
        Detection det;
        int first, last;
        bool confirmed;
        std::array<Axis, 4> axes;
        Track(Detection detection, int id, int frame);
        void predict(bool lost);
        void correct(const Detection& detection, int frame);
        void updateBox();
    };
    int frame = 0, nextId = 1;
    std::vector<Track> tracks;
    void match(const std::vector<int>& pool, std::vector<Detection>& boxes, double limit, bool fuse);
public:
    std::vector<Detection> update(const std::vector<Detection>& detections);
};
}
