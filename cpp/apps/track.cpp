#include "eoir/bytetrack.hpp"
#include "eoir/crop.hpp"
#include "eoir/detector.hpp"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include <cuda_runtime_api.h>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>

namespace fs = std::filesystem;
using namespace eoir;
using Clock = std::chrono::steady_clock;

namespace {
int frameId(const fs::path& path) {
    auto stem = path.stem().string();
    return std::stoi(stem.substr(stem.rfind('_') + 1));
}

struct Source {
    std::vector<fs::path> images;
    cv::VideoCapture video;
    double fps = 0;
    int id = 0;
    size_t index = 0;

    explicit Source(const fs::path& path) {
        if (fs::is_directory(path)) {
            for (auto& file : fs::directory_iterator(path / "images")) {
                auto ext = file.path().extension();
                if (ext == ".jpg" || ext == ".png") images.push_back(file.path());
            }
            if (images.empty()) throw std::runtime_error("Empty sequence");
            std::sort(images.begin(), images.end(), [](auto& a, auto& b) { return frameId(a) < frameId(b); });
            std::ifstream ini(path / "seqinfo.ini");
            for (std::string line; std::getline(ini, line);)
                if (line.find("frameRate") == 0) fps = std::stod(line.substr(line.find('=') + 1));
        } else {
            if (!video.open(path.string())) throw std::runtime_error("Cannot open input video");
            fps = video.get(cv::CAP_PROP_FPS);
        }
    }

    bool read(cv::Mat& frame) {
        if (video.isOpened()) { ++id; return video.read(frame); }
        if (index == images.size()) return false;
        const auto& path = images[index++];
        id = frameId(path);
        frame = cv::imread(path.string());
        if (frame.empty()) throw std::runtime_error("Cannot decode " + path.string());
        return true;
    }
};

void draw(cv::Mat& frame, const Detection& d) {
    static const char* labels[] = {"person", "bicycle", "car", "ship", "animal"};
    const cv::Scalar color(70, 220, 250);
    const auto name = std::string(labels[d.label]) + " #" + std::to_string(d.id);
    cv::rectangle(frame, d.box, color, 2);
    const int x = std::clamp(int(d.box.x), 0, std::max(0, frame.cols - 120));
    const int y = std::max(18, int(d.box.y));
    cv::rectangle(frame, {x, y - 18, 116, 18}, cv::Scalar::all(24), -1);
    cv::putText(frame, name, {x + 3, y - 4}, cv::FONT_HERSHEY_SIMPLEX, .45, color, 1, cv::LINE_AA);
}
}

int main(int argc, char** argv) try {
    if (argc < 4 || argc > 5) {
        std::cerr << "thermal_tracker ENGINE SEQUENCE_OR_VIDEO OUTPUT_DIR [video|ID]\n";
        return 2;
    }
    const fs::path source = argv[2], dir = argv[3];
    const auto name = source.stem().string();
    const bool render = argc == 5;
    const int selected = render && std::string(argv[4]) != "video" ? std::stoi(argv[4]) : 0;
    Source input(source);
    Detector detector(argv[1]);
    ByteTrack tracker;
    cv::VideoWriter video;
    std::optional<Crop> crop;
    fs::create_directories(dir);
    std::ofstream csv(dir / (name + ".csv")), times(dir / (name + "_times.csv")), errors;
    csv.exceptions(std::ios::badbit | std::ios::failbit);
    times.exceptions(std::ios::badbit | std::ios::failbit);
    csv << "frame,id,x,y,w,h,score,class\n" << std::setprecision(9);
    times << "frame,read_ms,prepare_ms,inference_ms,nms_ms,tracking_ms,total_ms,upload_ms,gpu_ms,download_ms,device_used_mib\n";
    if (selected) {
        errors.open(dir / (name + "_crop.csv"));
        errors.exceptions(std::ios::badbit | std::ios::failbit);
        errors << "frame,visible,error_x,error_y\n";
    }
    cv::Mat frame;
    const bool monitored = std::getenv("EOIR_MONITOR") != nullptr;
    int count = 0;
    while (true) {
        if (monitored && fs::exists(dir / ".stop")) return 3;
        Timing t;
        const auto start = Clock::now();
        if (!input.read(frame)) break;
        const auto read = Clock::now();
        const auto detections = detector.run(frame, t);
        const auto detected = Clock::now();
        auto tracks = tracker.update(detections);
        const auto end = Clock::now();
        using Ms = std::chrono::duration<double, std::milli>;
        t.read = Ms(read - start).count();
        t.tracking = Ms(end - detected).count();
        t.total = Ms(end - start).count();
        size_t available, total;
        if (cudaMemGetInfo(&available, &total) != cudaSuccess) throw std::runtime_error("cudaMemGetInfo");
        times << input.id << ',' << t.read << ',' << t.prepare << ',' << t.inference << ',' << t.nms << ','
              << t.tracking << ',' << t.total << ',' << t.upload << ',' << t.gpu << ',' << t.download << ','
              << (total - available) / 1048576.0 << '\n';
        ++count;
        // Only the API consumes this stream. Keep I/O outside the benchmark timer.
        if (monitored)
            std::cout << count << ' ' << t.total << ' ' << t.gpu << ' ' << tracks.size() << std::endl;
        for (auto& d : tracks) {
            d.box &= cv::Rect2f(0, 0, float(frame.cols), float(frame.rows));
            csv << input.id << ',' << d.id << ',' << d.box.x << ',' << d.box.y << ',' << d.box.width
                << ',' << d.box.height << ',' << d.score << ',' << d.label << '\n';
            if (render) draw(frame, d);
        }
        if (!render) continue;
        if (!video.isOpened()) {
            auto size = frame.size();
            if (selected) { crop.emplace(size, selected); size.width *= 2; }
            if (input.fps <= 0 || !video.open((dir / (name + ".mp4")).string(),
                cv::VideoWriter::fourcc('m','p','4','v'), input.fps, size))
                throw std::runtime_error("Cannot create MP4, check FPS and OpenCV FFmpeg DLL");
        }
        if (crop) {
            const auto view = crop->advance(tracks);
            cv::Mat zoom;
            cv::resize(frame(view), zoom, frame.size());
            cv::rectangle(frame, view, {218, 164, 36}, 2);
            cv::hconcat(frame, zoom, frame);
            errors << input.id << ',';
            if (crop->error) errors << "1," << crop->error->x << ',' << crop->error->y;
            else errors << "0,,";
            errors << '\n';
        }
        video.write(frame);
    }
    if (!count) throw std::runtime_error("Input has no frames");
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
