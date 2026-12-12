#include "eoir/detector.hpp"
#include <NvInferRuntime.h>
#include <cuda_runtime_api.h>
#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace eoir {
namespace {
using namespace nvinfer1;
using Clock = std::chrono::steady_clock;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

class Logger : public ILogger {
    void log(Severity level, const char* message) noexcept override {
        if (level <= Severity::kWARNING) std::cerr << message << '\n';
    }
};

struct Buffer {
    void *host = nullptr, *device = nullptr;
    size_t bytes;
    explicit Buffer(size_t count) : bytes(count * sizeof(float)) {}
    void allocate() {
        check(cudaMallocHost(&host, bytes));
        check(cudaMalloc(&device, bytes));
    }
    ~Buffer() {
        if (device) cudaFree(device);
        if (host) cudaFreeHost(host);
    }
};

bool matches(ICudaEngine& engine, const char* name, TensorIOMode mode, std::initializer_list<int> shape) {
    auto dims = engine.getTensorShape(name);
    return engine.getTensorIOMode(name) == mode &&
           engine.getTensorDataType(name) == DataType::kFLOAT &&
           engine.getTensorFormat(name) == TensorFormat::kLINEAR &&
           dims.nbDims == static_cast<int>(shape.size()) &&
           std::equal(shape.begin(), shape.end(), dims.d);
}
}

struct Detector::Runtime {
    Logger logger;
    std::unique_ptr<IRuntime> runtime{createInferRuntime(logger)};
    std::unique_ptr<ICudaEngine> engine;
    std::unique_ptr<IExecutionContext> context;
    Buffer input{inputSize}, output{outputSize};
    cudaStream_t stream{};
    cudaEvent_t events[4]{};
    ~Runtime() {
        if (stream) cudaStreamSynchronize(stream);
        for (auto event : events) if (event) cudaEventDestroy(event);
        if (stream) cudaStreamDestroy(stream);
    }
};

Detector::Detector(const std::filesystem::path& path) : rt(std::make_unique<Runtime>()) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file || file.tellg() <= 0) throw std::runtime_error("Cannot read " + path.string());
    std::vector<char> data(static_cast<size_t>(file.tellg()));
    file.seekg(0);
    if (!file.read(data.data(), data.size()) || !rt->runtime) throw std::runtime_error("TensorRT load failed");
    rt->engine.reset(rt->runtime->deserializeCudaEngine(data.data(), data.size()));
    if (!rt->engine || rt->engine->getNbIOTensors() != 2 ||
        !matches(*rt->engine, "images", TensorIOMode::kINPUT, {1, 3, side, side}) ||
        !matches(*rt->engine, "output0", TensorIOMode::kOUTPUT, {1, 4 + classes, anchors}))
        throw std::runtime_error("Expected raw YOLO engine: FP32 [1,3,640,640] -> [1,9,8400]");
    rt->context.reset(rt->engine->createExecutionContext());
    rt->input.allocate();
    rt->output.allocate();
    check(cudaStreamCreate(&rt->stream));
    for (auto& event : rt->events) check(cudaEventCreate(&event));
    if (!rt->context || !rt->context->setTensorAddress("images", rt->input.device) ||
        !rt->context->setTensorAddress("output0", rt->output.device))
        throw std::runtime_error("Cannot bind engine buffers");
}

Detector::~Detector() = default;

std::vector<Detection> Detector::run(const cv::Mat& frame, Timing& t) {
    auto& r = *rt;
    const auto start = Clock::now();
    const auto transform = prepare(frame, static_cast<float*>(r.input.host));
    const auto ready = Clock::now();
    auto stamp = [&](int i) { check(cudaEventRecord(r.events[i], r.stream)); };
    stamp(0);
    check(cudaMemcpyAsync(r.input.device, r.input.host, r.input.bytes, cudaMemcpyHostToDevice, r.stream));
    stamp(1);
    if (!r.context->enqueueV3(r.stream)) throw std::runtime_error("TensorRT inference failed");
    stamp(2);
    check(cudaMemcpyAsync(r.output.host, r.output.device, r.output.bytes, cudaMemcpyDeviceToHost, r.stream));
    stamp(3);
    check(cudaStreamSynchronize(r.stream));
    const auto done = Clock::now();
    auto result = decode(static_cast<const float*>(r.output.host), transform);
    using Ms = std::chrono::duration<double, std::milli>;
    t.prepare = Ms(ready - start).count();
    t.inference = Ms(done - ready).count();
    t.nms = Ms(Clock::now() - done).count();
    check(cudaEventElapsedTime(&t.upload, r.events[0], r.events[1]));
    check(cudaEventElapsedTime(&t.gpu, r.events[1], r.events[2]));
    check(cudaEventElapsedTime(&t.download, r.events[2], r.events[3]));
    return result;
}
}
