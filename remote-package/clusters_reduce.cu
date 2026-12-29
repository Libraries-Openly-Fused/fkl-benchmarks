// Do thread block clusters make FKL's ReduceDPP faster? The fkl row of E20 (fkl-benchmarks, opencv-cuda/reductions/e20_reductions.cu) with and without clusters, started by clusters.sh.
//   clusters_reduce check          every row once on two frames, for every N, against the host. No time. clusters.sh runs it with clusters_launches.cpp, which writes what the driver launched
//   clusters_reduce run <start>    the same checks, then the times: every row in turn with the row reduce, 20 repetitions of one call each, after at least 500 ms of the same calls. The order of the
//                                  pairs and the direction of N change with the start (0, 1, 2 ...). Without E16_GPU_TIME the whole call (fklb::timePair, two CUDA events around a call); with it
//                                  the GPU time of a call (common/gpu_time.cpp)
// The work is E20's: of each of N crops of 280 x 280 of one 3840 x 2160 frame of three bytes per pixel, resized to 224 x 224 (bilinear, ASYMMETRIC), the minimum, the maximum, the sum, the number of pixels
// that are not zero and the sum of the squares, per channel. One call of the library and one kernel for the N crops. The frame, the table of the crops, the five reductions, the probe and the references of
// the checks are copied from E20, and every call builds its N crop views from the table, as there. common/ is fkl-benchmarks' own folder.
// The rows. The library is not changed: a row is another policy, the second template parameter of ReduceDPP, or a launch configuration
//   reduce             ReduceDPP<> with its workspace, as printed in the paper. No clusters
//   clusters_2, _4, _8 the blocks in clusters of 2, 4 or 8. The first block of a cluster takes the values of the others from their shared memory, and the clusters of a crop meet in the workspace. A block has
//                      at most 3,136 elements in place of 4,096: 16 blocks per crop where the library's rule has its fewest, so whole clusters. With 4,096 it would be 13, and up to 3 empty blocks in the last cluster
//   blocks_3136        the control of these three: the same blocks without clusters
//   cluster_per_crop   one cluster of 8 blocks reduces a crop, 6,272 elements per block. No workspace: nothing goes through device memory before the result
//   blocks_8           its control: the same 8 blocks per crop without clusters, with a workspace
// A program with clusters asks the driver in every call how large a cluster can be (the library does): this time of the CPU is in the whole call and not in the GPU time.
#include <common/cuda_timing.h>
#include <common/gpu_time.h>
#include <common/resize_reference.h>
#include <common/status_check.h>

#include <fused_kernel/fused_kernel.h>
#include <fused_kernel/algorithms/basic_ops/arithmetic.h>
#include <fused_kernel/algorithms/basic_ops/cast.h>
#include <fused_kernel/algorithms/basic_ops/logical.h>
#include <fused_kernel/algorithms/basic_ops/memory_operations.h>
#include <fused_kernel/algorithms/image_processing/resize.h>
#include <fused_kernel/core/data/ptr_nd.h>
#include <fused_kernel/core/data/rect.h>
#include <fused_kernel/core/execution_model/reduce_dpp.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace clusters_reduce {
[[maybe_unused]] constexpr int SRC_W = 3840, SRC_H = 2160, CROP_W = 280, CROP_H = 280, OUT_W = 224, OUT_H = 224, OUT_ELEMENTS = OUT_W * OUT_H, MAX_CROPS = 150, STATISTICS = 5;

struct Detection { int x, y; };   // the top-left corner of a crop

// What the library makes of a row for N crops, on this GPU
struct Plan {
    unsigned long long blockElements = 0;
    unsigned int blocks = 0, clusterBlocks = 0, clusters = 0;   // blocks of a crop, blocks of a cluster (1: no clusters), clusters of a crop
    int blocksAtATime = 0;                                      // of this kernel on the whole GPU, launched without clusters
    size_t workspaceBytes = 0;
};
struct Row {
    std::string name;
    std::function<void()> call;
    std::function<Plan()> plan;
};
struct Fkl {
    fk::Stream_<fk::ParArch::GPU_NVIDIA>& stream;
    fk::Ptr2D<uchar3>& frame;
    fk::Tensor<double3>& ofReduce;   // the results of the row reduce
    fk::Tensor<double3>& ofRow;      // the results of the other row of a pair
    fk::Ptr1D<uchar>& workspace;
};

// The seven rows for N crops. N is known when the program is compiled (the batched read of FKL), so there are 96 kernels: they are compiled in four files side by side (CLUSTERS_GROUP 1 to 4)
void rowsOfGroup1(int n, Fkl& fkl, const std::vector<Detection>& detections, std::vector<Row>& rows);
void rowsOfGroup2(int n, Fkl& fkl, const std::vector<Detection>& detections, std::vector<Row>& rows);
void rowsOfGroup3(int n, Fkl& fkl, const std::vector<Detection>& detections, std::vector<Row>& rows);
void rowsOfGroup4(int n, Fkl& fkl, const std::vector<Detection>& detections, std::vector<Row>& rows);
}  // namespace clusters_reduce

#if CLUSTERS_GROUP > 0
namespace clusters_reduce {

template <unsigned int BLOCKS>
struct InClusters : fk::ReduceDPPPolicy {
    static constexpr fk::ReduceDPPClusters CLUSTERS = fk::ReduceDPPClusters::ALWAYS;
    static constexpr uint CLUSTER_BLOCKS = BLOCKS;
    static constexpr uint LARGE_BLOCK_ELEMENTS = 3136;
};
struct Blocks3136 : fk::ReduceDPPPolicy {
    static constexpr fk::ReduceDPPClusters CLUSTERS = fk::ReduceDPPClusters::NEVER;
    static constexpr uint LARGE_BLOCK_ELEMENTS = 3136;
};
struct ClusterPerCrop : fk::ReduceDPPPolicy {
    static constexpr fk::ReduceDPPClusters CLUSTERS = fk::ReduceDPPClusters::ALWAYS;
    static constexpr uint CLUSTER_BLOCKS = 8;
    static constexpr uint SINGLE_BLOCK_ELEMENTS = 8192;   // one cluster takes a plane of up to 8 x 8,192 elements
};

static_assert(std::is_same_v<fk::ReduceDPP<>, fk::ReduceDPP<fk::ParArch::GPU_NVIDIA, fk::ReduceDPPPolicy>>, "the row reduce is not the default of the library");

// E20's five reductions, each one a Tuple<FirstIOp, AccumulationIOp, FinalIOp>
inline auto reductions() {
    using Same = fk::Cast<float3, float3>;
    using Min = fk::Min<float3, float3, float3, fk::UnaryType>;
    using Max = fk::Max<float3, float3, float3, fk::UnaryType>;
    using AddCount = fk::Add<uint3, uint3, uint3, fk::UnaryType>;
    using AddSum = fk::Add<double3, double3, double3, fk::UnaryType>;
    return fk::make_tuple(fk::make_tuple(Same::build(), Min::build(), fk::Cast<float3, double3>::build()),
                          fk::make_tuple(Same::build(), Max::build(), fk::Cast<float3, double3>::build()),
                          fk::make_tuple(fk::Cast<float3, double3>::build(), AddSum::build(), fk::Cast<double3, double3>::build()),
                          fk::make_tuple(fk::IsNonZero<float3, uint3>::build(), AddCount::build(), fk::Cast<uint3, double3>::build()),
                          fk::make_tuple(fk::Square<float3, double3>::build(), AddSum::build(), fk::Cast<double3, double3>::build()));
}

template <int N>
auto readOf(const Fkl& fkl, const std::vector<Detection>& detections) {
    using Resize = fk::Resize<fk::InterpolationType::INTER_LINEAR, fk::AspectRatio::IGNORE_AR, NullType, fk::ResizeSampling::ASYMMETRIC>;
    std::array<fk::Ptr2D<uchar3>, N> crops;
    for (int i = 0; i < N; ++i) { crops[i] = fkl.frame.crop2D(fk::Rect(detections[i].x, detections[i].y, CROP_W, CROP_H)); }
    return fk::PerThreadRead<fk::ND::_2D, uchar3>::build(crops).then(Resize::build(fk::Size(OUT_W, OUT_H)));
}

enum class Way { WORKSPACE, NO_WORKSPACE, EIGHT_BLOCKS };

// What the library launches: calculated with its own functions, for the log. What the driver launched is in the record of clusters_launches.cpp, and clusters_table.py compares the two
template <typename Policy, Way WAY, int N>
Plan planOf(const Fkl& fkl, const std::vector<Detection>& detections, const fk::Tensor<double3>& out) {
    namespace detail = fk::reduce_detail;
    using DPP = fk::ReduceDPP<fk::ParArch::GPU_NVIDIA, Policy>;
    const auto read = readOf<N>(fkl, detections);
    const auto five = reductions();
    const auto write = fk::TensorWrite<double3>::build(out.ptr());
    using Read = std::decay_t<decltype(read)>;
    using Five = std::decay_t<decltype(five)>;
    using Write = std::decay_t<decltype(write)>;
    using Partial = detail::PartialOf<Five>;
    using Details = typename DPP::template KernelDetails<Partial>;
    const uint multiprocessors = detail::multiprocessorsOfTheDevice();
    const uint threads = detail::blockThreads<Policy, Partial>();
    const dim3 grid(8, 1, N);
    const detail::Launch launch = WAY == Way::EIGHT_BLOCKS
        ? detail::launchOfGrid(OUT_ELEMENTS, N, grid)
        : detail::launchOf<Policy>(OUT_ELEMENTS, N, multiprocessors, Policy::CLUSTERS == fk::ReduceDPPClusters::ALWAYS ? Policy::CLUSTER_BLOCKS : 1u, WAY == Way::WORKSPACE);
    Plan plan;
    plan.blockElements = launch.blockElements;
    plan.blocks = launch.blocks;
    plan.clusterBlocks = launch.clusterBlocks;
    plan.clusters = launch.clusters;
    plan.workspaceBytes = WAY == Way::NO_WORKSPACE ? 0 : WAY == Way::EIGHT_BLOCKS ? DPP::workspaceBytes(read, five, grid) : DPP::workspaceBytes(read, five);
    const auto kernel = (void (*)(const Details, const Read, const Five, const Write))fk::launchDPP_Kernel<DPP, Details, Read, Five, Write>;
    int perMultiprocessor = 0;
    FKLB_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perMultiprocessor, kernel, static_cast<int>(threads), detail::sharedBytes<Partial>(threads)));
    plan.blocksAtATime = perMultiprocessor * static_cast<int>(multiprocessors);
    return plan;
}

template <typename Policy, Way WAY, int N>
Row rowOf(const char* const name, Fkl& fkl, const std::vector<Detection>& detections, fk::Tensor<double3>& out) {
    using DPP = fk::ReduceDPP<fk::ParArch::GPU_NVIDIA, Policy>;
    // The timed call: the crop views, the read with its resize, the reductions, the write, the details, and one launch
    const auto call = [&fkl, &detections, &out] {
        const auto read = readOf<N>(fkl, detections);
        const auto write = fk::TensorWrite<double3>::build(out.ptr());
        if constexpr (WAY == Way::NO_WORKSPACE) {
            fk::executeOperations<DPP>(fkl.stream, read, reductions(), write);
        } else if constexpr (WAY == Way::EIGHT_BLOCKS) {
            fk::executeOperations<DPP>(fkl.stream, DPP::build_details(fkl.workspace, dim3(128, 1, 1), dim3(8, 1, N)), read, reductions(), write);
        } else {
            fk::executeOperations<DPP>(fkl.stream, DPP::build_details(fkl.workspace), read, reductions(), write);
        }
    };
    return {name, call, [&fkl, &detections, &out] { return planOf<Policy, WAY, N>(fkl, detections, out); }};
}

template <int N>
void rowsFor(Fkl& fkl, const std::vector<Detection>& detections, std::vector<Row>& rows) {
    rows.push_back(rowOf<fk::ReduceDPPPolicy, Way::WORKSPACE, N>("reduce", fkl, detections, fkl.ofReduce));
    rows.push_back(rowOf<InClusters<2>, Way::WORKSPACE, N>("clusters_2", fkl, detections, fkl.ofRow));
    rows.push_back(rowOf<InClusters<4>, Way::WORKSPACE, N>("clusters_4", fkl, detections, fkl.ofRow));
    rows.push_back(rowOf<InClusters<8>, Way::WORKSPACE, N>("clusters_8", fkl, detections, fkl.ofRow));
    rows.push_back(rowOf<Blocks3136, Way::WORKSPACE, N>("blocks_3136", fkl, detections, fkl.ofRow));
    rows.push_back(rowOf<ClusterPerCrop, Way::NO_WORKSPACE, N>("cluster_per_crop", fkl, detections, fkl.ofRow));
    rows.push_back(rowOf<fk::ReduceDPPPolicy, Way::EIGHT_BLOCKS, N>("blocks_8", fkl, detections, fkl.ofRow));
}

template <int A, int B, int C, int D>
void rowsOf(const int n, Fkl& fkl, const std::vector<Detection>& detections, std::vector<Row>& rows) {
    switch (n) {
        case A: return rowsFor<A>(fkl, detections, rows);
        case B: return rowsFor<B>(fkl, detections, rows);
        case C: return rowsFor<C>(fkl, detections, rows);
        case D: return rowsFor<D>(fkl, detections, rows);
        default: return;
    }
}
#if CLUSTERS_GROUP == 1
void rowsOfGroup1(const int n, Fkl& f, const std::vector<Detection>& d, std::vector<Row>& r) { rowsOf<1, 40, 80, 120>(n, f, d, r); }
#elif CLUSTERS_GROUP == 2
void rowsOfGroup2(const int n, Fkl& f, const std::vector<Detection>& d, std::vector<Row>& r) { rowsOf<10, 50, 90, 130>(n, f, d, r); }
#elif CLUSTERS_GROUP == 3
void rowsOfGroup3(const int n, Fkl& f, const std::vector<Detection>& d, std::vector<Row>& r) { rowsOf<20, 60, 100, 140>(n, f, d, r); }
#else
void rowsOfGroup4(const int n, Fkl& f, const std::vector<Detection>& d, std::vector<Row>& r) { rowsOf<30, 70, 110, 150>(n, f, d, r); }
#endif
}  // namespace clusters_reduce

#else   // CLUSTERS_GROUP 0: the program

namespace {
using namespace clusters_reduce;
const std::vector<int> BATCHES = {1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150};
const std::vector<std::string> ROWS = {"reduce", "clusters_2", "clusters_4", "clusters_8", "blocks_3136", "cluster_per_crop", "blocks_8"};

// ------------------------------------------------------------------------------------------------ copied from E20: the frame, the crops, the probe and the references
std::vector<unsigned char> seededNoise() {
    std::vector<unsigned char> noise(static_cast<size_t>(SRC_W) * SRC_H * 3);
    uint32_t state = 12345u;
    for (size_t i = 0; i < noise.size(); i += 3) {
        state = state * 1664525u + 1013904223u;
        noise[i] = static_cast<unsigned char>(state >> 24);
        noise[i + 1] = static_cast<unsigned char>(state >> 16);
        noise[i + 2] = static_cast<unsigned char>(state >> 8);
    }
    return noise;
}
std::vector<Detection> detectionsOfTheFrame() {
    constexpr int SX[5] = {0, 320, 0, 320, 192}, SY[5] = {0, 0, 200, 200, 100};
    std::vector<Detection> d;
    for (int i = 0; i < MAX_CROPS; ++i) {
        const int c = i % 6, r = (i / 6) % 5, k = i / 30;
        d.push_back({64 + 600 * c + SX[k], 64 + 400 * r + SY[k]});
        if (d[i].x + CROP_W > SRC_W || d[i].y + CROP_H > SRC_H) { throw std::runtime_error("a crop of the table is not inside the frame"); }
    }
    return d;
}
// The probe: values of 64 to 192, zeros in blocks of 64 x 64 of two channels, and in two corners of every crop values above and below all others of that crop
int levelOf(const int i) {
    constexpr int OF_GROUP[5] = {0, 0, 2, 3, 1};
    return 4 * ((i / 6) % 5) + OF_GROUP[i / 30];
}
int firstCornerOf(const int i, const int c) { return 255 - levelOf(i) - 21 * c; }
int lastCornerOf(const int i, const int c) { return 20 - levelOf(i) + 21 * c; }
std::vector<unsigned char> probeOf(const std::vector<unsigned char>& frame, const std::vector<Detection>& detections) {
    std::vector<unsigned char> probe(frame.size());
    for (size_t k = 0; k < frame.size(); ++k) { probe[k] = static_cast<unsigned char>(64 + frame[k] * 128 / 255); }
    for (int y = 0; y < SRC_H; ++y) {
        for (int x = 0; x < SRC_W; ++x) {
            const int bx = x / 64, by = y / 64;
            unsigned char* pixel = probe.data() + (static_cast<size_t>(y) * SRC_W + x) * 3;
            if ((bx + by) % 4 == 0) { pixel[0] = 0; }
            if ((bx + 2 * by) % 5 == 0) { pixel[1] = 0; }
        }
    }
    for (int i = 0; i < static_cast<int>(detections.size()); ++i) {
        for (int dy = 0; dy < 2; ++dy) {
            for (int dx = 0; dx < 2; ++dx) {
                const size_t firstX = static_cast<size_t>(detections[i].x) + dx, firstY = static_cast<size_t>(detections[i].y) + dy;
                unsigned char* first = probe.data() + (firstY * SRC_W + firstX) * 3;
                unsigned char* last = probe.data() + ((firstY + CROP_H - 2) * SRC_W + firstX + CROP_W - 2) * 3;
                for (int c = 0; c < 3; ++c) {
                    first[c] = static_cast<unsigned char>(firstCornerOf(i, c));
                    last[c] = static_cast<unsigned char>(lastCornerOf(i, c));
                }
            }
        }
    }
    return probe;
}

// The five statistics of a crop, three channels each, in the order in which the reductions write them: exact (E20, "factors": every resized pixel is exact in float, every sum exact in double)
const char* const STATISTIC[STATISTICS] = {"minimum", "maximum", "sum", "non_zero", "sum_of_squares"};
using Five = std::array<double, STATISTICS * 3>;
std::vector<Five> referencesOf(const std::vector<unsigned char>& frame, const std::vector<Detection>& detections) {
    std::vector<Five> references;
    std::vector<double> resized(static_cast<size_t>(OUT_ELEMENTS) * 3);
    for (const Detection& d : detections) {
        fklb::resizeBilinear<unsigned char>(frame.data() + (static_cast<size_t>(d.y) * SRC_W + d.x) * 3, static_cast<size_t>(SRC_W) * 3, CROP_W, CROP_H, 3, OUT_W, OUT_H,
                                            fklb::ResizeSampling::ASYMMETRIC, resized.data());
        Five five;
        for (int c = 0; c < 3; ++c) {
            long double sum = 0, squares = 0;
            double minimum = resized[c], maximum = resized[c], nonZero = 0;
            for (int k = 0; k < OUT_ELEMENTS; ++k) {
                const double v = resized[static_cast<size_t>(k) * 3 + c];
                minimum = std::min(minimum, v);
                maximum = std::max(maximum, v);
                nonZero += v != 0 ? 1 : 0;
                sum += v;
                squares += static_cast<long double>(v) * v;
            }
            five[c] = minimum;
            five[3 + c] = maximum;
            five[6 + c] = static_cast<double>(sum);
            five[9 + c] = nonZero;
            five[12 + c] = static_cast<double>(squares);
            if (static_cast<long double>(five[6 + c]) != sum || static_cast<long double>(five[12 + c]) != squares || static_cast<double>(static_cast<float>(minimum)) != minimum
                || static_cast<double>(static_cast<float>(maximum)) != maximum) {
                throw std::runtime_error("the statistics of the reference are not exact");
            }
        }
        references.push_back(five);
    }
    return references;
}
// The probe does what it is for: other maxima in every crop that overlaps, zeros in two channels only
void verifyTheProbe(const std::vector<Five>& of) {
    for (int i = 0; i < static_cast<int>(of.size()); ++i) {
        const Five& r = of[i];
        const bool corners = r[3] == firstCornerOf(i, 0) && r[4] == firstCornerOf(i, 1) && r[5] == firstCornerOf(i, 2) && r[2] == lastCornerOf(i, 2);
        const bool zeros = r[0] == 0 && r[1] == 0 && r[9] < OUT_ELEMENTS && r[10] < OUT_ELEMENTS && r[9] != r[10] && r[11] == OUT_ELEMENTS;
        if (!corners || !zeros) { throw std::runtime_error("the probe: crop " + std::to_string(i) + " has not the corners or the zeros that the checks need"); }
    }
}

// ------------------------------------------------------------------------------------------------ the GPU time of a pair
// The calls of fklb::timePair, with the GPU time of each call in place of its events: every call is a block of the library. If the records of CUPTI are not complete, the pair is measured again, three times at most
template <typename LaunchA, typename LaunchB>
bool gpuTimePair(cudaStream_t stream, const LaunchA& launchA, const LaunchB& launchB, std::vector<double>& msA, std::vector<double>& msB, std::string& note) {
    using Clock = std::chrono::steady_clock;
    const auto wait = [&] { FKLB_CUDA_CHECK(cudaStreamSynchronize(stream)); };
    std::string failed;
    std::vector<double> ms;
    for (int attempt = 1;; ++attempt) {
        ms.assign(2 * fklb::REPETITIONS, 0);
        wait();
        fklb::gpuTime.on();
        const auto start = Clock::now();
        do {
            launchA(); wait();
            launchB(); wait();
        } while (std::chrono::duration<double, std::milli>(Clock::now() - start).count() < fklb::PAIR_WARM_UP_MS);
        for (int i = 0; i < fklb::REPETITIONS; ++i) {
            fklb::gpuTime.block(); launchA(); wait();
            fklb::gpuTime.block(); launchB(); wait();
        }
        if (fklb::gpuTime.off(1, attempt, ms, failed, note)) { break; }
    }
    msA.clear();
    msB.clear();
    for (size_t i = 0; i + 1 < ms.size(); i += 2) {
        msA.push_back(ms[i]);
        msB.push_back(ms[i + 1]);
    }
    return !msA.empty();
}

int launch(const bool timing, const int start) {
    const bool gpuTime = fklb::gpuTime.used();
    const std::vector<unsigned char> frame = seededNoise();
    const std::vector<Detection> table = detectionsOfTheFrame();
    const std::vector<unsigned char> probe = probeOf(frame, table);
    const std::vector<Five> ofProbe = referencesOf(probe, table), ofFrame = referencesOf(frame, table);
    verifyTheProbe(ofProbe);

    cudaStream_t cs;
    FKLB_CUDA_CHECK(cudaStreamCreate(&cs));
    fk::Stream_<fk::ParArch::GPU_NVIDIA> stream(cs);
    fk::Ptr2D<uchar3> fkFrame(SRC_W, SRC_H);
    const auto upload = [&](const std::vector<unsigned char>& f) {
        FKLB_CUDA_CHECK(cudaMemcpy2D(fkFrame.ptr().data, fkFrame.ptr().dims.pitch, f.data(), static_cast<size_t>(SRC_W) * 3, static_cast<size_t>(SRC_W) * 3, SRC_H, cudaMemcpyHostToDevice));
    };
    fk::Tensor<double3> ofReduce, ofRow;
    fk::Ptr1D<uchar> workspace;
    Fkl fkl{stream, fkFrame, ofReduce, ofRow, workspace};
    std::vector<Detection> detections;
    std::vector<Row> rows;
    std::vector<Plan> plans;
    // Everything that is set once for N: the two results, the rows, and one workspace for all of them, zeroed (they never run at the same time)
    const auto prepare = [&](const int n) {
        FKLB_CUDA_CHECK(cudaStreamSynchronize(cs));
        detections.assign(table.begin(), table.begin() + n);
        ofReduce = fk::Tensor<double3>(STATISTICS, 1, n, 1);
        ofRow = fk::Tensor<double3>(STATISTICS, 1, n, 1);
        if (ofRow.ptr().dims.plane_pitch != STATISTICS * sizeof(double3)) { throw std::runtime_error("the output tensor is not contiguous"); }
        rows.clear();
        plans.clear();
        rowsOfGroup1(n, fkl, detections, rows);
        rowsOfGroup2(n, fkl, detections, rows);
        rowsOfGroup3(n, fkl, detections, rows);
        rowsOfGroup4(n, fkl, detections, rows);
        size_t bytes = 0;
        for (const Row& row : rows) {
            plans.push_back(row.plan());
            bytes = std::max(bytes, plans.back().workspaceBytes);
        }
        if (rows.size() != ROWS.size() || bytes == 0) { throw std::runtime_error("the rows for " + std::to_string(n) + " crops are not there"); }
        workspace = fk::Ptr1D<uchar>(static_cast<uint>(bytes));
        FKLB_CUDA_CHECK(cudaMemset(workspace.ptr().data, 0, bytes));
    };

    fklb::CsvWriter checks("clusters_reduce_checks.csv", "ReduceDPP with thread block clusters: the checks, every value equal to the host's",
                           {"crops", "frame", "version", "statistic", "values", "differing_values", "ok"});
    std::set<std::string> wrong;   // rows with a wrong value at any N: they are not timed
    const auto compare = [&](const int n, const std::string& where, const std::string& name, const fk::Tensor<double3>& out, const std::vector<Five>& reference) {
        std::vector<double> values(static_cast<size_t>(n) * STATISTICS * 3);
        FKLB_CUDA_CHECK(cudaMemcpy(values.data(), out.ptr().data, values.size() * sizeof(double), cudaMemcpyDeviceToHost));
        for (int s = 0; s < STATISTICS; ++s) {
            int differing = 0;
            for (int i = 0; i < n; ++i) {
                for (int c = 0; c < 3; ++c) { differing += values[(static_cast<size_t>(i) * STATISTICS + s) * 3 + c] == reference[i][s * 3 + c] ? 0 : 1; }   // a NaN is not equal
            }
            checks.row(n, where, name, STATISTIC[s], 3 * n, differing, differing == 0 ? "yes" : "no");
            if (differing > 0) {
                wrong.insert(name);
                std::cout << "WRONG: N " << n << ", " << where << ", " << name << ", " << STATISTIC[s] << ": " << differing << " of " << 3 * n << " values are not the host's" << std::endl;
            }
        }
        checks.flush();
    };

    // ---- the checks: all rows, all N, both frames, before any time. The frame that is timed comes last and stays
    {
        fklb::CsvWriter plan("clusters_reduce_plan.csv", "ReduceDPP with thread block clusters: what the library makes of every row on this GPU, calculated with its own functions",
                             {"crops", "version", "block_elements", "blocks", "empty_blocks", "cluster_blocks", "clusters", "blocks_at_a_time_without_clusters"});
        for (const char* const where : {"probe", "frame"}) {
            const bool isProbe = std::string(where) == "probe";
            upload(isProbe ? probe : frame);
            for (const int n : BATCHES) {
                prepare(n);
                for (size_t k = 0; k < rows.size(); ++k) {
                    const Plan& p = plans[k];
                    if (rows[k].name != ROWS[k]) { throw std::runtime_error("the rows are not the ones of ROWS"); }
                    if (isProbe) {
                        const unsigned long long full = (OUT_ELEMENTS + p.blockElements - 1) / p.blockElements;
                        plan.row(n, rows[k].name, p.blockElements, p.blocks, p.blocks - full, p.clusterBlocks, p.clusters, p.blocksAtATime);
                    }
                    const fk::Tensor<double3>& out = k == 0 ? ofReduce : ofRow;
                    FKLB_CUDA_CHECK(cudaMemset(out.ptr().data, 0xFF, static_cast<size_t>(n) * STATISTICS * sizeof(double3)));   // NaN: never a right value
                    try {
                        rows[k].call();
                        FKLB_CUDA_CHECK(cudaStreamSynchronize(cs));
                    } catch (const std::exception& e) {   // the library refuses this row here: the others go on. After an error of the GPU itself every later call fails too
                        std::cout << "WRONG: N " << n << ", " << where << ", " << rows[k].name << " does not run: " << e.what() << std::endl;
                        checks.row(n, where, rows[k].name, "it does not run", 3 * n, 3 * n, "no");
                        wrong.insert(rows[k].name);
                        continue;
                    }
                    compare(n, where, rows[k].name, out, isProbe ? ofProbe : ofFrame);
                }
            }
            std::cout << "checked: " << where << ", " << ROWS.size() << " rows, " << BATCHES.size() << " N" << std::endl;
        }
    }

    // ---- the times: every row that is right, in turn with reduce
    if (timing && wrong.count("reduce") == 0) {
        fklb::RepetitionsCsv repetitions(gpuTime ? "clusters_reduce_gpu_repetitions.csv" : "clusters_reduce_repetitions.csv", gpuTime ? "clusters-reduce-gpu" : "clusters-reduce",
                                         std::string("a row and the row reduce in turn, one call each per repetition, after at least 500 ms of the same calls; point = crops; the time is ")
                                             + (gpuTime ? "the GPU time of the call from the records of CUPTI, " + fklb::gpuTime.title("every single repetition") : "the whole call, between two CUDA events"));
        std::vector<int> batches = BATCHES;
        if (start % 2 == 1) { std::reverse(batches.begin(), batches.end()); }
        for (const int n : batches) {
            prepare(n);
            for (size_t i = 0; i + 1 < ROWS.size(); ++i) {
                const Row& row = rows[1 + (i + start) % (ROWS.size() - 1)];
                if (wrong.count(row.name) > 0) { continue; }
                std::vector<double> ms, reduce;
                std::string note;
                if (!gpuTime) {
                    fklb::timePair(cs, row.call, rows[0].call, ms, reduce);
                } else if (!gpuTimePair(cs, row.call, rows[0].call, ms, reduce, note)) {
                    std::cout << "N " << n << " " << row.name << " and reduce: " << note << std::endl;   // no times: clusters_table.py misses them
                    continue;
                }
                repetitions.pair(std::to_string(n), row.name, "reduce", ms, reduce);
                compare(n, "after the times", row.name, ofRow, ofFrame);
                compare(n, "after the times", "reduce", ofReduce, ofFrame);
                std::cout << "N " << n << " " << row.name << " and reduce in turn: " << ms.size() << " repetitions" << (note.empty() ? "" : "; " + note) << std::endl;
            }
        }
    }
    FKLB_CUDA_CHECK(cudaStreamSynchronize(cs));
    if (!wrong.empty()) {
        std::cout << "OUTPUTS WRONG:";
        for (const std::string& name : wrong) { std::cout << " " << name; }
        std::cout << std::endl;
        return 1;
    }
    std::cout << "outputs right" << std::endl;
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    if (!(mode == "check" && argc == 2) && !(mode == "run" && argc == 3)) {
        std::cerr << "usage: clusters_reduce check | clusters_reduce run <start 0, 1, 2 ...>" << std::endl;
        return 2;
    }
    try {
        return launch(mode == "run", mode == "run" ? std::atoi(argv[2]) : 0);
    } catch (const std::exception& e) {
        std::cout << "FAILED: " << e.what() << std::endl;
        return 1;
    }
}
#endif
