// What did the driver launch? A small library that CUDA itself loads into a program (the environment variable CUDA_INJECTION64_PATH has its path). The program does not know about it and is not changed.
// It writes CUPTI's record of every kernel into clusters_launches.csv: the grid, the block, the size of the clusters, and how many of these clusters the GPU can run at a time. No times.
// clusters.sh loads it only into the start `clusters_reduce check`, which times nothing. The layout of a record is the one of the CUPTI of the toolkit 13.4 (common/gpu_time.cpp of fkl-benchmarks has the same).
#include <cupti.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cxxabi.h>
#include <mutex>
#include <string>

namespace {
constexpr size_t BUFFER = size_t{1} << 20;
std::mutex guard;   // CUPTI returns the buffers from a thread of its own
std::FILE* file = nullptr;
size_t records = 0, lost = 0;

void check(const char* const what, const CUptiResult result) {
    if (result == CUPTI_SUCCESS) { return; }
    const char* text = nullptr;
    cuptiGetResultString(result, &text);
    std::fprintf(stderr, "clusters_launches: %s: %s\n", what, text ? text : "?");
    ++lost;   // the last line of the file says that it is not complete
}
void CUPTIAPI bufferRequested(uint8_t** buffer, size_t* size, size_t* maxRecords) {
    *buffer = static_cast<uint8_t*>(std::aligned_alloc(8, BUFFER));
    *size = *buffer ? BUFFER : 0;
    *maxRecords = 0;
}
void CUPTIAPI bufferCompleted(CUcontext context, uint32_t streamId, uint8_t* buffer, size_t, size_t validSize) {
    const std::lock_guard<std::mutex> lock(guard);
    CUpti_Activity* record = nullptr;
    while (validSize > 0 && cuptiActivityGetNextRecord(buffer, validSize, &record) == CUPTI_SUCCESS) {
        if (record->kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) { continue; }
        const auto* const k = reinterpret_cast<const CUpti_ActivityKernel13*>(record);
        int status = 0;
        char* const name = abi::__cxa_demangle(k->name ? k->name : "?", nullptr, nullptr, &status);
        std::string text = status == 0 && name ? name : k->name ? k->name : "?";
        std::free(name);
        text.resize(std::min<size_t>(text.size(), 200));   // the row is in the first words: the policy
        for (char& c : text) { c = c == '"' ? '\'' : c; }
        std::fprintf(file, "%u,%d,%d,%d,%d,%d,%d,%u,%u,%u,%u,%u,\"%s\"\n", k->correlationId, k->gridX, k->gridY, k->gridZ, k->blockX, k->blockY, k->blockZ, k->clusterX, k->clusterY, k->clusterZ,
                     k->maxPotentialClusterSize, k->maxActiveClusters, text.c_str());
        ++records;
    }
    size_t dropped = 0;
    if (cuptiActivityGetNumDroppedRecords(context, streamId, &dropped) == CUPTI_SUCCESS) { lost += dropped; }
    std::free(buffer);
}
void atTheEnd() {
    check("cuptiActivityFlushAll", cuptiActivityFlushAll(1));   // 1: also the records that are not complete
    const std::lock_guard<std::mutex> lock(guard);
    std::fprintf(file, "# %zu kernels, %zu lost\n", records, lost);
    std::fclose(file);
}
}  // namespace

extern "C" int InitializeInjection() {   // CUDA calls it once, before the first CUDA call of the program is done
    uint32_t version = 0;
    file = std::fopen("clusters_launches.csv", "w");
    if (file == nullptr) { return 0; }
    std::fprintf(file, "correlation,grid_x,grid_y,grid_z,block_x,block_y,block_z,cluster_x,cluster_y,cluster_z,largest_cluster,clusters_at_a_time,kernel\n");
    check("cuptiGetVersion", cuptiGetVersion(&version));
    if (version != CUPTI_API_VERSION) {   // the records of another version can have another layout
        std::fprintf(stderr, "clusters_launches: the CUPTI of this process is %u, this library was compiled with %u\n", version, static_cast<unsigned>(CUPTI_API_VERSION));
        ++lost;
    } else {
        check("cuptiActivityRegisterCallbacks", cuptiActivityRegisterCallbacks(bufferRequested, bufferCompleted));
        check("cuptiActivityEnable", cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
    }
    std::atexit(atTheEnd);
    return 1;
}
