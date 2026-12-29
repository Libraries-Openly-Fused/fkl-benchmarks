/* Copyright 2026 Oscar Amoros Huguet

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License. */

// The GPU time of a call: the time in which at least one of its GPU operations (kernels, copies, sets) runs, from the activity records of CUPTI. Without overlap this is the sum of their durations. Some
// libraries let the next kernel start before the last one has ended (FlashInfer, enable_pdl): there the sum would be longer than the call itself. A shared library, libe16_gpu_time.so, for the attention programs
// (E16): the C++ programs open it with dlopen (common/gpu_time.h), the Python programs with ctypes (pytorch-attention/e16_gpu_time.py), and only if the environment variable E16_GPU_TIME has its path.
// A start without it has nothing of CUPTI in its process.
//
// A row is: e16_gpu_time_on(), the warm-up, then for every block e16_gpu_time_block() and its calls, at the end a synchronisation and e16_gpu_time_off(). Nothing is read between the blocks, so the GPU
// has the same pauses there as without CUPTI. A record belongs to the block in which it started: e16_gpu_time_block() notes the time of CUPTI's clock, the clock of the records.
//
// The two ways of CUPTI to time a kernel (guide of CUPTI 13.4, 2.17.1.1):
//   concurrent   CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL, the default: the kernels can overlap. CUPTI adds code of its own to every kernel
//   serial       CUPTI_ACTIVITY_KIND_KERNEL: the GPU finishes a kernel before the next one starts. The code of the kernels stays as it is
// Why concurrent (2026-12-29, 351 rows of FKL, cuDNN and CUTLASS whose calls the CPU starts in less than half of their time): the block of back-to-back calls without CUPTI against the GPU time, per call of one
// kernel at 8,192 tokens, median: RTX 4090 0.5 us longer, RTX 5050 0.4 us shorter (0.3 %). With the serial way every kernel is too long: the block is 0.5 us and 2.3 us SHORTER than its kernel, up to 13 % of a short call.
// NVIDIA's third way, by the hardware (cuptiActivityEnableHWTrace, Blackwell), is never switched on here, and neither are the time stamps of the launch latency.
//
// Every function that returns a text returns NULL if all is well.

#include <cupti.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cxxabi.h>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

constexpr int FLUSHES = 10;
constexpr size_t BUFFER = size_t{1} << 20;   // bytes: some 4,000 records. CUPTI fills every buffer with zeros in the thread of the program before it uses it

struct Operation {
    uint64_t start, end;   // ns
    uint32_t context, stream, correlation;   // correlation: grows from launch to launch
    const char* name;      // CUPTI keeps the names of the kernels
};

std::mutex guard;                    // CUPTI returns full buffers from a thread of its own
std::vector<uint8_t*> pool;          // empty buffers
std::vector<Operation> operations;   // since e16_gpu_time_on()
size_t lost = 0;
std::vector<uint64_t> blocks;        // when every block began
CUpti_ActivityKind kernelKind = CUPTI_ACTIVITY_KIND_KERNEL;
std::string message, names;
uint32_t cupti = 0;                  // cuptiGetVersion
double overlap = 0.0;
int perCallOfRow = 0, flushesOfRow = 0;

const char* said(std::string text) {
    message = std::move(text);
    return message.c_str();
}

const char* problem(const char* what, const CUptiResult result) {
    if (result == CUPTI_SUCCESS) { return nullptr; }
    const char* text = nullptr;
    cuptiGetResultString(result, &text);
    return said(std::string(what) + ": " + (text ? text : "?"));
}

void CUPTIAPI bufferRequested(uint8_t** buffer, size_t* size, size_t* maxRecords) {
    const std::lock_guard<std::mutex> lock(guard);
    if (pool.empty()) {
        *buffer = static_cast<uint8_t*>(std::aligned_alloc(8, BUFFER));
    } else {
        *buffer = pool.back();
        pool.pop_back();
    }
    *size = *buffer ? BUFFER : 0;
    *maxRecords = 0;
}

template <typename Record>
Operation operationOf(const CUpti_Activity* record, const char* name) {
    const Record* r = reinterpret_cast<const Record*>(record);
    return {r->start, r->end, r->contextId, r->streamId, r->correlationId, name};
}

void CUPTIAPI bufferCompleted(CUcontext context, uint32_t streamId, uint8_t* buffer, size_t, size_t validSize) {
    const std::lock_guard<std::mutex> lock(guard);
    CUpti_Activity* record = nullptr;
    CUptiResult result = CUPTI_SUCCESS;
    while (validSize > 0 && (result = cuptiActivityGetNextRecord(buffer, validSize, &record)) == CUPTI_SUCCESS) {
        if (record->kind == CUPTI_ACTIVITY_KIND_KERNEL || record->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) {
            operations.push_back(operationOf<CUpti_ActivityKernel13>(record, reinterpret_cast<const CUpti_ActivityKernel13*>(record)->name));
        } else if (record->kind == CUPTI_ACTIVITY_KIND_MEMCPY) {
            operations.push_back(operationOf<CUpti_ActivityMemcpy7>(record, "Memcpy"));
        } else if (record->kind == CUPTI_ACTIVITY_KIND_MEMSET) {
            operations.push_back(operationOf<CUpti_ActivityMemset5>(record, "Memset"));
        }
    }
    if (result != CUPTI_SUCCESS && result != CUPTI_ERROR_MAX_LIMIT_REACHED) { ++lost; }   // a record that cannot be read, and what comes after it
    size_t dropped = 0;
    if (cuptiActivityGetNumDroppedRecords(context, streamId, &dropped) == CUPTI_SUCCESS) { lost += dropped; }
    pool.push_back(buffer);
}

std::string readable(const char* name) {
    int status = 0;
    char* const text = abi::__cxa_demangle(name ? name : "?", nullptr, nullptr, &status);
    const std::string out = status == 0 && text ? text : name ? name : "?";
    std::free(text);
    return out;
}

// ms[i] = the time in which at least one operation of block i ran, or why there is no such time
std::string timesOfBlocks(const int calls, double* const ms) {
    const uint64_t begin = blocks.empty() ? 0 : blocks.front();
    if (lost > 0) { return std::to_string(lost) + " records were lost"; }
    if (blocks.empty() || calls < 1) { return "there is no block"; }
    if (std::any_of(operations.begin(), operations.end(), [](const Operation& o) { return o.start == 0 || o.end < o.start; })) { return "a record has no time"; }
    std::vector<Operation> all;
    std::copy_if(operations.begin(), operations.end(), std::back_inserter(all), [&](const Operation& o) { return o.start >= begin; });
    std::sort(all.begin(), all.end(), [](const Operation& a, const Operation& b) { return a.start < b.start; });
    std::set<std::pair<uint32_t, uint32_t>> streams;
    for (const Operation& o : all) { streams.emplace(o.context, o.stream); }
    if (streams.size() > 1) { return "the records are of " + std::to_string(streams.size()) + " streams"; }
    size_t next = 0, perCall = 0;
    uint64_t sum = 0, covered = 0, until = 0;   // ns, of all blocks: the durations of the operations; the time in which at least one ran; the end of the operations so far
    for (size_t i = 0; i < blocks.size(); ++i) {
        const size_t first = next;
        const uint64_t before = covered;
        for (; next < all.size() && (i + 1 == blocks.size() || all[next].start < blocks[i + 1]); ++next) {
            sum += all[next].end - all[next].start;
            covered += all[next].end > until ? all[next].end - std::max(until, all[next].start) : 0;
            until = std::max(until, all[next].end);
        }
        const size_t count = next - first;
        if (count == 0 || count % calls != 0 || (i > 0 && count / calls != perCall)) {
            uint32_t earliest = UINT32_MAX;   // the first launch of the blocks: an operation that was launched after it, but has a start before the first block, has a wrong start
            for (const Operation& o : all) { earliest = std::min(earliest, o.correlation); }
            const size_t wrong = std::count_if(operations.begin(), operations.end(), [&](const Operation& o) { return o.start < begin && o.correlation > earliest; });
            return "block " + std::to_string(i) + " has " + std::to_string(count) + " operations for " + std::to_string(calls) + " calls" + (i > 0 ? "; the block before it had " + std::to_string(perCall) + " per call" : "") + "; "
                   + std::to_string(all.size()) + " records in " + std::to_string(blocks.size()) + " blocks; " + std::to_string(operations.size() - all.size()) + " before them; " + std::to_string(wrong) + " of these with a wrong start";
        }
        perCall = count / calls;
        ms[i] = static_cast<double>(covered - before) * 1e-6;
    }
    perCallOfRow = static_cast<int>(perCall);
    names.clear();
    overlap = covered > 0 ? static_cast<double>(sum - covered) / static_cast<double>(covered) : 0.0;
    for (size_t i = all.size() - perCall; i < all.size(); ++i) { names += (names.empty() ? "" : "\n") + readable(all[i].name); }
    return "";
}

}  // namespace

extern "C" {

// Before the first CUDA call of the process. concurrent: which of the two ways
const char* e16_gpu_time_open(const int concurrent) {
    if (const char* p = problem("cuptiGetVersion", cuptiGetVersion(&cupti))) { return p; }
    if (cupti != CUPTI_API_VERSION) {   // the records of another version can have another layout
        return said("the CUPTI of this process is " + std::to_string(cupti) + ", this library was compiled with " + std::to_string(CUPTI_API_VERSION));
    }
    kernelKind = concurrent ? CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL : CUPTI_ACTIVITY_KIND_KERNEL;
    return problem("cuptiActivityRegisterCallbacks", cuptiActivityRegisterCallbacks(bufferRequested, bufferCompleted));
}

int e16_gpu_time_version() { return static_cast<int>(cupti); }   // of the CUPTI in this process, after e16_gpu_time_open()

// Before the warm-up of a row, with an idle GPU: records can be lost if the tracing is switched on while kernels are being started
const char* e16_gpu_time_on() {
    {
        const std::lock_guard<std::mutex> lock(guard);
        operations.clear();
        blocks.clear();
        names.clear();
        lost = 0;
        overlap = 0.0;
        perCallOfRow = 0;
    }
    for (const CUpti_ActivityKind kind : {kernelKind, CUPTI_ACTIVITY_KIND_MEMCPY, CUPTI_ACTIVITY_KIND_MEMSET}) {
        if (const char* p = problem("cuptiActivityEnable", cuptiActivityEnable(kind))) { return p; }
    }
    return nullptr;
}

// Before the first call of a block, with an idle GPU
const char* e16_gpu_time_block() {
    uint64_t now = 0;
    const char* const p = problem("cuptiGetTimestamp", cuptiGetTimestamp(&now));
    const std::lock_guard<std::mutex> lock(guard);
    blocks.push_back(now);
    return p;
}

// After the last block, with an idle GPU. calls: the calls in a block; ms: one element for every block, the GPU time of all its calls. The text says why the row has no GPU time
const char* e16_gpu_time_off(const int calls, double* const ms) {
    std::string why;
    // The first flush brought all records in every row that was looked at. If some are missing, CUPTI gets half a second more; the last flush is a forced one, which also brings records that are not complete
    for (int flush = 0; flush <= FLUSHES; ++flush) {
        if (flush > 0) { std::this_thread::sleep_for(std::chrono::milliseconds(50)); }
        flushesOfRow = flush + 1;
        if (const char* p = problem("cuptiActivityFlushAll", cuptiActivityFlushAll(flush == FLUSHES ? CUPTI_ACTIVITY_FLAG_FLUSH_FORCED : 0))) { return p; }
        size_t dropped = 0;
        cuptiActivityGetNumDroppedRecords(nullptr, 0, &dropped);
        const std::lock_guard<std::mutex> lock(guard);
        lost += dropped;
        why = timesOfBlocks(calls, ms);
        if (why.empty()) { break; }
    }
    for (const CUpti_ActivityKind kind : {kernelKind, CUPTI_ACTIVITY_KIND_MEMCPY, CUPTI_ACTIVITY_KIND_MEMSET}) {
        if (const char* p = problem("cuptiActivityDisable", cuptiActivityDisable(kind))) { return p; }
    }
    return why.empty() ? nullptr : said(why);
}

// Of the row that ended with the last e16_gpu_time_off(): the number of operations of a call; those of its last call, one name per line in the order in which they started (Memcpy, Memset, or the name of the
// kernel); how much they overlap: the part of the GPU time in which another operation ran too (0: one operation after the other); and with which flush the last records came (1: the first)
int e16_gpu_time_operations() { return perCallOfRow; }
const char* e16_gpu_time_names() { return names.c_str(); }
double e16_gpu_time_overlap() { return overlap; }
int e16_gpu_time_flushes() { return flushesOfRow; }

}  // extern "C"
