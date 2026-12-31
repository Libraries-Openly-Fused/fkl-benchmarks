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

// The GPU time of a call on AMD GPUs: the library of common/gpu_time.cpp with the same functions and the same definition, on the records of rocprofiler-sdk instead of those of CUPTI.
// The time in which at least one GPU operation of the call (kernel dispatches and copies; HIP makes a set with a kernel) runs; without overlap the sum of their durations.
// rocprofiler-sdk reads the start and the end that the GPU writes for every dispatch. It adds no code to the kernels.
// E16_GPU_TIME has its path (common/gpu_time.h). It has to be opened before the first HIP call of the process (rocprofiler_force_configure).
#include <rocprofiler-sdk/buffer.h>
#include <rocprofiler-sdk/buffer_tracing.h>
#include <rocprofiler-sdk/callback_tracing.h>
#include <rocprofiler-sdk/registration.h>
#include <rocprofiler-sdk/rocprofiler.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cxxabi.h>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace {
constexpr int FLUSHES = 100;   // with 50 ms between them: the records come from a thread of rocprofiler-sdk, after a block of many short calls much later than the call returns
constexpr size_t BUFFER = size_t{1} << 22, WATERMARK = BUFFER / 2;
struct Operation {   // ns; kernel: its id, 0 = a copy; the sizes of its dispatch: work items in a group and in all, bytes of the LDS and of the scratch memory of a work item
    uint64_t start, end, queue, correlation, kernel;
    rocprofiler_dim3_t group{}, grid{};
    uint32_t lds{0}, scratch{0};
};
struct Kernel { std::string name; uint32_t vgprs{0}, sgprs{0}; };
std::mutex guard;                    // the records come from a thread of rocprofiler-sdk
std::vector<Operation> operations;   // since e16_gpu_time_on()
std::map<uint64_t, Kernel> kernels;
std::vector<uint64_t> blocks;        // when every block began
size_t lost = 0;
rocprofiler_context_id_t context{0}, symbols{0};
rocprofiler_buffer_id_t buffer{0};
bool ready = false;
std::string message, names, facts, setup;
double overlap = 0.0;
int perCallOfRow = 0, flushesOfRow = 0;

const char* said(std::string text) { message = std::move(text); return message.c_str(); }
const char* problem(const char* what, const rocprofiler_status_t s) { return s == ROCPROFILER_STATUS_SUCCESS ? nullptr : said(std::string(what) + ": " + rocprofiler_get_status_string(s)); }

void records(rocprofiler_context_id_t, rocprofiler_buffer_id_t, rocprofiler_record_header_t** headers, const size_t n, void*, const uint64_t dropped) {
    const std::lock_guard<std::mutex> lock(guard);
    lost += dropped;
    for (size_t i = 0; i < n; ++i) {
        if (headers[i]->category != ROCPROFILER_BUFFER_CATEGORY_TRACING) { continue; }
        if (headers[i]->kind == ROCPROFILER_BUFFER_TRACING_KERNEL_DISPATCH) {
            const auto* r = static_cast<const rocprofiler_buffer_tracing_kernel_dispatch_record_t*>(headers[i]->payload);
            const auto& d = r->dispatch_info;
            operations.push_back({r->start_timestamp, r->end_timestamp, d.queue_id.handle, d.dispatch_id, d.kernel_id, d.workgroup_size, d.grid_size, d.group_segment_size, d.private_segment_size});
        } else if (headers[i]->kind == ROCPROFILER_BUFFER_TRACING_MEMORY_COPY) {
            const auto* r = static_cast<const rocprofiler_buffer_tracing_memory_copy_record_t*>(headers[i]->payload);
            operations.push_back({r->start_timestamp, r->end_timestamp, 0, r->correlation_id.internal, 0});
        }
    }
}

void symbol(const rocprofiler_callback_tracing_record_t record, rocprofiler_user_data_t*, void*) {
    if (record.kind != ROCPROFILER_CALLBACK_TRACING_CODE_OBJECT || record.operation != ROCPROFILER_CODE_OBJECT_DEVICE_KERNEL_SYMBOL_REGISTER || record.phase != ROCPROFILER_CALLBACK_PHASE_LOAD) { return; }
    const auto* k = static_cast<const rocprofiler_callback_tracing_code_object_kernel_symbol_register_data_t*>(record.payload);
    const std::lock_guard<std::mutex> lock(guard);
    kernels[k->kernel_id] = {k->kernel_name, k->arch_vgpr_count, k->sgpr_count};
}

int initialize(rocprofiler_client_finalize_t, void*) {
    const auto ok = [](const char* what, const rocprofiler_status_t s) { if (s != ROCPROFILER_STATUS_SUCCESS && setup.empty()) { setup = std::string(what) + ": " + rocprofiler_get_status_string(s); } };
    ok("rocprofiler_create_context", rocprofiler_create_context(&symbols));
    rocprofiler_tracing_operation_t loads[] = {ROCPROFILER_CODE_OBJECT_DEVICE_KERNEL_SYMBOL_REGISTER};
    ok("callback tracing of code objects", rocprofiler_configure_callback_tracing_service(symbols, ROCPROFILER_CALLBACK_TRACING_CODE_OBJECT, loads, 1, symbol, nullptr));
    ok("rocprofiler_create_context", rocprofiler_create_context(&context));
    ok("rocprofiler_create_buffer", rocprofiler_create_buffer(context, BUFFER, WATERMARK, ROCPROFILER_BUFFER_POLICY_LOSSLESS, records, nullptr, &buffer));
    ok("tracing of kernels", rocprofiler_configure_buffer_tracing_service(context, ROCPROFILER_BUFFER_TRACING_KERNEL_DISPATCH, nullptr, 0, buffer));
    ok("tracing of copies", rocprofiler_configure_buffer_tracing_service(context, ROCPROFILER_BUFFER_TRACING_MEMORY_COPY, nullptr, 0, buffer));
    ok("rocprofiler_start_context", rocprofiler_start_context(symbols));
    ready = setup.empty();
    return ready ? 0 : -1;
}
void finalize(void*) {}
rocprofiler_tool_configure_result_t* configure(uint32_t, const char*, uint32_t, rocprofiler_client_id_t* id) {
    id->name = "e16_gpu_time";
    static rocprofiler_tool_configure_result_t result{sizeof(rocprofiler_tool_configure_result_t), &initialize, &finalize, nullptr};
    return &result;
}

std::string readable(const std::string& name) {
    int status = 0;
    std::string plain = name.size() > 3 && name.substr(name.size() - 3) == ".kd" ? name.substr(0, name.size() - 3) : name;
    char* const text = abi::__cxa_demangle(plain.c_str(), nullptr, nullptr, &status);
    if (status == 0 && text) { plain = text; }
    std::free(text);
    return plain;
}

// ms[i] = the time in which at least one operation of block i ran, or why there is no such time (as in common/gpu_time.cpp)
std::string timesOfBlocks(const int calls, double* const ms) {
    const uint64_t begin = blocks.empty() ? 0 : blocks.front();
    if (lost > 0) { return std::to_string(lost) + " records were lost"; }
    if (blocks.empty() || calls < 1) { return "there is no block"; }
    if (std::any_of(operations.begin(), operations.end(), [](const Operation& o) { return o.start == 0 || o.end < o.start; })) { return "a record has no time"; }
    std::vector<Operation> all;
    std::copy_if(operations.begin(), operations.end(), std::back_inserter(all), [&](const Operation& o) { return o.start >= begin; });
    std::sort(all.begin(), all.end(), [](const Operation& a, const Operation& b) { return a.start < b.start; });
    std::set<uint64_t> queues;
    for (const Operation& o : all) { if (o.kernel) { queues.insert(o.queue); } }
    if (queues.size() > 1) { return "the records are of " + std::to_string(queues.size()) + " queues"; }
    // Every dispatch has the next number: a hole is a kernel whose record is not here (the counts of the blocks alone would not show it if the same kernel of every call were missing)
    uint64_t dispatches = 0, firstId = UINT64_MAX, lastId = 0;
    for (const Operation& o : all) { if (o.kernel) { ++dispatches; firstId = std::min(firstId, o.correlation); lastId = std::max(lastId, o.correlation); } }
    if (dispatches > 0 && lastId - firstId + 1 != dispatches) { return std::to_string(lastId - firstId + 1 - dispatches) + " kernels have no record"; }
    size_t next = 0, perCall = 0;
    uint64_t sum = 0, covered = 0, until = 0;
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
            return "block " + std::to_string(i) + " has " + std::to_string(count) + " operations for " + std::to_string(calls) + " calls" + (i > 0 ? "; the block before it had " + std::to_string(perCall) + " per call" : "") + "; "
                   + std::to_string(all.size()) + " records in " + std::to_string(blocks.size()) + " blocks; " + std::to_string(operations.size() - all.size()) + " before them";
        }
        perCall = count / calls;
        ms[i] = static_cast<double>(covered - before) * 1e-6;
    }
    perCallOfRow = static_cast<int>(perCall);
    names.clear();
    overlap = covered > 0 ? static_cast<double>(sum - covered) / static_cast<double>(covered) : 0.0;
    facts.clear();
    for (size_t i = all.size() - perCall; i < all.size(); ++i) {
        const Operation& o = all[i];
        const Kernel& k = kernels[o.kernel];
        const std::string name = o.kernel ? readable(k.name) : "Memcpy", start = names.empty() ? "" : " ; ";
        names += (names.empty() ? "" : "\n") + name;
        const auto size = [](const rocprofiler_dim3_t& d) { return std::to_string(d.x) + "x" + std::to_string(d.y) + "x" + std::to_string(d.z); };
        facts += start + name;
        if (o.kernel) {
            facts += " grid " + size({o.grid.x / std::max(o.group.x, 1u), o.grid.y / std::max(o.group.y, 1u), o.grid.z / std::max(o.group.z, 1u)}) + " group " + size(o.group) + " VGPRs " + std::to_string(k.vgprs)
                     + " SGPRs " + std::to_string(k.sgprs) + " LDS_B " + std::to_string(o.lds) + " scratch_B " + std::to_string(o.scratch) + " ms " + std::to_string(static_cast<double>(o.end - o.start) * 1e-6);
        }
    }
    return "";
}
}  // namespace

extern "C" {
const char* e16_gpu_time_open(const int concurrent) {
    if (!concurrent) { return said("rocprofiler-sdk has no serial way without counters; use concurrent"); }
    if (const char* p = problem("rocprofiler_force_configure (is it before the first HIP call?)", rocprofiler_force_configure(&configure))) { return p; }
    return ready ? nullptr : said(setup.empty() ? "rocprofiler-sdk did not start this tool" : setup);
}
int e16_gpu_time_version() { uint32_t a = 0, b = 0, c = 0; rocprofiler_get_version(&a, &b, &c); return static_cast<int>(10000 * a + 100 * b + c); }
const char* e16_gpu_time_on() {
    {
        const std::lock_guard<std::mutex> lock(guard);
        operations.clear(); blocks.clear(); names.clear(); facts.clear(); lost = 0; overlap = 0.0; perCallOfRow = 0;
    }
    return problem("rocprofiler_start_context", rocprofiler_start_context(context));
}
const char* e16_gpu_time_block() {
    rocprofiler_timestamp_t now = 0;
    const char* const p = problem("rocprofiler_get_timestamp", rocprofiler_get_timestamp(&now));
    const std::lock_guard<std::mutex> lock(guard);
    blocks.push_back(now);
    return p;
}
const char* e16_gpu_time_off(const int calls, double* const ms) {
    std::string why;
    for (int flush = 0; flush <= FLUSHES; ++flush) {
        if (flush > 0) { std::this_thread::sleep_for(std::chrono::milliseconds(50)); }
        flushesOfRow = flush + 1;
        const rocprofiler_status_t s = rocprofiler_flush_buffer(buffer);
        if (s != ROCPROFILER_STATUS_ERROR_BUFFER_BUSY) { if (const char* p = problem("rocprofiler_flush_buffer", s)) { return p; } }
        const std::lock_guard<std::mutex> lock(guard);
        why = timesOfBlocks(calls, ms);
        if (why.empty()) { break; }
    }
    if (const char* p = problem("rocprofiler_stop_context", rocprofiler_stop_context(context))) { return p; }
    return why.empty() ? nullptr : said(why);
}
int e16_gpu_time_operations() { return perCallOfRow; }
const char* e16_gpu_time_names() { return names.c_str(); }
const char* e16_gpu_time_facts() { return facts.c_str(); }   // only here: the operations of the last call with the sizes that rocprofiler-sdk has of them (groups, registers, memory)
double e16_gpu_time_overlap() { return overlap; }
int e16_gpu_time_flushes() { return flushesOfRow; }
}  // extern "C"
