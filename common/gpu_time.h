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

// The two kinds of starts of the attention programs (E16). The environment variables are the same for C++ and Python (pytorch-attention/e16_gpu_time.py):
//   E16_GPU_TIME is not set      WHOLE CALL: blocks of back-to-back calls between two CUDA events. Nothing of CUPTI is in the process. <program>.csv, <program>_repetitions.csv (experiment attention) and
//                                <program>_start_repetitions.csv (attention-start: the CPU time to start one call, the mean over the calls of the block)
//   E16_GPU_TIME=<the library>   GPU TIME: the same rows, order, warm-up and blocks, timed by common/gpu_time.cpp (libe16_gpu_time.so): the time in which at least one GPU operation of a call runs. <program>.csv,
//                                whose first line says GPU TIME, and <program>_gpu_repetitions.csv (attention-gpu). There is no <program>_repetitions.csv, so nobody can take one for the other
//   E16_GPU_TIME_MODE            concurrent (the default) or serial: the two ways of CUPTI, see common/gpu_time.cpp
#pragma once

#include <common/repetitions_csv.h>

#include <cstdlib>
#include <dlfcn.h>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fklb {

// The words of a text in a program for AMD GPUs, where the library is common/gpu_time_rocm.cpp (nothing changes in a program for NVIDIA GPUs)
inline std::string forThisGpu(std::string text) {
#if defined(__HIPCC__) && !defined(__CUDACC__)
    for (const auto& [nvidia, amd] : {std::pair<std::string, std::string>{"CUPTI", "rocprofiler-sdk"}, {"CUDA events", "HIP events"}}) {
        for (size_t at = text.find(nvidia); at != std::string::npos; at = text.find(nvidia, at + amd.size())) { text.replace(at, nvidia.size(), amd); }
    }
#endif
    return text;
}

class GpuTime {
    using Text = const char* (*)();
    Text m_on{nullptr}, m_block{nullptr};
    const char* (*m_off)(int, double*){nullptr};
    double (*m_overlap)(){nullptr};
    int (*m_operations)(){nullptr}, (*m_flushes)(){nullptr};
    std::string m_title;

    template <typename Function>
    static void find(void* const library, const char* const name, Function& function) {
        function = reinterpret_cast<Function>(dlsym(library, name));
        if (function == nullptr) { throw std::runtime_error(dlerror()); }
    }
    static void check(const char* const problem) {
        if (problem != nullptr) { throw std::runtime_error(std::string("GPU time: ") + problem); }
    }

    void open(const std::string& path) {
        const char* const given = std::getenv("E16_GPU_TIME_MODE");
        const std::string mode = given ? given : "concurrent";
        if (mode != "serial" && mode != "concurrent") { throw std::runtime_error("E16_GPU_TIME_MODE is " + mode + ", not serial or concurrent"); }
        void* const library = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (library == nullptr) { throw std::runtime_error(dlerror()); }
        const char* (*start)(int) = nullptr;
        int (*version)() = nullptr;
        find(library, "e16_gpu_time_open", start);
        find(library, "e16_gpu_time_version", version);
        find(library, "e16_gpu_time_block", m_block);
        find(library, "e16_gpu_time_off", m_off);
        find(library, "e16_gpu_time_overlap", m_overlap);
        find(library, "e16_gpu_time_operations", m_operations);
        find(library, "e16_gpu_time_flushes", m_flushes);
        check(start(mode == "concurrent"));
        find(library, "e16_gpu_time_on", m_on);
        m_title = forThisGpu("GPU TIME (CUPTI " + std::to_string(version()) + ", " + mode + "): ");
    }

public:
    GpuTime() {
        const char* const path = std::getenv("E16_GPU_TIME");
        if (path == nullptr || *path == '\0') { return; }
        try {
            open(path);
        } catch (const std::exception& e) {   // before main(), which would catch it
            std::cerr << "stopped: E16_GPU_TIME: " << e.what() << std::endl;
            std::exit(1);
        }
    }
    bool used() const { return m_on != nullptr; }
    std::string title(const std::string& experiment) const { return m_title + experiment; }   // for the first line of <program>.csv
    void on() const { check(m_on()); }         // before the warm-up of a row, with an idle GPU
    void block() const { check(m_block()); }   // before the first call of a block, with an idle GPU
    // After the last block, with an idle GPU: ms has one element for every block and gets its GPU time, or gets empty if the records of CUPTI are not complete. Then the row is measured again at once, warm-up and
    // blocks, ATTEMPTS times at most. That is no choice among numbers: such an attempt has none. Returns whether the row is finished. failed: why the attempts before had no GPU time; note: for the column note
    static constexpr int ATTEMPTS = 3;
    bool off(const int calls, const int attempt, std::vector<double>& ms, std::string& failed, std::string& note) const {
        if (const char* const why = m_off(calls, ms.data())) {
            ms.clear();
            failed += (failed.empty() ? "attempt " : "; attempt ") + std::to_string(attempt) + ": " + why;
            note = "NO GPU TIME in " + std::to_string(attempt) + " attempts (" + failed + ")";
            return attempt == ATTEMPTS;
        }
        std::ostringstream text;
        if (attempt > 1) { text << "; GPU time from attempt " << attempt << " (" << failed << ")"; }
        if (m_flushes() > 1) { text << "; the last records came with flush " << m_flushes(); }
        if (m_overlap() >= 0.001) { text << "; the GPU operations overlap: in " << 100.0 * m_overlap() << " % of the GPU time another one ran too"; }
        note = text.str().substr(text.str().empty() ? 0 : 2);
        return true;
    }
    int operations() const { return m_operations(); }   // GPU operations per call of the last row, for the column kernels
};

inline const GpuTime gpuTime;   // made before main(), so CUPTI is there before the first CUDA call

// What the columns of the times hold in this kind of start, for the notes of <program>.csv
inline std::string timeNotes() {
    return forThisGpu(gpuTime.used()
        ? "time_ms_* = the GPU TIME per call: the time in which at least one GPU operation of the call (kernels, copies, sets) runs, in the records of CUPTI, not the time of its block (without overlap the sum of their durations; an overlap is in the column note), from `blocks` blocks of `calls_per_block` calls "
          "enqueued back to back (a block lasts about E16_BLOCK_MS), after a warm-up of at least E16_WARMUP_MS of GPU time; single_ms_median and start_us_per_call are empty; the column kernels has the GPU operations per call; "
          "max_abs_err and mean_abs_err are the larger ones of two checks: a call before the tracing and the last traced call"
        : "time_ms_* = the WHOLE CALL: the time per call of `blocks` blocks of `calls_per_block` calls enqueued back to back between two CUDA events (a block lasts about E16_BLOCK_MS), after a warm-up of at least E16_WARMUP_MS "
          "of GPU time; if the CPU needs longer to start a call than the GPU to run it, this is the time of the CPU; single_ms_median = median of `blocks` single calls, each between two events and synchronised (launch latency "
          "included); start_us_per_call = CPU time to start one call");
}

// The files with every single repetition of a program, for its kind of start
class AttentionRepetitions {
    RepetitionsCsv m_times, m_starts;

public:
    explicit AttentionRepetitions(const std::string& program)
        : m_times(program + (gpuTime.used() ? "_gpu_repetitions.csv" : "_repetitions.csv"), gpuTime.used() ? "attention-gpu" : "attention",
                  gpuTime.used() ? "a repetition = the GPU time of one block of `calls` calls enqueued back to back, the time in which at least one of their kernels, copies and sets runs, in the order of measurement, after the "
                                   "warm-up of its row; the rows are in " + program + ".csv"
                                 : forThisGpu("a repetition = one block of `calls` calls enqueued back to back between two CUDA events, in the order of measurement, after the warm-up of its row; the rows are in " + program + ".csv")),
          m_starts(program + "_start_repetitions.csv", "attention-start",
                   "time_ms = the CPU time to start one call, the mean over the `calls` calls of a block; the blocks are those of " + program + "_repetitions.csv") {}

    // ms: the time of every block; startMs: the CPU time of every block to start all its calls (empty in a start for the GPU time)
    void row(const std::string& point, const std::string& version, const std::vector<double>& ms, const std::vector<double>& startMs, const size_t calls) {
        m_times.alone(point, version, ms, calls);
        m_starts.alone(point, version, startMs, calls);
    }
};

}  // namespace fklb
