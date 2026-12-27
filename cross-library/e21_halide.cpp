// Copyright 2026 Oscar Amoros Huguet
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// E21 cross-library pre-processing (NVIDIA), the Halide row (Oscar, 2026-12-06: "Halide if it can run on GPU", then "Halide on C++, not
// python"). The sequence and the harness are those of e21_cross_library.cu (the frame file, P0 / P1 / P2, the checks against the double
// reference of fklb::resizeBilinear, the timing, NVTX, the CSV files); this file copies that program's harness code (no library call) and
// adds one row:
//   halide   the pipeline written by hand in Halide's C++ API with its CUDA back end, as Halide's GPU lesson (tutorial lesson 12) teaches it:
//            the algorithm (Func definitions) and a GPU schedule, compiled by Halide's JIT (Func::compile_jit with the target
//            host-cuda-cuda_capability_89) at run time, before the first call, and called with Func::realize into the output buffer.
//            Algorithm: FKL's default ASYMMETRIC bilinear arithmetic written out as hand_cuda's preprocess has it (the source position = the
//            pixel times the factor 1.25 in float; the four neighbours, the second ones not beyond the last pixel of the crop; the four
//            products in FKL's order: the Func resized), then RGB to BGR and * 0.3, - sub, / div per output channel (Halide's mux), into out(x, y, c, n),
//            whose buffer is the N x 3 x 224 x 224 planes. The frame's coordinates are clamped to the frame (Halide's bounds inference
//            needs finite bounds for a read at data-dependent coordinates; every crop lies inside the frame, so the clamp changes no value):
//            code the Halide row has and the other rows do not.
//            Schedule: the lesson's, out.reorder(c, x, y, n).bound(c, 0, 3).unroll(c) and out.gpu_tile(x, y, xo, yo, xi, yi, 8, 8), plus
//            gpu_blocks(n): the crops are the third block dimension, so one call is ONE kernel (the lesson's schedule alone runs n as a loop
//            on the host, one launch per crop). No autoscheduler, no tuning. Halide's float semantics are its defaults (no strict_float).
//            Buffers (Halide::Buffer, Halide's own device allocations through its CUDA runtime): the frame (c, x, y) uint8, interleaved, c
//            innermost, copied to the device once (copy_to_device) before the timing; the output (x, y, c, n) float, allocated on the device
//            once per N (device_malloc); the positions (2, N) int32, written on the host in every call from the host integers, which Halide
//            copies to the device inside realize (the buffer is host-dirty). The timed call ends with the output's device_sync().
//            Pair: fkl.
// The checks (e21_halide_checks.csv), for every N and for P0 and P1, before the timing of that N: the output filled with NaN on the device,
// the row called once, its output copied to the host and compared with the double reference of its sampling (ASYMMETRIC, the C++ program's
// reference): max |output - reference| <= TOLERANCE (1e-4, E4's) passes; a failure stops the program before any timing (exit 1). The
// largest difference from the half-pixel reference is written too (informational).
// The check pass (E21_DUMP_DIR=<folder>): the checks, then the outputs for N, P0 and P1 written to <folder>/halide_N<N>_P<p>.f32 with their
// sha256 in e21_halide_dump.csv; nothing is timed. The pair comparison is e21_compare_outputs.py.
// The timing (e21_halide_timing.csv, every call in e21_halide_calls.csv and, in the format of common/repetitions_csv.h, in
// e21_halide_repetitions.csv), for every N after its checks: untimed calls alternating P0 and P1,
// each followed by device_sync, for at least WARM_UP_MS (500 ms); then TIMED_CALLS (20) calls alternating P0 and P1 (P0 first), the host
// steady clock around ONE call plus the output's device_sync; NVTX range "call:halide:<N>:P<p>" pushed before the clock and popped after it.
// Compilation: compile_jit runs once, before the first call (its time in e21_halide_compiles.csv); realize gets the same target in every
// call, for which Halide reuses the compiled module. After every N's timing, compile_jit is called once more with the same target and its time
// written (Halide returns at once when it reuses the module). The evidence that no compilation happens inside the timed calls is the nsys
// runs' count of CUDA module loads per timed call (e21_nsys_calls.py, api_module_loads): a new compilation loads a new module.
// Intermediate memory: the pipeline's intermediate Funcs (in, resized) are inlined (Halide's default), so Halide allocates no intermediate buffer (the
// lowered statement, E21_HALIDE_STMT, holds no allocation); the column intermediate_bytes is 0 by construction.
//   E21_FRAME=<file> (required), E21_FRAME_SHA256 (optional); E21_CROPS=10,150; E21_ONLY=halide; E21_DUMP_DIR=<folder>; E21_NO_TIMING=1
//   E21_TEST_CPU=1   a test on the CPU: the same algorithm with the host target and the schedule without its GPU part (no GPU is touched;
//                    CUDA_VISIBLE_DEVICES empty); its files say so and are no result
//   E21_HALIDE_STMT=<prefix>   CPU only, nothing runs: the CUDA pipeline's lowered statement (<prefix>.stmt) and assembly, PTX included
//                    (<prefix>.s), written for the record
#include <common/main.h>
#include <common/csv_writer.h>
#include <common/repetitions_csv.h>
#include <common/nan_safe.h>
#include <common/resize_reference.h>
#include <common/sha256.h>

#include "Halide.h"

#include <nvtx3/nvToolsExt.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <vector>

#ifndef E21_HALIDE_DIR
#define E21_HALIDE_DIR "unknown"
#endif

namespace {
constexpr int SRC_W = 3840, SRC_H = 2160;
constexpr int CROP = 280;                       // the crops are CROP x CROP
constexpr int OUT = 224;                        // resized to OUT x OUT
constexpr int OUT_PIXELS = OUT * OUT;
constexpr int MAX_CROPS = 150;
constexpr int SHIFT_X = -7, SHIFT_Y = -5;       // P1 = P0 moved by (SHIFT_X, SHIFT_Y)
constexpr int FIRST_X = -3, FIRST_Y = -2;       // P2 = P0 moved by (FIRST_X, FIRST_Y): the first call at every N, nothing else
constexpr float ALPHA = 0.3f;
constexpr float SUBV[3] = {1.f, 4.f, 3.2f};
constexpr float DIVV[3] = {3.2f, 0.6f, 11.8f};
constexpr double TOLERANCE = 1e-4;
constexpr int TIMED_CALLS = fklb::REPETITIONS;   // in one start of the program
constexpr double WARM_UP_MS = 500;
const std::vector<int> CROP_COUNTS = {10, 150};
const char* const TARGET = "host-cuda-cuda_capability_89";

// ---- The harness of e21_cross_library.cu (copied; no library call)
struct Pos {
    int x, y;
};

std::array<std::vector<Pos>, 3> positionSets() {
    constexpr int SX[5] = {0, 320, 0, 320, 192}, SY[5] = {0, 0, 200, 200, 100};
    std::array<std::vector<Pos>, 3> p;
    for (int i = 0; i < MAX_CROPS; ++i) {
        const int c = i % 6, r = (i / 6) % 5, k = i / 30;
        p[0].push_back({64 + 600 * c + SX[k], 64 + 400 * r + SY[k]});
        p[1].push_back({p[0].back().x + SHIFT_X, p[0].back().y + SHIFT_Y});
        p[2].push_back({p[0].back().x + FIRST_X, p[0].back().y + FIRST_Y});
    }
    for (int s = 0; s < 3; ++s) {
        for (int i = 0; i < MAX_CROPS; ++i) {
            const Pos q = p[s][i];
            if (q.x < 0 || q.y < 0 || q.x + CROP > SRC_W || q.y + CROP > SRC_H) {
                throw std::runtime_error("crop " + std::to_string(i) + " of P" + std::to_string(s) + " is not inside the frame");
            }
        }
    }
    return p;
}

std::vector<unsigned char> seededNoise(const int width, const int height) {
    std::vector<unsigned char> noise(static_cast<size_t>(width) * height * 3);
    uint32_t state = 12345u;
    for (size_t i = 0; i < noise.size(); i += 3) {
        state = state * 1664525u + 1013904223u;
        noise[i] = static_cast<unsigned char>(state >> 24);
        noise[i + 1] = static_cast<unsigned char>(state >> 16);
        noise[i + 2] = static_cast<unsigned char>(state >> 8);
    }
    return noise;
}

bool fileExists(const std::string& path) {
    struct stat st;
    return stat(path.c_str(), &st) == 0;
}

std::vector<unsigned char> readFrame(const std::string& path, std::string& sha) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open the frame " + path);
    std::vector<unsigned char> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (bytes != seededNoise(SRC_W, SRC_H)) throw std::runtime_error("the frame " + path + " is not E4's seeded noise (3840 x 2160 x 3, seed 12345)");
    sha = fklb::sha256File(path);
    const char* want = std::getenv("E21_FRAME_SHA256");
    if (want != nullptr && sha != want) throw std::runtime_error("the frame's sha256 is " + sha + ", not E21_FRAME_SHA256 " + want);
    return bytes;
}

bool listed(const char* env, const std::string& value) {
    const char* e = std::getenv(env);
    if (e == nullptr) return true;
    return (std::string(",") + e + ",").find("," + value + ",") != std::string::npos;
}

void validateList(const char* env, const std::vector<std::string>& allowed) {
    const char* e = std::getenv(env);
    if (e == nullptr) return;
    std::string s = e, item;
    for (size_t i = 0; i <= s.size(); ++i) {
        if (i == s.size() || s[i] == ',') {
            if (std::find(allowed.begin(), allowed.end(), item) == allowed.end()) {
                std::cerr << env << ": '" << item << "' is not one of the allowed values" << std::endl;
                std::exit(2);
            }
            item.clear();
        } else {
            item += s[i];
        }
    }
}

// The host reference: the scalar bilinear resize in double of every crop (its own sampling), then the chain in double, in the tensor's layout
std::vector<double> reference(const std::vector<unsigned char>& frame, const std::vector<Pos>& pos, const int n, const fklb::ResizeSampling sampling) {
    std::vector<double> ref(static_cast<size_t>(n) * 3 * OUT_PIXELS);
    std::vector<double> resized(static_cast<size_t>(OUT_PIXELS) * 3);
    for (int i = 0; i < n; ++i) {
        const unsigned char* base = frame.data() + (static_cast<size_t>(pos[i].y) * SRC_W + pos[i].x) * 3;
        fklb::resizeBilinear<unsigned char>(base, static_cast<size_t>(SRC_W) * 3, CROP, CROP, 3, OUT, OUT, sampling, resized.data());
        for (int p = 0; p < OUT_PIXELS; ++p) {
            for (int k = 0; k < 3; ++k) {   // output channel k is the source channel 2 - k (RGB to BGR); the constants are the float ones
                ref[(static_cast<size_t>(i) * 3 + k) * OUT_PIXELS + p] =
                    (resized[static_cast<size_t>(p) * 3 + (2 - k)] * static_cast<double>(ALPHA) - static_cast<double>(SUBV[k])) / static_cast<double>(DIVV[k]);
            }
        }
    }
    return ref;
}

double maxAbsDiff(const float* out, const std::vector<double>& ref) {
    double m = 0;
    for (size_t i = 0; i < ref.size(); ++i) m = fklb::maxKeepNaN(m, std::abs(static_cast<double>(out[i]) - ref[i]));
    return m;
}

using Clock = std::chrono::steady_clock;
double microseconds(const Clock::time_point a, const Clock::time_point b) { return std::chrono::duration<double, std::micro>(b - a).count(); }

// A Halide buffer operation's error code (0 = success), as FKLB_CUDA_CHECK checks the CUDA ones
void halideCheck(const int status, const char* what) {
    if (status != 0) throw std::runtime_error(std::string("Halide: ") + what + " returned " + std::to_string(status));
}

// ---- The row: the pipeline a Halide user writes (algorithm, then schedule)
struct HalideRow {
    Halide::ImageParam frame{Halide::UInt(8), 3, "frame"};   // (c, x, y): the interleaved 8UC3 frame, c innermost
    Halide::ImageParam pos{Halide::Int(32), 2, "pos"};       // (0: x / 1: y, crop n): the crops' top-left corners
    Halide::Func out{"out"};
    Halide::Var x{"x"}, y{"y"}, c{"c"}, n{"n"}, xo{"xo"}, yo{"yo"}, xi{"xi"}, yi{"yi"};

    explicit HalideRow(const bool gpu) {
        using namespace Halide;
        Func in("in");
        Var ic("ic"), ix("ix"), iy("iy");
        // a pixel of crop n: its corner plus (ix, iy), clamped to the frame (for Halide's bounds inference)
        in(ic, ix, iy, n) = cast<float>(frame(ic, clamp(pos(0, n) + ix, 0, SRC_W - 1), clamp(pos(1, n) + iy, 0, SRC_H - 1)));
        // FKL's ASYMMETRIC bilinear: source = pixel * factor in float; the second neighbours clamped to the crop
        Expr src_x = cast<float>(x) * 1.25f, src_y = cast<float>(y) * 1.25f;
        Expr x1 = cast<int>(floor(src_x)), y1 = cast<int>(floor(src_y));
        Expr x2 = x1 + 1, y2 = y1 + 1;
        Expr x2_read = min(x2, CROP - 1), y2_read = min(y2, CROP - 1);
        Expr w00 = (cast<float>(x2) - src_x) * (cast<float>(y2) - src_y), w10 = (src_x - cast<float>(x1)) * (cast<float>(y2) - src_y);
        Expr w01 = (cast<float>(x2) - src_x) * (src_y - cast<float>(y1)), w11 = (src_x - cast<float>(x1)) * (src_y - cast<float>(y1));
        // the resized value of source channel ic, the four products in FKL's order (a Func with Halide's default schedule: inlined)
        Func resized("resized");
        resized(ic, x, y, n) = (in(ic, x1, y1, n) * w00) + (in(ic, x2_read, y1, n) * w10) + (in(ic, x1, y2_read, n) * w01) + (in(ic, x2_read, y2_read, n) * w11);
        // RGB to BGR (output channel c is source channel 2 - c), then * alpha, - sub, / div of the output channel
        out(x, y, c, n) = mux(c, {((resized(2, x, y, n) * ALPHA) - SUBV[0]) / DIVV[0], ((resized(1, x, y, n) * ALPHA) - SUBV[1]) / DIVV[1],
                                  ((resized(0, x, y, n) * ALPHA) - SUBV[2]) / DIVV[2]});
        // the schedule: GPU lesson 12's (the channels innermost, bounded and unrolled; 8 x 8 tiles of x and y on the GPU), plus the crops as
        // the third block dimension (one kernel per call)
        out.reorder(c, x, y, n).bound(c, 0, 3).unroll(c);
        if (gpu) out.gpu_tile(x, y, xo, yo, xi, yi, 8, 8).gpu_blocks(n);
    }
};
}  // namespace

int launch() {
    try {
        validateList("E21_ONLY", {"halide"});
        validateList("E21_CROPS", {"10", "150"});
        const bool testCpu = std::getenv("E21_TEST_CPU") != nullptr && std::getenv("E21_TEST_CPU")[0] == '1';
        if (const char* stmt = std::getenv("E21_HALIDE_STMT")) {   // CPU only: the CUDA pipeline's lowered statement and assembly
            HalideRow row(true);
            const Halide::Target t(TARGET);
            row.out.compile_to_lowered_stmt(std::string(stmt) + ".stmt", {row.frame, row.pos}, Halide::Text, t);
            row.out.compile_to_assembly(std::string(stmt) + ".s", {row.frame, row.pos}, "e21_halide", t);
            std::cout << "E21 Halide row: lowered statement and assembly written for " << t.to_string() << std::endl;
            return 0;
        }
        const char* framePath = std::getenv("E21_FRAME");
        if (framePath == nullptr) throw std::runtime_error("E21_FRAME (the frame file of the run) is not set");
        const std::array<std::vector<Pos>, 3> P = positionSets();   // before any GPU call
        std::string frameSha;
        const std::vector<unsigned char> frameBytes = readFrame(framePath, frameSha);
        const char* dumpDir = std::getenv("E21_DUMP_DIR");
        const bool timing = dumpDir == nullptr && !(std::getenv("E21_NO_TIMING") != nullptr && std::getenv("E21_NO_TIMING")[0] == '1');

        // ---- The row: algorithm and schedule, then Halide's JIT compiles it for the target, before the first call
        HalideRow row(!testCpu);
        const Halide::Target target = testCpu ? Halide::get_host_target() : Halide::Target(TARGET);
        const std::string schedule = std::string("out.reorder(c, x, y, n).bound(c, 0, 3).unroll(c)") +
                                     (testCpu ? " (CPU TEST: no GPU part)" : "; out.gpu_tile(x, y, xo, yo, xi, yi, 8, 8).gpu_blocks(n)");
        const auto c0 = Clock::now();
        row.out.compile_jit(target);
        const double compileMs = microseconds(c0, Clock::now()) / 1000.0;

        // ---- The row's data, made once before the timing: its copy of the frame on the device
        Halide::Buffer<uint8_t> frameBuf(3, SRC_W, SRC_H);
        std::memcpy(frameBuf.data(), frameBytes.data(), frameBytes.size());   // (c, x, y) with c innermost is the frame's byte order
        frameBuf.set_host_dirty();   // written through data(): copy_to_device copies a host-dirty buffer only
        if (!testCpu) halideCheck(frameBuf.copy_to_device(Halide::DeviceAPI::CUDA, target), "copy_to_device of the frame");
        row.frame.set(frameBuf);

        const std::string notes = std::string("E21 cross-library pre-processing, the Halide row (cross-library/e21_halide.cpp); frame ") + framePath + " sha256 " + frameSha +
                                  " (E4's seeded noise, verified byte for byte); positions P0 = E20's table, P1 = P0 + (" + std::to_string(SHIFT_X) + ", " + std::to_string(SHIFT_Y) +
                                  "), the first call at every N on P2 = P0 + (" + std::to_string(FIRST_X) + ", " + std::to_string(FIRST_Y) + ") (not checked, not timed); Halide " +
                                  std::to_string(HALIDE_VERSION_MAJOR) + "." + std::to_string(HALIDE_VERSION_MINOR) + "." + std::to_string(HALIDE_VERSION_PATCH) + " (" + E21_HALIDE_DIR +
                                  "), JIT (Func::compile_jit, then Func::realize into the output buffer), target " + target.to_string() + ", schedule " + schedule +
                                  "; whole_call: host steady clock around one call (the positions written, realize) plus the output's device_sync, " + std::to_string(TIMED_CALLS) +
                                  " calls alternating P0 and P1 after at least " + std::to_string(static_cast<int>(WARM_UP_MS)) + " ms of untimed calls; NVTX range per timed call pushed "
                                  "before the clock and popped after it" + (timing ? "" : "; NOT TIMED (check pass or checks only)") +
                                  (testCpu ? "; CPU TEST: host target, no GPU, NOT A RESULT" : "");
        fklb::CsvWriter checks("e21_halide_checks.csv", "E21 cross-library pre-processing: the checks of the Halide row",
                               {"n", "positions", "row", "sampling", "max_abs_diff_own_reference", "tolerance", "ok", "max_abs_diff_other_sampling"}, notes);
        fklb::CsvWriter compiles("e21_halide_compiles.csv", "E21 cross-library pre-processing: the Halide row's JIT compilation",
                                 {"n", "event", "compile_jit_ms", "target"}, notes);
        fklb::CsvWriter timingCsv("e21_halide_timing.csv", "E21 cross-library pre-processing: whole_call of the Halide row",
                                  {"n", "row", "pair", "sampling", "timed_calls", "mean_us", "min_us", "max_us", "warmup_calls", "warmup_ms",
                                   "compile_jit_again_ms_after_timing", "recompiled_during_timing", "intermediate_bytes"},
                                  notes);
        fklb::CsvWriter calls("e21_halide_calls.csv", "E21 cross-library pre-processing: every timed call of the Halide row", {"n", "row", "call", "positions", "whole_call_us"}, notes);
        fklb::RepetitionsCsv repetitions("e21_halide_repetitions.csv", "table3", "the timed calls of e21_halide_calls.csv; " + notes);
        std::unique_ptr<fklb::CsvWriter> dump;
        if (dumpDir != nullptr) {
            dump = std::make_unique<fklb::CsvWriter>("e21_halide_dump.csv", "E21 cross-library pre-processing: the check pass's outputs of the Halide row",
                                                     std::initializer_list<const char*>{"n", "positions", "row", "sampling", "pair", "file", "bytes", "sha256"}, notes);
        }
        compiles.row("-", "compile_jit before the first call", compileMs, target.to_string());
        compiles.flush();
        std::cout << "halide: compile_jit " << compileMs << " ms for " << target.to_string() << std::endl;

        bool ok = true;
        for (const int N : CROP_COUNTS) {
            if (!listed("E21_CROPS", std::to_string(N)) || !listed("E21_ONLY", "halide")) continue;
            // the output (x, y, c, n): the N x 3 x 224 x 224 planes, allocated on the device once per N; the positions (2, N)
            Halide::Buffer<float> outBuf(OUT, OUT, 3, N);
            if (!testCpu) halideCheck(outBuf.device_malloc(Halide::DeviceAPI::CUDA, target), "device_malloc of the output");
            Halide::Buffer<int32_t> posBuf(2, N);
            row.pos.set(posBuf);
            // the timed call: the positions written from the host integers (Halide copies them to the device inside realize), then realize
            const auto call = [&](const std::vector<Pos>& p) {
                for (int i = 0; i < N; ++i) {
                    posBuf(0, i) = p[i].x;
                    posBuf(1, i) = p[i].y;
                }
                row.out.realize(outBuf, target);
            };
            const auto sync = [&]() { halideCheck(outBuf.device_sync(), "device_sync of the output"); };

            // ---- The first call at this N: P2, not checked and not timed
            call(std::vector<Pos>(P[2].begin(), P[2].begin() + N));
            sync();

            // ---- The checks, P0 and P1
            for (int s = 0; s < 2; ++s) {
                const std::vector<Pos> pos(P[s].begin(), P[s].begin() + N);
                const std::vector<double> refAsym = reference(frameBytes, pos, N, fklb::ResizeSampling::ASYMMETRIC);
                const std::vector<double> refHalf = reference(frameBytes, pos, N, fklb::ResizeSampling::HALF_PIXEL);
                if (!testCpu) halideCheck(outBuf.copy_to_host(), "copy_to_host of the previous output");   // the device copy is the current one
                outBuf.fill(std::numeric_limits<float>::quiet_NaN());   // on the host, then to the device: the output starts as NaN
                if (!testCpu) halideCheck(outBuf.copy_to_device(Halide::DeviceAPI::CUDA, target), "copy_to_device of the NaN output");
                call(pos);
                sync();
                if (!testCpu) halideCheck(outBuf.copy_to_host(), "copy_to_host of the output");
                const double eOwn = maxAbsDiff(outBuf.data(), refAsym), eOther = maxAbsDiff(outBuf.data(), refHalf);
                const bool pass = eOwn <= TOLERANCE;
                ok = ok && pass;
                checks.row(N, s, "halide", "ASYMMETRIC", eOwn, TOLERANCE, pass ? "yes" : "no", eOther);
                checks.flush();
                std::cout << "N " << N << " P" << s << "  halide (ASYMMETRIC): max |output - reference| " << eOwn << (pass ? "" : "  EXCEEDS the tolerance")
                          << ", vs the other sampling " << eOther << std::endl;
                if (dump) {
                    const std::string file = std::string(dumpDir) + "/halide_N" + std::to_string(N) + "_P" + std::to_string(s) + ".f32";
                    if (fileExists(file)) throw std::runtime_error(file + " exists: nothing is overwritten");
                    const size_t bytes = outBuf.size_in_bytes();
                    std::ofstream o(file, std::ios::binary);
                    o.write(reinterpret_cast<const char*>(outBuf.data()), static_cast<std::streamsize>(bytes));
                    o.close();
                    if (!o) throw std::runtime_error("cannot write " + file);
                    dump->row(N, s, "halide", "ASYMMETRIC", "fkl", file, bytes, fklb::sha256File(file));
                    dump->flush();
                }
            }
            if (!ok) break;   // a failed check stops the program before any timing
            if (!timing) continue;

            // ---- The timing: warm-up then TIMED_CALLS calls, alternating P0 and P1
            const std::array<std::vector<Pos>, 2> pos = {std::vector<Pos>(P[0].begin(), P[0].begin() + N), std::vector<Pos>(P[1].begin(), P[1].begin() + N)};
            int warmCalls = 0;
            const auto w0 = Clock::now();
            while (microseconds(w0, Clock::now()) < WARM_UP_MS * 1000.0) {
                call(pos[warmCalls % 2]);
                sync();
                ++warmCalls;
            }
            const double warmMs = microseconds(w0, Clock::now()) / 1000.0;
            double sum = 0, mn = 1e300, mx = 0;
            std::vector<double> repetitionMs;
            for (int k = 0; k < TIMED_CALLS; ++k) {
                const int s = k % 2;
                const std::string range = "call:halide:" + std::to_string(N) + ":P" + std::to_string(s);
                nvtxRangePushA(range.c_str());   // before the clock starts
                const auto t0 = Clock::now();
                call(pos[s]);
                const int st = outBuf.device_sync();
                const auto t1 = Clock::now();
                nvtxRangePop();                  // after the clock stops
                halideCheck(st, "device_sync of the output");
                const double us = microseconds(t0, t1);
                sum += us;
                mn = std::min(mn, us);
                mx = std::max(mx, us);
                calls.row(N, "halide", k, s, us);
                repetitionMs.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            }
            calls.flush();
            repetitions.alone(std::to_string(N), "halide", repetitionMs);
            const auto a0 = Clock::now();
            row.out.compile_jit(target);   // the same target: Halide reuses the compiled module
            const double againMs = microseconds(a0, Clock::now()) / 1000.0;
            compiles.row(N, "compile_jit again after the timing", againMs, target.to_string());
            compiles.flush();
            timingCsv.row(N, "halide", "fkl", "ASYMMETRIC", TIMED_CALLS, sum / TIMED_CALLS, mn, mx, warmCalls, warmMs, againMs,
                          "- (nsys: api_module_loads per timed call)", 0);
            timingCsv.flush();
            std::cout << "N " << N << "  halide: whole_call mean " << sum / TIMED_CALLS << " us (min " << mn << ", max " << mx << "), after " << warmCalls
                      << " warm-up calls in " << warmMs << " ms" << std::endl;
        }
        if (!ok) {
            std::cerr << "CHECK FAILED: the Halide row exceeds the tolerance against its reference (e21_halide_checks.csv)" << std::endl;
            return 1;
        }
        std::cout << "E21 Halide row: checks passed" << (timing ? ", timing done" : "") << std::endl;
        return 0;
    } catch (const Halide::Error& e) {   // Halide's errors are no std::exception
        throw std::runtime_error(std::string("Halide error: ") + e.what());
    }
}
