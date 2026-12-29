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

// E16 on AMD GPUs, the rows of Triton: kernels that Triton compiled before (attention-rocm/compile_triton.py, compile_aiter.py) and that this program loads and starts, with the arguments that Triton's own
// launcher gives them. So no Python is in the timed calls, as it is in the Triton rows on NVIDIA GPUs (pytorch-attention/e16_baselines.py): that can only make these rows faster.
//   triton, triton_fp16, triton_fp8     E16's kernel (triton/e16_fused_attention_fwd.py), compiled for this GPU with every plan of its autotuner (24 per head dimension and mask); the row has the fastest one of
//                                       the pass before the timed starts (E16_PLAN_CHOICES). fp8: the kernel knows no scales, so the scales of Q and K are in the scale of the scores, and its output times the
//                                       scale of V is compared with the reference
//   aiter_triton, *_fp16, *_fp8         the Triton kernel of AMD's aiter library (what flash-attention's Triton back-end calls on AMD GPUs), with the tile that aiter chooses itself
#include "e16_rocm_rows.h"

#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>

namespace e16 {
namespace {

struct Module {   // a code object, for the life of its rows
    hipModule_t module{nullptr};
    hipFunction_t function{nullptr};
    Module(const std::string& file, const char* kernel) {
        FKLB_HIP_CHECK(hipModuleLoad(&module, file.c_str()));
        FKLB_HIP_CHECK(hipModuleGetFunction(&function, module, kernel));
    }
    ~Module() { (void)hipModuleUnload(module); }
    Module(const Module&) = delete;
    Module& operator=(const Module&) = delete;
};

template <size_t BYTES>
struct Arguments {
    alignas(8) char bytes[BYTES]{};
    size_t size{0};
    template <typename T>
    void add(const T& value) {
        size = (size + sizeof(T) - 1) / sizeof(T) * sizeof(T);
        if (size + sizeof(T) > BYTES) { throw std::runtime_error("too many arguments"); }
        std::memcpy(bytes + size, &value, sizeof(T));
        size += sizeof(T);
    }
};

struct Format { Inputs inputs; const char *suffix, *key; const void *q, *k, *v; float scoreScale, outputScale; };

// index.txt of compile_triton.py: format, head dimension, causal, plan, BLOCK_M, warps, shared memory, file
void addE16Kernel(const Buffers& x, const Format& f, std::vector<Row>& rows) {
    const std::string row = std::string("triton") + f.suffix, folder = kernelDir() + "/triton/";
    const std::string chosen = allPlans() ? "" : chosenPlan(row, x.pt);
    std::ifstream index(folder + "index.txt");
    std::string line, key, plan, file;
    size_t added = 0;
    while (std::getline(index, line)) {
        std::istringstream words(line);
        int d = 0, causal = 0, blockM = 0, warps = 0, shared = 0;
        words >> key >> d >> causal >> plan >> blockM >> warps >> shared >> file;
        if (!words) { throw std::runtime_error(folder + "index.txt: " + line); }
        if (key != f.key || d != x.pt.d || causal != static_cast<int>(x.pt.causal) || (!allPlans() && plan != chosen) || shared > 65536) { continue; }   // 65536 B: a work group has no more
        const auto kernel = std::make_shared<Module>(folder + file, "_attn_fwd");
        const Point pt = x.pt;
        const hipStream_t stream = x.stream;
        const void *q = f.q, *k = f.k, *v = f.v, *o = x.o;
        const float scale = f.scoreScale / std::sqrt(static_cast<float>(pt.d));
        rows.push_back(makeRow(stream, row + (allPlans() ? "@" + plan : ""), f.inputs, "E16's Triton kernel; plan " + plan,
            [=] {
                Arguments<128> a;
                for (const void* p : {q, k, v, o}) { a.add(p); }
                a.add(scale);
                for (int t = 0; t < 4; ++t) { a.add(pt.seq * pt.d); a.add(pt.d); }   // the strides of a head and of a query
                a.add(pt.seq);
                a.add(static_cast<void*>(nullptr));   // Triton's two hidden arguments
                a.add(static_cast<void*>(nullptr));
                return a;
            },
            [=](const Arguments<128>& a) {
                size_t size = a.size;
                void* extra[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, const_cast<char*>(a.bytes), HIP_LAUNCH_PARAM_BUFFER_SIZE, &size, HIP_LAUNCH_PARAM_END};
                FKLB_HIP_CHECK(hipModuleLaunchKernel(kernel->function, (pt.seq + blockM - 1) / blockM, pt.bh, 1, 32 * warps, 1, 1, shared, stream, nullptr, extra));
            }));
        rows.back().fp16 = f.inputs == Inputs::FP16;
        rows.back().factor = f.outputScale;
        ++added;
    }
    if (added == 0) {
        Row r;
        r.name = row;
        r.inputs = f.inputs;
        r.refused = "no kernel for the plan '" + chosen + "' in " + folder + "index.txt (E16_KERNEL_DIR, E16_PLAN_CHOICES)";
        rows.push_back(r);
    }
}

// index.txt of compile_aiter.py: format, head dimension, tokens, causal, BLOCK_M, warps, shared memory, file, the number of arguments, and every argument as name:type:value (ptr for a tensor)
void addAiterKernel(const Buffers& x, const Format& f, std::vector<Row>& rows) {
    const std::string folder = kernelDir() + "/aiter/";
    std::ifstream index(folder + "index.txt");
    std::string line, key, file;
    Row missing;
    missing.name = std::string("aiter_triton") + f.suffix;
    missing.inputs = f.inputs;
    missing.refused = "no kernel in " + folder + "index.txt (E16_KERNEL_DIR)";
    while (std::getline(index, line)) {
        std::istringstream words(line);
        int d = 0, s = 0, causal = 0, warps = 0, shared = 0, blockM = 0;
        size_t count = 0;
        words >> key >> d >> s >> causal >> blockM >> warps >> shared >> file >> count;
        if (!words) { throw std::runtime_error(folder + "index.txt: " + line); }
        if (key != f.key || d != x.pt.d || s != x.pt.seq || causal != static_cast<int>(x.pt.causal)) { continue; }
        std::vector<std::string> given(count);
        for (std::string& g : given) { words >> g; }
        const auto kernel = std::make_shared<Module>(folder + file, "attn_fwd");
        // The log-sum output (BH x S fp32) and the scales of Q, K and V, one per head
        const auto more = std::shared_ptr<float>([&] { float* p = nullptr; FKLB_HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&p), (static_cast<size_t>(x.pt.bh) * x.pt.seq + 3 * x.pt.bh) * sizeof(float))); return p; }(),
                                                 [](float* p) { (void)hipFree(p); });
        float* const logSum = more.get();
        float* const scales = logSum + static_cast<size_t>(x.pt.bh) * x.pt.seq;
        std::vector<float> host(3 * x.pt.bh);
        for (int t = 0; t < 3; ++t) { std::fill_n(host.begin() + t * x.pt.bh, x.pt.bh, x.scales[t]); }
        FKLB_HIP_CHECK(hipMemcpy(scales, host.data(), host.size() * sizeof(float), hipMemcpyHostToDevice));
        const Point pt = x.pt;
        const hipStream_t stream = x.stream;
        const std::map<std::string, const void*> tensors{{"Q", f.q}, {"K", f.k}, {"V", f.v}, {"Out", x.o}, {"LSE", logSum}, {"Q_Descale", scales}, {"K_Descale", scales + pt.bh}, {"V_Descale", scales + 2 * pt.bh}};
        struct Argument { char type; const void* pointer; float real; int integer; };
        std::vector<Argument> arguments;
        for (const std::string& g : given) {
            const size_t p = g.find(':'), r = g.find(':', p + 1);
            const std::string name = g.substr(0, p), type = g.substr(p + 1, r - p - 1), value = g.substr(r + 1);
            if (type[0] == '*') { const auto t = tensors.find(name); arguments.push_back({'p', value == "ptr" && t != tensors.end() ? t->second : nullptr, 0.f, 0}); }
            else if (type == "fp32") { arguments.push_back({'f', nullptr, std::stof(value), 0}); }
            else { arguments.push_back({'i', nullptr, 0.f, std::stoi(value)}); }
        }
        rows.push_back(makeRow(stream, missing.name, f.inputs, "aiter's Triton kernel; tile of " + std::to_string(blockM) + " queries; " + std::to_string(warps) + " warps",
            [=] {
                (void)more;
                Arguments<320> a;
                for (const Argument& g : arguments) { if (g.type == 'p') { a.add(g.pointer); } else if (g.type == 'f') { a.add(g.real); } else { a.add(g.integer); } }
                a.add(static_cast<void*>(nullptr));   // Triton's two hidden arguments
                a.add(static_cast<void*>(nullptr));
                return a;
            },
            [=](const Arguments<320>& a) {
                size_t size = a.size;
                void* extra[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, const_cast<char*>(a.bytes), HIP_LAUNCH_PARAM_BUFFER_SIZE, &size, HIP_LAUNCH_PARAM_END};
                FKLB_HIP_CHECK(hipModuleLaunchKernel(kernel->function, 1, (pt.seq + blockM - 1) / blockM, pt.bh, 32 * warps, 1, 1, shared, stream, nullptr, extra));
            }));
        rows.back().fp16 = f.inputs == Inputs::FP16;
        return;
    }
    rows.push_back(missing);
}
}  // namespace

void addTritonRows(const Buffers& x, std::vector<Row>& rows) {
    const Format formats[3] = {{Inputs::BF16, "", "bf16", x.q, x.k, x.v, 1.f, 1.f}, {Inputs::FP16, "_fp16", "fp16", x.qf16, x.kf16, x.vf16, 1.f, 1.f},
                               {Inputs::FP8, "_fp8", "fp8", x.q8, x.k8, x.v8, x.scales[0] * x.scales[1], x.scales[2]}};
    for (const Format& f : formats) {
        addE16Kernel(x, f, rows);
        addAiterKernel(x, f, rows);
    }
}

}  // namespace e16
