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

// Compiles the graphs of E16's MIGraphX rows (e16_rocm_migraphx_graphs.h) into files, which e16_attention_rocm loads: nothing is compiled during a timed start. One process per graph:
//   e16_rocm_migraphx_compile <folder> <bf16|fp16|fp8|int8kv|fp8kv> <D> <S> <BH> <none|matrix|kvcache> <own|tuned|inputfusion> [affine <a> <b> | scales <Q x K> <V>] [print]
// A file that exists is not made again. attention-rocm/compile_migraphx.py has all of them.
#include "e16_rocm_migraphx_graphs.h"

#include <iostream>

int main(int argc, char** argv) try {
    const std::vector<std::string> w(argv, argv + argc);
    if (argc < 8) { std::cerr << "see the first lines of e16_rocm_migraphx_compile.cpp" << std::endl; return 2; }
    const auto place = [](const std::string& word, const std::vector<std::string>& list) {
        for (size_t i = 0; i < list.size(); ++i) { if (list[i] == word) { return static_cast<int>(i); } }
        throw std::runtime_error("unknown word " + word);
    };
    e16::GraphPlan g{static_cast<e16::GraphPlan::Kind>(place(w[2], {"bf16", "fp16", "fp8", "int8kv", "fp8kv"})), std::stoul(w[3]), std::stoul(w[4]), std::stoul(w[5]),
                     static_cast<e16::GraphPlan::Mask>(place(w[6], {"none", "matrix", "kvcache"})), false, 1.f, 0.f, 1.f, 1.f, static_cast<e16::GraphPlan::Compiled>(place(w[7], {"own", "tuned", "inputfusion"}))};
    bool print = false;
    for (size_t i = 8; i < w.size(); ++i) {
        if (w[i] == "affine") { g.affine = true; g.a = std::stof(w.at(i + 1)); g.b = std::stof(w.at(i + 2)); i += 2; }
        else if (w[i] == "scales") { g.scoreScale = std::stof(w.at(i + 1)); g.outputScale = std::stof(w.at(i + 2)); i += 2; }
        else { print = place(w[i], {"print"}) == 0; }
    }
    const std::string file = w[1] + "/" + g.file();
    if (std::ifstream(file)) { std::cout << "there is " << file << std::endl; return 0; }
    const migraphx::program p = e16::compiledGraph(g);
    if (print) { p.print(); }
    migraphx::save(p, (file + ".part").c_str());
    if (std::rename((file + ".part").c_str(), file.c_str()) != 0) { throw std::runtime_error("cannot write " + file); }
    std::cout << "made " << file << std::endl;
    return 0;
} catch (const std::exception& e) {
    std::cerr << "stopped: " << e.what() << std::endl;
    return 1;
}
