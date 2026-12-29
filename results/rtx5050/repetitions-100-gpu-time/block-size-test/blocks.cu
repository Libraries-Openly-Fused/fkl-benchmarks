// SCRATCH: what does CUPTI's added code cost per thread block? One kernel with the same work for the same elements, cut into blocks of 64 to 1,024 threads. blocks <elements> <work> <seconds of warm-up>
// Without E16_GPU_TIME: the block of 100 back-to-back calls between two events, per call. With it: the GPU time of the same calls, from the library of the attention programs (common/gpu_time.h).
#include <common/gpu_time.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define CD(x) do { if ((x) != cudaSuccess) { std::printf("cuda error line %d\n", __LINE__); std::exit(1); } } while (0)
__global__ void work(float* x, const int n, const int k) { const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) { float v = x[i]; for (int j = 0; j < k; ++j) { v = v * 1.0000001f + 1e-7f; } x[i] = v; } }
int main(int, char** v) {
    const int n = std::atoi(v[1]), k = std::atoi(v[2]); const double warm = std::atof(v[3]); constexpr int CALLS = 100, BLOCKS = 20; const bool gpu = fklb::gpuTime.used();
    float* x; CD(cudaMalloc(&x, n * sizeof(float))); CD(cudaMemset(x, 0, n * sizeof(float))); cudaStream_t s; CD(cudaStreamCreate(&s)); cudaEvent_t a, b; CD(cudaEventCreate(&a)); CD(cudaEventCreate(&b));
    for (const int threads : {1024, 64, 512, 128, 256, 256, 128, 512, 64, 1024}) {
        const int grid = (n + threads - 1) / threads; float f = 0;
        const auto calls = [&](const int c) { CD(cudaEventRecord(a, s)); for (int i = 0; i < c; ++i) { work<<<grid, threads, 0, s>>>(x, n, k); } CD(cudaEventRecord(b, s)); CD(cudaEventSynchronize(b)); CD(cudaEventElapsedTime(&f, a, b)); return static_cast<double>(f); };
        CD(cudaStreamSynchronize(s)); if (gpu) { fklb::gpuTime.on(); }
        for (double ms = 0; ms < 1000 * warm;) { ms += calls(CALLS); }
        std::vector<double> t; for (int i = 0; i < BLOCKS; ++i) { if (gpu) { fklb::gpuTime.block(); } t.push_back(calls(CALLS)); }
        if (gpu) { std::string failed, note; fklb::gpuTime.off(CALLS, 3, t, failed, note); if (t.empty()) { std::printf("%s\n", note.c_str()); continue; } }
        double sum = 0; for (const double y : t) { sum += y; }
        std::printf("%s\t%d\t%d\t%.4f\n", gpu ? "gpu" : "whole", threads, grid, 1000 * sum / (BLOCKS * CALLS));
    }
}
