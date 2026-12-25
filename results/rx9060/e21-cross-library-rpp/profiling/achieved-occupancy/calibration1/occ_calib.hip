// Calibration of rocprofv3's occupancy counters on gfx1200 (E21-OCC): kernels whose number of resident waves is known. No FKL, no memory
// traffic in the loops. Workgroups of 256 threads = 8 waves (wave32), as the profiled kernels.
//   spinTime: every wave waits a fixed time on the GPU's constant-rate wall clock, so its life does not depend on how many waves share its SIMD
//   spinLoop: every wave runs the same fixed number of dependent ALU steps (its life does depend on it)
// usage: occ_calib <microseconds> <loop iterations>. Each configuration: a warm-up launch, then 5 launches, all of them profiled.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e_)); std::exit(1); } } while (0)

__global__ void spinTime(const unsigned long long ticks) {
    const unsigned long long t0 = wall_clock64();
    while (wall_clock64() - t0 < ticks) {}
}

__global__ void spinLoop(const unsigned iterations, unsigned* const never) {
    unsigned x = threadIdx.x + blockIdx.x * 256u;
    for (unsigned i = 0; i < iterations; ++i) x = x * 1664525u + 1013904223u;
    if (x == 0x12345678u && never != nullptr) *never = x;   // never is null: no store runs, but the loop is not removed
}

int main(int argc, char** argv) {
    const double us = argc > 1 ? std::atof(argv[1]) : 1000.0;
    const unsigned iterations = argc > 2 ? static_cast<unsigned>(std::strtoul(argv[2], nullptr, 10)) : 100000u;
    int kHz = 0;
    CHECK(hipDeviceGetAttribute(&kHz, hipDeviceAttributeWallClockRate, 0));
    const unsigned long long ticks = static_cast<unsigned long long>(us * kHz / 1000.0);
    std::printf("wall clock %d kHz, %g us = %llu ticks, %u iterations\n", kHz, us, ticks, iterations);
    const int waves[] = {896, 448, 224, 8};
    for (const int w : waves) {
        for (int k = 0; k < 6; ++k) {
            spinTime<<<w / 8, 256>>>(ticks);
            CHECK(hipGetLastError());
            CHECK(hipDeviceSynchronize());
        }
        for (int k = 0; k < 6; ++k) {
            spinLoop<<<w / 8, 256>>>(iterations, nullptr);
            CHECK(hipGetLastError());
            CHECK(hipDeviceSynchronize());
        }
    }
    std::puts("done");
    return 0;
}
