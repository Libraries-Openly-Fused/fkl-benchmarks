// Third calibration (E21-OCC), as the second but the clock is polled rarely (sleeps between the reads): each wave spins 5 ms on the wall clock and stores its own start, end and HW_ID1 (host memory, one store at the end).
// usage: occ_calib2 <probe|full> <waves.csv>. probe: 20 launches of 8 waves. full: 20 launches each of 896, 448, 224 and 8 waves.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e_)); std::exit(1); } } while (0)
struct Rec { unsigned long long t0, t1; unsigned hw, pad; };
__global__ void spinRec(const unsigned long long ticks, Rec* const out) {
    const unsigned long long t0 = wall_clock64();
    const unsigned hw = __builtin_amdgcn_s_getreg(23 | (31 << 11));   // HW_ID1, 32 bits
    unsigned long long t1 = t0;
    while (t1 - t0 < ticks) { for (int i = 0; i < 64; ++i) __builtin_amdgcn_s_sleep(127); t1 = wall_clock64(); }
    if (threadIdx.x % 32 == 0) { Rec* const r = out + blockIdx.x * 8 + threadIdx.x / 32; r->t0 = t0; r->t1 = t1; r->hw = hw; }
}
int main(int argc, char** argv) {
    if (argc != 3) return 2;
    const bool probe = std::strcmp(argv[1], "probe") == 0;
    int kHz = 0; CHECK(hipDeviceGetAttribute(&kHz, hipDeviceAttributeWallClockRate, 0));
    Rec* buf = nullptr; CHECK(hipHostMalloc(reinterpret_cast<void**>(&buf), 896 * sizeof(Rec), hipHostMallocCoherent));
    Rec* all = static_cast<Rec*>(std::calloc(80 * 896, sizeof(Rec)));
    const int waves[] = {8, 896, 448, 224}; int l = 0, count[80];
    for (int c = 0; c < (probe ? 1 : 4); ++c) for (int k = 0; k < 20; ++k, ++l) {
        std::memset(buf, 0, 896 * sizeof(Rec));
        spinRec<<<waves[c] / 8, 256>>>(5ull * kHz, buf); CHECK(hipGetLastError()); CHECK(hipDeviceSynchronize());
        std::memcpy(all + l * 896, buf, waves[c] * sizeof(Rec)); count[l] = waves[c];
    }
    FILE* f = std::fopen(argv[2], "w"); if (!f) return 3;
    std::fprintf(f, "launch,waves,wave,t0,t1,hw_id1,clock_khz\n");
    for (int i = 0; i < l; ++i) for (int w = 0; w < count[i]; ++w) { const Rec& r = all[i * 896 + w]; std::fprintf(f, "%d,%d,%d,%llu,%llu,%u,%d\n", i + 1, count[i], w, r.t0, r.t1, r.hw, kHz); }
    std::fclose(f); std::puts("done"); return 0;
}
