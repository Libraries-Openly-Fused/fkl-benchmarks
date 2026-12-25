// Scratch test, part of no repository: LAUNCHES launches in a row, without a synchronization between them, of a kernel whose by-value argument
// is N_BYTES bytes. Launch k gets its own first and last element and writes them to its own slot; the host checks every slot at the end.
#include <hip/hip_runtime.h>

#include <cstdio>

#ifndef N_BYTES
#error "define N_BYTES"
#endif
#ifndef LAUNCHES
#define LAUNCHES 4
#endif

constexpr unsigned long long kBytes = N_BYTES;
static_assert(kBytes % sizeof(unsigned int) == 0, "N_BYTES must be a multiple of 4");
constexpr unsigned long long kWords = kBytes / sizeof(unsigned int);
constexpr int kLaunches = LAUNCHES;

struct Big {
    unsigned int v[kWords];
};

__global__ void readFirstLast(Big arg, unsigned int* out, int slot) {
    out[2 * slot] = arg.v[0];
    out[2 * slot + 1] = arg.v[kWords - 1];
}

static Big host;

int main() {
    unsigned int* dout = nullptr;
    if (hipMalloc(&dout, 2 * kLaunches * sizeof(unsigned int)) != hipSuccess ||
        hipMemset(dout, 0, 2 * kLaunches * sizeof(unsigned int)) != hipSuccess) {
        std::printf("setup failed\n");
        return 2;
    }
    unsigned int want[2 * kLaunches];
    int launchErrors = 0;
    for (int k = 0; k < kLaunches; ++k) {
        host.v[0] = 1000u + static_cast<unsigned int>(k);
        host.v[kWords - 1] = 2000000u + static_cast<unsigned int>(k);
        want[2 * k] = host.v[0];
        want[2 * k + 1] = host.v[kWords - 1];
        readFirstLast<<<1, 1>>>(host, dout, k);
        if (hipGetLastError() != hipSuccess) {
            ++launchErrors;
        }
    }
    const hipError_t sync = hipDeviceSynchronize();
    unsigned int got[2 * kLaunches];
    const hipError_t copy = hipMemcpy(got, dout, sizeof(got), hipMemcpyDeviceToHost);
    int wrong = 0;
    for (int i = 0; i < 2 * kLaunches; ++i) {
        wrong += got[i] != want[i];
    }
    std::printf("N_BYTES=%llu LAUNCHES=%d launch errors %d, sync=%d (%s), copy=%d, wrong slots %d: %s\n", kBytes, kLaunches, launchErrors,
                static_cast<int>(sync), hipGetErrorString(sync), static_cast<int>(copy), wrong,
                (launchErrors == 0 && sync == hipSuccess && copy == hipSuccess && wrong == 0) ? "ALL RIGHT" : "FAILED");
    const hipError_t release = hipFree(dout);
    return (launchErrors == 0 && sync == hipSuccess && copy == hipSuccess && wrong == 0 && release == hipSuccess) ? 0 : 1;
}
