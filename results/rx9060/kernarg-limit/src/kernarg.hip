// Scratch test, part of no repository: does a HIP kernel whose by-value argument is N_BYTES bytes compile, launch, and see its argument?
// The kernel copies the first and the last element of the argument to a device buffer; the host checks both.
#include <hip/hip_runtime.h>

#include <cstdio>

#ifndef N_BYTES
#error "define N_BYTES"
#endif

constexpr unsigned long long kBytes = N_BYTES;
static_assert(kBytes % sizeof(unsigned int) == 0, "N_BYTES must be a multiple of 4");
constexpr unsigned long long kWords = kBytes / sizeof(unsigned int);

struct Big {
    unsigned int v[kWords];
};
static_assert(sizeof(Big) == kBytes, "no padding");

__global__ void readFirstLast(Big arg, unsigned int* out) {
    out[0] = arg.v[0];
    out[1] = arg.v[kWords - 1];
}

static Big host;  // static storage: the host stack is not involved

int main() {
    for (unsigned long long i = 0; i < kWords; ++i) {
        host.v[i] = static_cast<unsigned int>(i * 2654435761ull + 12345u);
    }
    const unsigned int want0 = host.v[0];
    const unsigned int want1 = host.v[kWords - 1];
    unsigned int* dout = nullptr;
    const hipError_t alloc = hipMalloc(&dout, 2 * sizeof(unsigned int));
    const hipError_t zero = hipMemset(dout, 0, 2 * sizeof(unsigned int));
    if (alloc != hipSuccess || zero != hipSuccess) {
        std::printf("N_BYTES=%llu setup failed: hipMalloc %d, hipMemset %d\n", kBytes, static_cast<int>(alloc), static_cast<int>(zero));
        return 2;
    }
    readFirstLast<<<1, 1>>>(host, dout);
    const hipError_t launch = hipGetLastError();
    const hipError_t sync = hipDeviceSynchronize();
    unsigned int got[2] = {0u, 0u};
    const hipError_t copy = hipMemcpy(got, dout, sizeof(got), hipMemcpyDeviceToHost);
    const bool right = got[0] == want0 && got[1] == want1;
    std::printf("N_BYTES=%llu sizeof(Big)=%zu launch=%d (%s) sync=%d (%s) copy=%d first=%u want %u, last=%u want %u: values %s\n", kBytes,
                sizeof(Big), static_cast<int>(launch), hipGetErrorString(launch), static_cast<int>(sync), hipGetErrorString(sync),
                static_cast<int>(copy), got[0], want0, got[1], want1, right ? "RIGHT" : "WRONG");
    const hipError_t release = hipFree(dout);
    return (launch == hipSuccess && sync == hipSuccess && copy == hipSuccess && release == hipSuccess && right) ? 0 : 1;
}
