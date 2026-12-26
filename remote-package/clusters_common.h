// What clusters_probe.cu and clusters_multicast.cu share: the cluster instructions, launches in clusters, the test data. From the NVIDIA session's probe1.cu (2026-12-26).
#pragma once
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>

#define CHECK(call) do { const cudaError_t e_ = (call); if (e_ != cudaSuccess) { std::printf("%s:%d %s: %s\n", __FILE__, __LINE__, #call, cudaGetErrorString(e_)); std::exit(1); } } while (0)

// ------------------------------------------------------------------------------------------------ special registers and clocks
#define SPECIAL(name, reg) __device__ __forceinline__ unsigned name() { unsigned v; asm volatile("mov.u32 %0, " reg ";" : "=r"(v)); return v; }
SPECIAL(clusterBlocks, "%%cluster_nctaid.x")
SPECIAL(clusterRank, "%%cluster_ctarank")
SPECIAL(clusterId, "%%clusterid.x")
SPECIAL(multiprocessor, "%%smid")
SPECIAL(multiprocessors, "%%nsmid")
__device__ __forceinline__ long long nowNs() { long long v; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v)); return v; }

// ------------------------------------------------------------------------------------------------ cluster instructions
__device__ __forceinline__ void clusterArrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
__device__ __forceinline__ void clusterWait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
__device__ __forceinline__ void clusterSync() { clusterArrive(); clusterWait(); }
// the address, in the shared memory of the block `rank` of the cluster, of the own shared-memory address `address`
__device__ __forceinline__ unsigned mapped(const unsigned address, const int rank) {
    unsigned d;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(address), "r"(rank));
    return d;
}
__device__ __forceinline__ void storeCluster(const unsigned address, const uint4 v) {
    asm volatile("st.shared::cluster.v4.u32 [%0], {%1, %2, %3, %4};" :: "r"(address), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ uint4 loadCluster(const unsigned address) {
    uint4 v;
    asm volatile("ld.shared::cluster.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(address) : "memory");
    return v;
}
// a store that completes 16 bytes of the transactions that the barrier object `mbar`, of the same block as `address`, expects
__device__ __forceinline__ void storeAsync(const unsigned address, const uint4 v, const unsigned mbar) {
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                 :: "r"(address), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(mbar) : "memory");
}
__device__ __forceinline__ void bulkToBlock(const unsigned dst, const unsigned src, const unsigned bytes, const unsigned mbar) {
    asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(dst), "r"(src), "r"(bytes), "r"(mbar) : "memory");
}
__device__ __forceinline__ void barrierInit(const unsigned mbar, const unsigned count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(mbar), "r"(count) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__device__ __forceinline__ void barrierExpect(const unsigned mbar, const unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(mbar), "r"(bytes) : "memory");
}
__device__ __forceinline__ bool barrierDone(const unsigned mbar, const unsigned parity) {
    unsigned done;
    asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n\tselp.b32 %0, 1, 0, p;\n\t}"
                 : "=r"(done) : "r"(mbar), "r"(parity) : "memory");
    return done != 0;
}
__device__ __forceinline__ void copyAsync(const unsigned dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void copyWait() { asm volatile("cp.async.commit_group;\n\tcp.async.wait_group 0;" ::: "memory"); }

// ------------------------------------------------------------------------------------------------ launch
constexpr int THREADS = 128;
int policy = 0;   // cudaClusterSchedulingPolicy of the launches with clusters: 0 default, 1 spread, 2 load balancing
const char* const POLICY_NAMES[] = {"default", "spread", "load balancing"};

template <typename... Params, typename... Args>
cudaError_t launchClusters(void (*kernel)(Params...), const int blocks, const int cluster, const int smem, Args... args) {
    cudaLaunchConfig_t config = {};
    config.gridDim = dim3(blocks);
    config.blockDim = dim3(THREADS);
    config.dynamicSmemBytes = smem;
    cudaLaunchAttribute attribute[2];
    if (cluster > 0) {   // 0: no cluster attribute at all
        attribute[0].id = cudaLaunchAttributeClusterDimension;
        attribute[0].val.clusterDim.x = cluster;
        attribute[0].val.clusterDim.y = 1;
        attribute[0].val.clusterDim.z = 1;
        attribute[1].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
        attribute[1].val.clusterSchedulingPolicyPreference = static_cast<cudaClusterSchedulingPolicy>(policy);
        config.attrs = attribute;
        config.numAttrs = policy == 0 ? 1 : 2;
    }
    return cudaLaunchKernelEx(&config, kernel, args...);
}
template <typename Kernel>
int activeClusters(Kernel kernel, const int cluster, const int smem, const int threads = THREADS) {
    cudaLaunchConfig_t config = {};
    config.gridDim = dim3(cluster);
    config.blockDim = dim3(threads);
    config.dynamicSmemBytes = smem;
    cudaLaunchAttribute attribute[2];
    attribute[0].id = cudaLaunchAttributeClusterDimension;
    attribute[0].val.clusterDim.x = cluster;
    attribute[0].val.clusterDim.y = 1;
    attribute[0].val.clusterDim.z = 1;
    attribute[1].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
    attribute[1].val.clusterSchedulingPolicyPreference = static_cast<cudaClusterSchedulingPolicy>(policy);
    config.attrs = attribute;
    config.numAttrs = policy == 0 ? 1 : 2;
    int n = -1;
    const cudaError_t e = cudaOccupancyMaxActiveClusters(&n, kernel, &config);
    if (e != cudaSuccess) { (void)cudaGetLastError(); std::printf("[cudaOccupancyMaxActiveClusters: %s] ", cudaGetErrorName(e)); return -1; }
    return n;
}

// ------------------------------------------------------------------------------------------------ data and times
__device__ __forceinline__ uint4 pattern(const unsigned tile, const unsigned piece) {
    return make_uint4(tile * 2654435761u + piece, piece * 40503u + tile, tile ^ (piece << 8), piece + 77u);
}
__global__ void fillTiles(uint4* const data, const unsigned pieces) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < pieces; i += gridDim.x * blockDim.x) { data[i] = pattern(0, i); }
}
double elapsedMs(const cudaEvent_t a, const cudaEvent_t b) { float ms = 0.f; CHECK(cudaEventElapsedTime(&ms, a, b)); return ms; }
int failures = 0;   // checks that failed: the program ends with exit code 1
