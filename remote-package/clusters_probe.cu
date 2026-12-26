// What does this GPU do with thread block clusters? Started by clusters.sh. The NVIDIA session's probe1.cu and probe2.cu (RTX 5050, 2026-12-26) in one program; only the numbers of blocks now
// follow the size of the GPU, and failed checks are counted. The rates are of these small kernels, not of an attention.
//   clusters_probe ask       questions to the driver only: the largest cluster, blocks and clusters active at a time. Launches nothing
//   clusters_probe look      launches clusters without any barrier: the size seen in the kernel, the multiprocessors of the blocks, how many blocks are active at a time
//   clusters_probe barrier   the time of one cluster barrier and of one __syncthreads
//   clusters_probe pass      the ways to give every block of a cluster the whole tile, when each one has a part of it. The last tile of every block is checked
//   clusters_probe rate      the pure rate between the blocks of a cluster, by loads, stores and bulk copies, against the own shared memory and the L2 cache. No check of the data
#include "clusters_common.h"

namespace {
// ------------------------------------------------------------------------------------------------ ask and look
struct Seen { unsigned size, rank, cluster, sm, sms; long long start, end; };

__global__ void look(Seen* const seen, const int spinNs) {
    const long long start = nowNs();
    while (nowNs() - start < spinNs) {}
    if (threadIdx.x == 0) {
        Seen s;
        s.size = clusterBlocks(); s.rank = clusterRank(); s.cluster = clusterId(); s.sm = multiprocessor(); s.sms = multiprocessors();
        s.start = start; s.end = nowNs();
        seen[blockIdx.x] = s;
    }
}

void ask() {
    int sms = 0;
    CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, 0));
    int limit = 0;
    CHECK(cudaDeviceGetAttribute(&limit, cudaDevAttrKernelExecTimeout, 0));
    std::printf("%s, compute capability %d.%d, %d multiprocessors, L2 %d KiB, shared memory %zu B per multiprocessor, %zu B per block, time limit for kernels: %d\n",
                prop.name, prop.major, prop.minor, sms, static_cast<int>(prop.l2CacheSize / 1024), static_cast<size_t>(prop.sharedMemPerMultiprocessor),
                static_cast<size_t>(prop.sharedMemPerBlockOptin), limit);
    CHECK(cudaFuncSetAttribute(look, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304));
    for (policy = 0; policy < 3; ++policy)
    for (const int threads : {128, 256}) {
        for (const int smem : {0, 12288, 16384, 24576, 32768, 49152, 65536, 98304}) {
            cudaLaunchConfig_t config = {};
            config.gridDim = dim3(8); config.blockDim = dim3(threads); config.dynamicSmemBytes = smem;
            int largest = 0, blocks = 0;
            CHECK(cudaOccupancyMaxPotentialClusterSize(&largest, look, &config));
            CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, look, threads, smem));
            std::printf("policy %-14s %d threads, %6d B shared: largest cluster %d; %d blocks per multiprocessor = %3d blocks; active clusters of 1: %3d, of 2: %3d, of 4: %3d, of 8: %3d\n",
                        POLICY_NAMES[policy], threads, smem, largest, blocks, blocks * sms, activeClusters(look, 1, smem, threads), activeClusters(look, 2, smem, threads),
                        activeClusters(look, 4, smem, threads), activeClusters(look, 8, smem, threads));
        }
    }
}

void lookAll() {
    CHECK(cudaFuncSetAttribute(look, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304));
    int sms = 0;
    CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    const int BLOCKS = 48 * sms;   // several waves, with any number of blocks per multiprocessor
    Seen* device = nullptr;
    CHECK(cudaMalloc(&device, BLOCKS * sizeof(Seen)));
    std::vector<Seen> seen(BLOCKS);
    for (policy = 0; policy < 3; ++policy)
    for (const int smem : {24576, 49152}) {
        for (const int cluster : {0, 1, 2, 4, 8}) {
            CHECK(cudaMemset(device, 0xff, BLOCKS * sizeof(Seen)));
            const cudaError_t e = launchClusters(look, BLOCKS, cluster, smem, device, 50000);
            if (e != cudaSuccess) { (void)cudaGetLastError(); std::printf("cluster %d: %s\n", cluster, cudaGetErrorName(e)); continue; }
            CHECK(cudaDeviceSynchronize());
            CHECK(cudaMemcpy(seen.data(), device, BLOCKS * sizeof(Seen), cudaMemcpyDeviceToHost));
            std::map<unsigned, int> sizes;
            std::map<unsigned, std::set<unsigned>> smsOf;
            std::set<unsigned> sms;
            std::vector<std::pair<long long, int>> events;
            for (const Seen& s : seen) {
                ++sizes[s.size]; smsOf[s.cluster].insert(s.sm); sms.insert(s.sm);
                events.push_back({s.start, 1}); events.push_back({s.end, -1});
            }
            std::sort(events.begin(), events.end());
            int now = 0, most = 0;
            for (const auto& ev : events) { now += ev.second; most = std::max(most, now); }
            std::map<size_t, int> spread;
            for (const auto& c : smsOf) { ++spread[c.second.size()]; }
            std::printf("policy %-14s %5d B, launched with cluster %d: size seen", POLICY_NAMES[policy], smem, cluster);
            for (const auto& s : sizes) { std::printf(" %u (%d blocks)", s.first, s.second); failures += static_cast<int>(s.first) != std::max(1, cluster); }
            std::printf("; %d blocks active at a time on %zu multiprocessors; multiprocessors per cluster:", most, sms.size());
            for (const auto& s : spread) { std::printf(" %zu (%d clusters)", s.first, s.second); }
            std::printf("\n");
        }
    }
    CHECK(cudaFree(device));
}

// ------------------------------------------------------------------------------------------------ barrier
__global__ void barriers(long long* const cycles, const int iterations, const bool cluster) {
    __syncthreads();
    if (cluster) { clusterSync(); }
    const long long start = clock64();
    if (cluster) {
        for (int i = 0; i < iterations; ++i) { clusterSync(); }
    } else {
        for (int i = 0; i < iterations; ++i) { __syncthreads(); }
    }
    if (threadIdx.x == 0) { cycles[blockIdx.x] = clock64() - start; }
}

void barrierAll() {
    constexpr int ITERATIONS = 2000;
    CHECK(cudaFuncSetAttribute(barriers, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304));
    long long* device = nullptr;
    CHECK(cudaMalloc(&device, 65536 * sizeof(long long)));
    for (const int smem : {24576, 49152}) {
        for (const int cluster : {1, 2, 4, 8}) {
            const int most = activeClusters(barriers, cluster, smem) * cluster;
            if (most <= 0) { std::printf("%5d B, clusters of %d do not form\n", smem, cluster); continue; }
            for (const int blocks : {cluster, most}) {
                for (const bool cl : {false, true}) {
                    CHECK(launchClusters(barriers, blocks, cluster, smem, device, ITERATIONS, cl));
                    CHECK(cudaDeviceSynchronize());
                    std::vector<long long> c(blocks);
                    CHECK(cudaMemcpy(c.data(), device, blocks * sizeof(long long), cudaMemcpyDeviceToHost));
                    std::sort(c.begin(), c.end());
                    std::printf("%5d B, cluster %d, %3d blocks: %s %7.1f cycles (median block)\n", smem, cluster, blocks, cl ? "cluster barrier" : "__syncthreads  ",
                                static_cast<double>(c[blocks / 2]) / ITERATIONS);
                }
            }
        }
    }
    CHECK(cudaFree(device));
}

// ------------------------------------------------------------------------------------------------ pass
// Every block of a cluster of N needs a tile of T bytes per iteration. GLOBAL: each block copies the whole tile from global memory
// (today's way). The others: a block brings 1/N of the tile, or has it already (FROM_GLOBAL false: only the exchange), and passes it.
enum Way { GLOBAL_ALL, GLOBAL_PART, STORE, STORE_ASYNC, BULK, LOAD };
const char* const WAY_NAMES[] = {"global, all of it", "global, 1/N, no exchange", "stores to the others", "async stores to the others", "bulk copies to the others", "loads from the others"};

// tiles of consecutive clusters start at different places of the data; all the blocks of a cluster read the same tiles
template <int WAY, bool FROM_GLOBAL, int N, int T>
__global__ void passTiles(const uint4* const data, const unsigned dataTiles, const int iterations, long long* const cycles, unsigned* const wrong) {
    extern __shared__ char shared[];
    const unsigned base = static_cast<unsigned>(__cvta_generic_to_shared(shared));
    constexpr int PIECES = T / 16;                      // of 16 bytes
    constexpr int PER_THREAD = PIECES / THREADS;        // of the whole tile
    constexpr int PART = PIECES / N;                    // pieces of a part
    constexpr bool CLUSTER = WAY != GLOBAL_ALL && WAY != GLOBAL_PART;
    constexpr bool OBJECT = WAY == STORE_ASYNC || WAY == BULK;
    static_assert(PIECES % THREADS == 0 && PART % THREADS == 0, "whole pieces per thread");
    const int rank = N > 1 ? static_cast<int>(clusterRank()) : 0;
    const int tid = threadIdx.x;
    const unsigned mbar = base + T;
    const unsigned first = (blockIdx.x / N) * 97u;

    if constexpr (OBJECT) {
        if (tid == 0) { barrierInit(mbar, 1); }
    }
    // the own part, for the ways that only exchange
    #pragma unroll
    for (int g = 0; g < PART / THREADS; ++g) {
        const int piece = rank * PART + g * THREADS + tid;
        *reinterpret_cast<uint4*>(shared + piece * 16) = pattern(0, piece);
    }
    __syncthreads();
    if constexpr (CLUSTER) { clusterSync(); }

    bool late = false;
    const long long start = clock64();
    for (int i = 0; i < iterations; ++i) {
        const uint4* const tile = data + static_cast<size_t>((first + i) % dataTiles) * PIECES;
        if constexpr (WAY == GLOBAL_ALL || WAY == GLOBAL_PART) {
            constexpr int GROUPS = WAY == GLOBAL_ALL ? PER_THREAD : PART / THREADS;
            const int from = WAY == GLOBAL_ALL ? 0 : (blockIdx.x % N) * PART;
            #pragma unroll
            for (int g = 0; g < GROUPS; ++g) {
                const int piece = from + g * THREADS + tid;
                copyAsync(base + piece * 16, tile + piece);
            }
            copyWait();
            __syncthreads();
        } else if constexpr (WAY == STORE || WAY == STORE_ASYNC) {
            if constexpr (WAY == STORE_ASYNC) {
                if (tid == 0) { barrierExpect(mbar, T - T / N); }
            }
            uint4 v[PART / THREADS];
            #pragma unroll
            for (int g = 0; g < PART / THREADS; ++g) {
                const int piece = rank * PART + g * THREADS + tid;
                v[g] = FROM_GLOBAL ? tile[piece] : *reinterpret_cast<const uint4*>(shared + piece * 16);
            }
            #pragma unroll
            for (int g = 0; g < PART / THREADS; ++g) {
                const int piece = rank * PART + g * THREADS + tid;
                #pragma unroll
                for (int step = 0; step < N; ++step) {
                    const int to = (rank + step) % N;
                    if (step == 0) {
                        *reinterpret_cast<uint4*>(shared + piece * 16) = v[g];
                    } else if constexpr (WAY == STORE) {
                        storeCluster(mapped(base + piece * 16, to), v[g]);
                    } else {
                        storeAsync(mapped(base + piece * 16, to), v[g], mapped(mbar, to));
                    }
                }
            }
            if constexpr (WAY == STORE_ASYNC) {
                long spins = 0;
                while (!barrierDone(mbar, i & 1)) { if (++spins > 100000000L) { late = true; break; } }
                __syncthreads();
            }
            clusterSync();
        } else if constexpr (WAY == BULK) {
            if constexpr (FROM_GLOBAL) {
                #pragma unroll
                for (int g = 0; g < PART / THREADS; ++g) {
                    const int piece = rank * PART + g * THREADS + tid;
                    copyAsync(base + piece * 16, tile + piece);
                }
                copyWait();
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncthreads();
            if (tid == 0) { barrierExpect(mbar, T - T / N); }
            if (tid > 0 && tid < N) {
                const int to = (rank + tid) % N;
                const unsigned part = base + rank * PART * 16;
                bulkToBlock(mapped(part, to), part, PART * 16, mapped(mbar, to));
            }
            long spins = 0;
            while (!barrierDone(mbar, i & 1)) { if (++spins > 100000000L) { late = true; break; } }
            clusterSync();
        } else {
            if constexpr (FROM_GLOBAL) {
                #pragma unroll
                for (int g = 0; g < PART / THREADS; ++g) {
                    const int piece = rank * PART + g * THREADS + tid;
                    copyAsync(base + piece * 16, tile + piece);
                }
                copyWait();
            }
            clusterSync();
            uint4 v[N][PART / THREADS];
            #pragma unroll
            for (int step = 1; step < N; ++step) {
                const int from = (rank + step) % N;
                #pragma unroll
                for (int g = 0; g < PART / THREADS; ++g) { v[step][g] = loadCluster(mapped(base + (from * PART + g * THREADS + tid) * 16, from)); }
            }
            #pragma unroll
            for (int step = 1; step < N; ++step) {
                const int from = (rank + step) % N;
                #pragma unroll
                for (int g = 0; g < PART / THREADS; ++g) { *reinterpret_cast<uint4*>(shared + (from * PART + g * THREADS + tid) * 16) = v[step][g]; }
            }
            clusterSync();
        }
    }
    const long long end = clock64();
    __syncthreads();
    // the content of the last tile
    unsigned bad = late ? 1000000u : 0u;
    const unsigned last = FROM_GLOBAL || WAY == GLOBAL_ALL || WAY == GLOBAL_PART ? ((first + iterations - 1) % dataTiles) * PIECES : 0u;
    for (int piece = tid; piece < PIECES; piece += THREADS) {
        if (WAY == GLOBAL_PART && piece / PART != static_cast<int>(blockIdx.x % N)) { continue; }
        const uint4 a = *reinterpret_cast<const uint4*>(shared + piece * 16), b = pattern(0, last + piece);
        bad += a.x != b.x || a.y != b.y || a.z != b.z || a.w != b.w;
    }
    if (bad > 0) { atomicAdd(wrong, bad); }
    if (tid == 0) { cycles[blockIdx.x] = end - start; }
    if constexpr (CLUSTER) { clusterSync(); }   // nobody leaves while another block may touch its shared memory
}

template <int WAY, bool FROM_GLOBAL, int N, int T>
void passOne(const uint4* const data, const unsigned dataTiles, long long* const cycles, unsigned* const wrong, const int smem) {
    constexpr auto kernel = passTiles<WAY, FROM_GLOBAL, N, T>;
    CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304));
    const bool clusters = WAY != GLOBAL_ALL && WAY != GLOBAL_PART;
    const int cluster = clusters ? N : 0;
    int sms = 0, perSm = 0;
    CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSm, kernel, THREADS, smem));
    const int active = clusters ? activeClusters(kernel, N, smem) * N : perSm * sms;
    if (active <= 0) { std::printf("N %d, tile %5d B, %s: such clusters do not form\n", N, T, WAY_NAMES[WAY]); return; }
    constexpr int ITERATIONS = 1000;
    cudaEvent_t a, b;
    CHECK(cudaEventCreate(&a));
    CHECK(cudaEventCreate(&b));
    unsigned none = 0, bad = 0;
    CHECK(cudaMemcpy(wrong, &none, sizeof(none), cudaMemcpyHostToDevice));
    // one cluster alone (or N blocks without clusters)
    CHECK(launchClusters(kernel, N, cluster, smem, data, dataTiles, ITERATIONS, cycles, wrong));
    CHECK(cudaDeviceSynchronize());
    std::vector<long long> c(N);
    CHECK(cudaMemcpy(c.data(), cycles, N * sizeof(long long), cudaMemcpyDeviceToHost));
    std::sort(c.begin(), c.end());
    // the whole GPU: four times what is active at a time
    const int blocks = std::max(N, active * 4);
    std::vector<double> ms;
    for (int r = 0; r < 6; ++r) {
        CHECK(cudaEventRecord(a));
        CHECK(launchClusters(kernel, blocks, cluster, smem, data, dataTiles, ITERATIONS, cycles, wrong));
        CHECK(cudaEventRecord(b));
        CHECK(cudaEventSynchronize(b));
        if (r > 0) { ms.push_back(elapsedMs(a, b)); }
    }
    std::sort(ms.begin(), ms.end());
    CHECK(cudaMemcpy(&bad, wrong, sizeof(bad), cudaMemcpyDeviceToHost));
    const double tiles = static_cast<double>(blocks) * ITERATIONS;
    std::printf("N %d, tile %5d B, %-26s %-12s: alone %7.0f cycles per tile; whole GPU (%3d blocks active) %8.2f tiles per us, %7.1f GB/s of tiles; wrong pieces %u\n",
                N, T, WAY_NAMES[WAY], clusters ? (FROM_GLOBAL ? "from global" : "exchange only") : "", static_cast<double>(c[N / 2]) / ITERATIONS, active,
                tiles / (ms[ms.size() / 2] * 1000.0), tiles * T / (ms[ms.size() / 2] * 1e6), bad);
    failures += bad > 0;
    CHECK(cudaEventDestroy(a));
    CHECK(cudaEventDestroy(b));
}

template <int N, int T>
void passN(const uint4* const data, const unsigned dataTiles, long long* const cycles, unsigned* const wrong, const int smem) {
    passOne<GLOBAL_ALL, true, N, T>(data, dataTiles, cycles, wrong, smem);
    passOne<GLOBAL_PART, true, N, T>(data, dataTiles, cycles, wrong, smem);
    passOne<STORE, false, N, T>(data, dataTiles, cycles, wrong, smem);
    passOne<STORE_ASYNC, false, N, T>(data, dataTiles, cycles, wrong, smem);
    passOne<BULK, false, N, T>(data, dataTiles, cycles, wrong, smem);
    passOne<LOAD, false, N, T>(data, dataTiles, cycles, wrong, smem);
    passOne<STORE, true, N, T>(data, dataTiles, cycles, wrong, smem);
    passOne<STORE_ASYNC, true, N, T>(data, dataTiles, cycles, wrong, smem);
    passOne<BULK, true, N, T>(data, dataTiles, cycles, wrong, smem);
    passOne<LOAD, true, N, T>(data, dataTiles, cycles, wrong, smem);
}

void passAll(const size_t megabytes) {
    const size_t bytes = megabytes << 20;
    uint4* data = nullptr;
    long long* cycles = nullptr;
    unsigned* wrong = nullptr;
    CHECK(cudaMalloc(&data, bytes));
    CHECK(cudaMalloc(&cycles, 65536 * sizeof(long long)));
    CHECK(cudaMalloc(&wrong, sizeof(unsigned)));
    fillTiles<<<1024, 256>>>(data, static_cast<unsigned>(bytes / 16));
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    std::printf("data in global memory: %zu MiB\n", megabytes);
    // the kernels's kernels: 24 KiB of shared memory with tiles of 8 KiB (D 64, BKV 64), 48 KiB with tiles of 16 KiB (D 128, BKV 64)
    passN<2, 8192>(data, static_cast<unsigned>(bytes / 8192), cycles, wrong, 24576);
    passN<4, 8192>(data, static_cast<unsigned>(bytes / 8192), cycles, wrong, 24576);
    passN<2, 16384>(data, static_cast<unsigned>(bytes / 16384), cycles, wrong, 49152);
    passN<4, 16384>(data, static_cast<unsigned>(bytes / 16384), cycles, wrong, 49152);
    passN<8, 16384>(data, static_cast<unsigned>(bytes / 16384), cycles, wrong, 49152);
    CHECK(cudaFree(data));
    CHECK(cudaFree(cycles));
    CHECK(cudaFree(wrong));
}

// ------------------------------------------------------------------------------------------------ rate
// AREA bytes of the shared memory of the block `peer` are read (or written) per iteration by the 128 threads, in accesses of WIDTH bytes per thread, then one cluster barrier
constexpr int AREA = 32768;
enum Mode { OWN_LOAD, REMOTE_LOAD, REMOTE_STORE, REMOTE_BULK, GLOBAL_COPY, GLOBAL_LOAD };
const char* const MODE_NAMES[] = {"loads, own shared memory", "loads, other block", "stores, other block", "bulk copies to the other block", "cp.async from global (L2)", "loads from global (L2)"};

template <int WIDTH> __device__ __forceinline__ unsigned loadAs(const unsigned a) {
    if constexpr (WIDTH == 16) { const uint4 v = loadCluster(a); return v.x ^ v.y ^ v.z ^ v.w; }
    else if constexpr (WIDTH == 8) { unsigned x, y; asm volatile("ld.shared::cluster.v2.u32 {%0, %1}, [%2];" : "=r"(x), "=r"(y) : "r"(a) : "memory"); return x ^ y; }
    else { unsigned x; asm volatile("ld.shared::cluster.u32 %0, [%1];" : "=r"(x) : "r"(a) : "memory"); return x; }
}
template <int WIDTH> __device__ __forceinline__ void storeAs(const unsigned a, const unsigned v) {
    if constexpr (WIDTH == 16) { storeCluster(a, make_uint4(v, v, v, v)); }
    else if constexpr (WIDTH == 8) { asm volatile("st.shared::cluster.v2.u32 [%0], {%1, %1};" :: "r"(a), "r"(v) : "memory"); }
    else { asm volatile("st.shared::cluster.u32 [%0], %1;" :: "r"(a), "r"(v) : "memory"); }
}

template <int MODE, int WIDTH>
__global__ void transfer(const uint4* const data, const int iterations, long long* const cycles, unsigned* const sink, unsigned* const sms) {
    extern __shared__ char shared[];
    const unsigned base = static_cast<unsigned>(__cvta_generic_to_shared(shared));
    const unsigned mbar = base + AREA;
    const int n = clusterBlocks(), rank = clusterRank(), tid = threadIdx.x;
    if (tid == 0) { sms[blockIdx.x] = multiprocessor(); if constexpr (MODE == REMOTE_BULK) { barrierInit(mbar, 1); } }
    for (int i = tid; i < AREA / 4; i += THREADS) { reinterpret_cast<unsigned*>(shared)[i] = i; }
    if constexpr (MODE == REMOTE_BULK) { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
    __syncthreads();
    clusterSync();
    unsigned x = 0;
    bool late = false;
    constexpr int PIECES = AREA / (WIDTH * THREADS);   // per thread and iteration
    const long long start = clock64();
    for (int i = 0; i < iterations; ++i) {
        const int peer = MODE == OWN_LOAD ? rank : (rank + 1 + i % (n > 1 ? n - 1 : 1)) % n;
        const unsigned at = mapped(base, peer);
        if constexpr (MODE == OWN_LOAD || MODE == REMOTE_LOAD) {
            for (int g = 0; g < PIECES; g += 8) {
                unsigned v[8];
                #pragma unroll
                for (int u = 0; u < 8; ++u) { v[u] = loadAs<WIDTH>(at + ((g + u) * THREADS + tid) * WIDTH); }
                #pragma unroll
                for (int u = 0; u < 8; ++u) { x ^= v[u]; }
            }
        } else if constexpr (MODE == REMOTE_STORE) {
            for (int g = 0; g < PIECES; g += 8) {
                #pragma unroll
                for (int u = 0; u < 8; ++u) { storeAs<WIDTH>(at + ((g + u) * THREADS + tid) * WIDTH, g + i); }
            }
        } else if constexpr (MODE == REMOTE_BULK) {
            if (tid == 0) { barrierExpect(mbar, AREA / 2); }
            // half of the area is sent to the other half of the peer: 8 copies of 2 KiB
            if (tid < 8) { bulkToBlock(at + AREA / 2 + tid * (AREA / 16), base + tid * (AREA / 16), AREA / 16, mapped(mbar, peer)); }
            long spins = 0;
            while (!barrierDone(mbar, i & 1)) { if (++spins > 100000000L) { late = true; break; } }
        } else {
            const uint4* const from = data + ((blockIdx.x * 7 + i) % 256) * (AREA / 16);
            for (int g = 0; g < AREA / (16 * THREADS); g += 8) {
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    if constexpr (MODE == GLOBAL_COPY) { copyAsync(base + ((g + u) * THREADS + tid) * 16, from + (g + u) * THREADS + tid); }
                    else { const uint4 v = from[(g + u) * THREADS + tid]; x ^= v.x ^ v.y ^ v.z ^ v.w; }
                }
            }
            if constexpr (MODE == GLOBAL_COPY) { copyWait(); }
        }
        clusterSync();
    }
    const long long end = clock64();
    if (x == 0x12345u) { atomicAdd(sink, x); }   // so that the loads are not removed
    if (late) { atomicAdd(sink + 1, 1u); }
    if (tid == 0) { cycles[blockIdx.x] = end - start; }
    clusterSync();
}

template <int MODE, int WIDTH>
void rateOne(const int n, const int blocks, const uint4* data, long long* cycles, unsigned* sink, unsigned* sms) {
    constexpr auto kernel = transfer<MODE, WIDTH>;
    CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304));
    constexpr int ITERATIONS = 400;
    const int smem = AREA + 64;
    std::vector<double> ms;
    cudaEvent_t a, b;
    CHECK(cudaEventCreate(&a)); CHECK(cudaEventCreate(&b));
    for (int r = 0; r < 5; ++r) {
        CHECK(cudaEventRecord(a));
        CHECK(launchClusters(kernel, blocks, n, smem, data, ITERATIONS, cycles, sink, sms));
        CHECK(cudaEventRecord(b));
        CHECK(cudaEventSynchronize(b));
        float t = 0.f; CHECK(cudaEventElapsedTime(&t, a, b)); ms.push_back(t);
    }
    std::sort(ms.begin(), ms.end());
    std::vector<long long> c(blocks); std::vector<unsigned> s(blocks);
    CHECK(cudaMemcpy(c.data(), cycles, blocks * sizeof(long long), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(s.data(), sms, blocks * sizeof(unsigned), cudaMemcpyDeviceToHost));
    std::sort(c.begin(), c.end());
    const double bytes = MODE == REMOTE_BULK ? AREA / 2 : AREA;
    std::set<unsigned> used(s.begin(), s.end());
    std::printf("clusters of %d, %4d blocks on %3zu multiprocessors, %2d B per access: %-31s %7.1f GB/s in all, %5.1f bytes per cycle and block", n, blocks, used.size(), WIDTH, MODE_NAMES[MODE],
                bytes * ITERATIONS * blocks / (ms[2] * 1e6), bytes * ITERATIONS / c[blocks / 2]);
    if (blocks <= 8) { std::printf("; multiprocessors"); for (const unsigned x : s) { std::printf(" %u", x); } }
    std::printf("\n");
    CHECK(cudaEventDestroy(a)); CHECK(cudaEventDestroy(b));
}

void rateAll() {
    uint4* data = nullptr; long long* cycles = nullptr; unsigned *sink = nullptr, *smids = nullptr;
    CHECK(cudaMalloc(&data, 8 << 20)); CHECK(cudaMemset(data, 1, 8 << 20));
    CHECK(cudaMalloc(&cycles, 65536 * sizeof(long long))); CHECK(cudaMalloc(&sink, 8)); CHECK(cudaMalloc(&smids, 65536 * 4)); CHECK(cudaMemset(sink, 0, 8));
    constexpr auto kernel = transfer<OWN_LOAD, 16>;
    CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304));
    for (const int n : {2, 4, 8}) {
        const int most = activeClusters(kernel, n, AREA + 64) * n, half = most / 2 / n * n;
        if (most <= 0) { std::printf("clusters of %d do not form\n", n); continue; }
        for (const int blocks : {n, half, most}) {   // one cluster, half of what is active at a time, all of it
            if (blocks < n || (blocks == half && half == n)) { continue; }
            rateOne<OWN_LOAD, 16>(n, blocks, data, cycles, sink, smids);
            rateOne<REMOTE_LOAD, 16>(n, blocks, data, cycles, sink, smids);
            rateOne<REMOTE_LOAD, 8>(n, blocks, data, cycles, sink, smids);
            rateOne<REMOTE_LOAD, 4>(n, blocks, data, cycles, sink, smids);
            rateOne<REMOTE_STORE, 16>(n, blocks, data, cycles, sink, smids);
            rateOne<REMOTE_STORE, 8>(n, blocks, data, cycles, sink, smids);
            rateOne<REMOTE_STORE, 4>(n, blocks, data, cycles, sink, smids);
            rateOne<REMOTE_BULK, 16>(n, blocks, data, cycles, sink, smids);
            rateOne<GLOBAL_COPY, 16>(n, blocks, data, cycles, sink, smids);
            rateOne<GLOBAL_LOAD, 16>(n, blocks, data, cycles, sink, smids);
        }
    }
    unsigned late[2] = {};
    CHECK(cudaMemcpy(late, sink, sizeof(late), cudaMemcpyDeviceToHost));
    if (late[1] > 0) { std::printf("%u threads waited for a copy that did not end\n", late[1]); ++failures; }
    CHECK(cudaFree(data)); CHECK(cudaFree(cycles)); CHECK(cudaFree(sink)); CHECK(cudaFree(smids));
}
} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 1 << 16);   // every line at once, also into a file: after a stop the lines show how far it came
    const std::string mode = argc > 1 ? argv[1] : "";
    policy = argc > 3 ? std::atoi(argv[3]) : 0;
    if (mode == "barrier" || mode == "pass") { std::printf("policy %s\n", POLICY_NAMES[policy]); }
    if (mode == "ask") { ask(); }
    else if (mode == "look") { lookAll(); }
    else if (mode == "barrier") { barrierAll(); }
    else if (mode == "pass") { passAll(argc > 2 ? static_cast<size_t>(std::atoi(argv[2])) : 8); }
    else if (mode == "rate") { rateAll(); }
    else { std::printf("usage: %s ask | look | barrier | pass [MiB of data] [policy] | rate\n", argv[0]); return 1; }
    std::printf(failures == 0 ? "%s: complete\n" : "%s: %d CHECKS FAILED\n", mode.c_str(), failures);
    return failures == 0 ? 0 : 1;
}
