// Is one load of a K and a V tile for all blocks of a cluster faster than the same load by every block alone? Started by clusters.sh, writes clusters_multicast.csv.
//   clusters_multicast <MiB of data> [<MiB of data> ...]
// A tile is 32 rows of K and 32 rows of V in FP8, as in FKL's attention: 4 KiB for D 64, 8 KiB for D 128. The scales of the rows are left out. Every row of the CSV: the blocks of a group of 2, 4 or 8
// need the same tiles, one after the other, and get them in one of these ways:
//   small       every block alone, with cp.async of 8 bytes per thread, as FKL's kernel does it
//   bulk        every block alone, with two bulk copies, which one thread starts
//   multicast   one block starts two bulk copies that write into the shared memory of all blocks of the cluster. Before it sends the next tile, every block has said that it is done with the
//               tile whose place it takes: that is a part of the time
// small and bulk are launched without clusters and again as clusters, because a launch as clusters alone can change how many blocks are active. The number of blocks per multiprocessor is the one of the
// attention (3 for D 64, 2 for D 128; its registers allow no more), if the launch allows it. slots: how many tiles are on their way at a time; 1 as in FKL's kernel today.
// Before a row is timed, another launch of the same kernel compares every byte of every tile in every block. These are the rates of a kernel that does nothing else, not of an attention.
// A multicast needs a data-center GPU (sm_90a, sm_100a, sm_103a: UBLKCP.S.G.MULTICAST in the machine code). Elsewhere the compiler calls a routine of the driver, "with substantially reduced performance"
// (PTX ISA, 9.7.10.28.4.1): on such a GPU this program tests the logic and nothing else.
#include "clusters_common.h"

namespace {
enum Way { SMALL, BULK, MULTICAST };
const char* const WAY_NAMES[] = {"small", "bulk", "multicast"};

__device__ __forceinline__ void copySmall(const unsigned dst, const void* const src) { asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(dst), "l"(src) : "memory"); }
__device__ __forceinline__ void copyBulk(const unsigned dst, const void* const src, const unsigned bytes, const unsigned mbar) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" :: "r"(dst), "l"(src), "r"(bytes), "r"(mbar) : "memory");
}
// into the same place of every block whose bit is set in `ranks`; each one's barrier object `mbar` counts its own bytes
__device__ __forceinline__ void copyMulticast(const unsigned dst, const void* const src, const unsigned bytes, const unsigned mbar, const unsigned short ranks) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1], %2, [%3], %4;"
                 :: "r"(dst), "l"(src), "r"(bytes), "r"(mbar), "h"(ranks) : "memory");
}
__device__ __forceinline__ void arriveInBlock(const unsigned mbar, const int rank) {
    asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" :: "r"(mapped(mbar, rank)) : "memory");
}
__device__ __forceinline__ bool done(const unsigned mbar, const unsigned parity) {
    unsigned p;
    asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\n\tselp.b32 %0, 1, 0, p;\n\t}" : "=r"(p) : "r"(mbar), "r"(parity) : "memory");
    return p != 0;
}

template <int WAY, int N, int T, int SLOTS, bool VERIFY>
__global__ void loadTiles(const uint4* const data, const unsigned dataTiles, const int iterations, long long* const cycles, unsigned* const wrong) {
    extern __shared__ char shared[];
    const unsigned base = static_cast<unsigned>(__cvta_generic_to_shared(shared));
    constexpr int PIECES = T / 16;
    const int tid = threadIdx.x, rank = WAY == MULTICAST ? static_cast<int>(clusterRank()) : 0;
    const unsigned first = (blockIdx.x / N) * 97u;   // the blocks of a group read the same tiles, other groups begin at other places
    // per slot: the tile; the object "full" (the bytes of a tile arrived) in every block; the object "empty" (every block is done with the tile before), used in block 0
    const auto place = [&](const int j) { return base + (j % SLOTS) * T; };
    const auto full = [&](const int j) { return base + SLOTS * T + (j % SLOTS) * 16; };
    const auto empty = [&](const int j) { return full(j) + 8; };
    const auto tile = [&](const int j) { return ((first + j) % dataTiles) * static_cast<unsigned>(PIECES); };
    unsigned bad = 0;
    bool late = false;
    const auto wait = [&](const unsigned mbar, const int j) {
        long spins = 0;
        while (!late && !done(mbar, (j / SLOTS) & 1)) { late = ++spins > 20000000L; }
    };
    const auto load = [&](const int j) {
        const char* const from = reinterpret_cast<const char*>(data + tile(j));
        if constexpr (WAY == SMALL) {
            #pragma unroll
            for (int g = 0; g < T / (8 * THREADS); ++g) { const int at = (g * THREADS + tid) * 8; copySmall(place(j) + at, from + at); }
            asm volatile("cp.async.commit_group;" ::: "memory");
        } else if (tid == 0) {
            barrierExpect(full(j), T);
            if constexpr (WAY == BULK) {
                copyBulk(place(j), from, T / 2, full(j));
                copyBulk(place(j) + T / 2, from + T / 2, T / 2, full(j));
            } else {
                arriveInBlock(empty(j), 0);   // this block has read the tile before it, and expects the next one
                if (rank == 0) {
                    wait(empty(j), j);
                    copyMulticast(place(j), from, T / 2, full(j), static_cast<unsigned short>((1 << N) - 1));
                    copyMulticast(place(j) + T / 2, from + T / 2, T / 2, full(j), static_cast<unsigned short>((1 << N) - 1));
                }
            }
        }
    };

    if constexpr (WAY != SMALL) {
        if (tid == 0) { for (int s = 0; s < SLOTS; ++s) { barrierInit(full(s), 1); barrierInit(empty(s), N); } }
    }
    __syncthreads();
    if constexpr (WAY == MULTICAST) { clusterSync(); }   // the objects of all blocks exist
    const long long start = clock64();
    for (int j = 0; j < SLOTS && j < iterations; ++j) { load(j); }
    for (int i = 0; i < iterations; ++i) {
        if constexpr (WAY == SMALL) {
            if (SLOTS == 2 && i + 1 < iterations) { asm volatile("cp.async.wait_group 1;" ::: "memory"); } else { asm volatile("cp.async.wait_group 0;" ::: "memory"); }
        } else {
            wait(full(i), i);
        }
        __syncthreads();
        if constexpr (VERIFY) {
            const unsigned at = place(i) - base;
            for (int piece = tid; piece < PIECES; piece += THREADS) {
                const uint4 a = *reinterpret_cast<const uint4*>(shared + at + piece * 16), b = pattern(0, tile(i) + piece);
                bad += a.x != b.x || a.y != b.y || a.z != b.z || a.w != b.w;
            }
            __syncthreads();
        }
        if (i + SLOTS < iterations) { load(i + SLOTS); }
    }
    const long long end = clock64();
    if (bad > 0) { atomicAdd(wrong, bad); }
    if (late) { atomicAdd(wrong + 1, 1u); }
    if (tid == 0) { cycles[blockIdx.x] = end - start; }
    if constexpr (WAY == MULTICAST) { clusterSync(); }   // nobody leaves while a copy or an arrival may still come
}

struct Memory { uint4* data; long long* cycles; unsigned* wrong; int megabytes; };

template <int WAY, int N, int T, int SLOTS>
void row(std::FILE* const csv, const Memory& m, const bool clusters) {
    constexpr auto timed = loadTiles<WAY, N, T, SLOTS, false>;
    constexpr auto verified = loadTiles<WAY, N, T, SLOTS, true>;
    constexpr int SMEM = T == 4096 ? 20992 : 41472;   // of FKL's kernel (D 64, D 128 with 128 rows)
    constexpr int PER_MULTIPROCESSOR = T == 4096 ? 3 : 2;
    static_assert(SMEM >= SLOTS * (T + 16), "room for the tiles and their objects");
    CHECK(cudaFuncSetAttribute(timed, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    CHECK(cudaFuncSetAttribute(verified, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    const unsigned dataTiles = static_cast<unsigned>((static_cast<size_t>(m.megabytes) << 20) / T);
    const int cluster = clusters ? N : 0;
    const std::string name = std::string(WAY_NAMES[WAY]) + (WAY != MULTICAST && clusters ? " launched as clusters" : "");
    int sms = 0, active = 0;
    CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, timed, THREADS, SMEM));
    active = clusters ? activeClusters(timed, N, SMEM) * N : active * sms;
    const int blocks = std::min(active, PER_MULTIPROCESSOR * sms) / N * N;   // one wave
    const auto print = [&](const char* const check, const int iterations, const double alone, const double tilesPerUs) {
        std::fprintf(csv, "%d,%d,%d,%d,%s,%d,%d,%s,%d,%.1f,%.3f,%.1f\n", N, T, SLOTS, m.megabytes, name.c_str(), clusters ? 1 : 0, blocks, check, iterations, alone, tilesPerUs, tilesPerUs * T / 1000.0);
        std::printf("group of %d, tile %d B, %d slot(s), %3d MiB, %-28s %4d blocks: %s, alone %7.1f cycles per tile, whole GPU %8.2f tiles per us, %8.1f GB/s\n", N, T, SLOTS, m.megabytes, name.c_str(), blocks, check,
                    alone, tilesPerUs, tilesPerUs * T / 1000.0);
        std::fflush(csv); std::fflush(stdout);
    };
    if (blocks < N) { print("does not form", 0, 0.0, 0.0); return; }
    // every byte, before any time
    CHECK(cudaMemset(m.wrong, 0, 2 * sizeof(unsigned)));
    CHECK(launchClusters(verified, blocks, cluster, SMEM, m.data, dataTiles, 300, m.cycles, m.wrong));
    CHECK(cudaDeviceSynchronize());
    unsigned wrong[2] = {};
    CHECK(cudaMemcpy(wrong, m.wrong, sizeof(wrong), cudaMemcpyDeviceToHost));
    if (wrong[0] > 0 || wrong[1] > 0) {
        std::printf("WRONG: %u pieces of 16 bytes, and %u threads waited without an end\n", wrong[0], wrong[1]);
        ++failures; print("WRONG", 0, 0.0, 0.0); return;
    }
    cudaEvent_t a, b;
    CHECK(cudaEventCreate(&a)); CHECK(cudaEventCreate(&b));
    const auto elapsed = [&](const int count, const int iterations) {
        CHECK(cudaEventRecord(a));
        CHECK(launchClusters(timed, count, cluster, SMEM, m.data, dataTiles, iterations, m.cycles, m.wrong));
        CHECK(cudaEventRecord(b));
        CHECK(cudaEventSynchronize(b));
        return elapsedMs(a, b);
    };
    const auto medianCycles = [&](const int count) {
        std::vector<long long> c(count);
        CHECK(cudaMemcpy(c.data(), m.cycles, count * sizeof(long long), cudaMemcpyDeviceToHost));
        std::sort(c.begin(), c.end());
        return static_cast<double>(c[count / 2]);
    };
    elapsed(N, 1000); elapsed(N, 1000);   // one group alone
    const double alone = medianCycles(N) / 1000.0;
    elapsed(blocks, 300);
    const int iterations = std::max(300, std::min(200000, static_cast<int>(300 * 15.0 / elapsed(blocks, 300))));   // about 15 ms
    std::vector<double> ms;
    for (int r = 0; r < 6; ++r) { const double t = elapsed(blocks, iterations); if (r > 0) { ms.push_back(t); } }
    std::sort(ms.begin(), ms.end());
    CHECK(cudaEventDestroy(a)); CHECK(cudaEventDestroy(b));
    CHECK(cudaMemcpy(wrong, m.wrong, sizeof(wrong), cudaMemcpyDeviceToHost));
    if (wrong[1] > 0) { ++failures; print("WRONG", 0, 0.0, 0.0); return; }
    print("every byte right", iterations, alone, static_cast<double>(blocks) * iterations / (ms[ms.size() / 2] * 1000.0));
}
template <int N, int T, int SLOTS>
void group(std::FILE* const csv, const Memory& m) {
    row<SMALL, N, T, SLOTS>(csv, m, false);
    row<BULK, N, T, SLOTS>(csv, m, false);
    row<SMALL, N, T, SLOTS>(csv, m, true);
    row<BULK, N, T, SLOTS>(csv, m, true);
    row<MULTICAST, N, T, SLOTS>(csv, m, true);
}
template <int T>
void groups(std::FILE* const csv, const Memory& m) {
    group<2, T, 1>(csv, m); group<4, T, 1>(csv, m); group<8, T, 1>(csv, m);
    group<2, T, 2>(csv, m); group<4, T, 2>(csv, m); group<8, T, 2>(csv, m);
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::printf("usage: %s <MiB of data> [<MiB of data> ...]\n", argv[0]); return 1; }
    std::FILE* const csv = std::fopen("clusters_multicast.csv", "w");
    if (!csv) { std::printf("cannot write the CSV\n"); return 1; }
    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, 0));
    std::fprintf(csv, "# %s, compute capability %d.%d, %d multiprocessors, L2 cache %d KiB\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount, prop.l2CacheSize / 1024);
    std::fprintf(csv, "group,tile_bytes,slots,data_mib,way,as_clusters,blocks,check,iterations,alone_cycles_per_tile,tiles_per_us,gb_per_s\n");
    for (int i = 1; i < argc; ++i) {
        Memory m{};
        m.megabytes = std::max(1, std::atoi(argv[i]));
        const size_t bytes = static_cast<size_t>(m.megabytes) << 20;
        CHECK(cudaMalloc(&m.data, bytes));
        CHECK(cudaMalloc(&m.cycles, 65536 * sizeof(long long)));
        CHECK(cudaMalloc(&m.wrong, 2 * sizeof(unsigned)));
        fillTiles<<<1024, 256>>>(m.data, static_cast<unsigned>(bytes / 16));
        CHECK(cudaGetLastError());
        CHECK(cudaDeviceSynchronize());
        groups<4096>(csv, m);
        groups<8192>(csv, m);
        CHECK(cudaFree(m.data)); CHECK(cudaFree(m.cycles)); CHECK(cudaFree(m.wrong));
    }
    std::fclose(csv);
    std::printf(failures == 0 ? "multicast: complete\n" : "multicast: %d CHECKS FAILED\n", failures);
    return failures == 0 ? 0 : 1;
}
