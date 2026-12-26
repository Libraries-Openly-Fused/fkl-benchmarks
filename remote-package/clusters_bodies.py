#!/usr/bin/env python3
"""The kernels of clusters_compare.cu, made from the sources of the library, so that the package holds no copy of them.

  python3 clusters_bodies.py <clone of the library> <commit of the version before> <output folder>

The clone is at the version under test. Four files come out, each one the data parallel pattern (DPP) of the attention, for a namespace of its own:
  old_body.h, old_stage.h   the DPP and its stage as they were before (row "library before")
  nomask_body.h             the DPP of the library without the question whether a block-sparse mask skips a tile: what the cluster kernels have to be compared with, they do not ask it either
  cluster_body.h            the same for clusters of two blocks: each block loads and converts a part of every K and V tile and gets the rest from the other one. HALF_K and HALF_V say which
                            operands are shared, WAY how (0 pull before the PV products, 1 pull after them, 2 push, 3 nothing is exchanged, 4 waiting only; 3 and 4 give wrong output on purpose)
Every replacement must find its text exactly once. With another version of the library the script stops and names the text that it did not find."""
import pathlib
import subprocess
import sys

clone, before, out = sys.argv[1], sys.argv[2], pathlib.Path(sys.argv[3])
A = 'include/fused_kernel/algorithms/attention/'
def at(c, f): return subprocess.run(['git', '-C', clone, 'show', f'{c}:{A}{f}'], capture_output=True, text=True, check=True).stdout
def sub(s, a, n):
    if s.count(a) != 1: sys.exit(f'clusters_bodies.py does not fit this version of the library: {s.count(a)} times instead of once: {a.strip()[:160]}')
    return s.replace(a, n)
def body(h):
    i = h.index('// Without the IOp types (void) this is the short type'); j = h.index('/* FlashAttentionSplitCombineDPP: the split-KV combine.', i); return h[i:j]
old, new = at(before, 'flash_attention_mma.h'), at('HEAD', 'flash_attention_mma.h')
(out / 'old_body.h').write_text(body(old))
s = at(before, 'attention_operations.h'); i = s.index('template <typename T>\nstruct TokenDequantStage {'); j = s.index('\n};\n', i) + 4
(out / 'old_stage.h').write_text(s[i:j].replace('TokenDequantStage<T>', 'OldStage<T>').replace('struct TokenDequantStage {', 'struct OldStage {').replace('FK_STATIC_STRUCT(TokenDequantStage,', 'FK_STATIC_STRUCT(OldStage,'))
b = body(new); (out / 'nomask_body.h').write_text(sub(b, '                while (kv < itEnd && !tileActive(kv * BLOCK_KV)) ++kv;\n', ''))
# ---- clusters of two blocks
c=b
c=sub(c,'''    static constexpr int SMEM_BYTES =
        (Q_PHASE_B >''','''    static constexpr int GIVE_K = HALF_K ? KV_GROUPS / 2 : 0, GIVE_V = HALF_V ? KV_GROUPS / 2 : 0;   // the groups of a tile that the other block converts
    static constexpr uint32_t GROUP_E = THREADS * 8;
    static constexpr int SMEM_WITHOUT_OBJECTS_B =
        (Q_PHASE_B >''')
i=c.index('             : Q_RES_B + KV_BUFS * KV_BUF_B + Q_STAGE_B + 2 * TOKEN_VALUES_B);\n'); l='             : Q_RES_B + KV_BUFS * KV_BUF_B + Q_STAGE_B + 2 * TOKEN_VALUES_B);\n'
c=c[:i]+l+'    static constexpr int SMEM_BYTES = SMEM_WITHOUT_OBJECTS_B + 16;   // two barrier objects, for even and odd tiles\n'+c[i+len(l):]
i=c.index('    /* The values per token of the K and V stages of a tile, to shared memory,')
c=c[:i]+'''    // block 0 converts the groups [0, KV_GROUPS - GIVE), block 1 the groups [GIVE, KV_GROUPS); a group: 1024 values. Bytes, values and results keep the places of the library
    template <int GIVE> FK_DEVICE_FUSE bool ownGroup(const int g, const int rank) { return rank == 0 ? g < KV_GROUPS - GIVE : g >= GIVE; }
    template <int GIVE, typename T>
    FK_DEVICE_FUSE void copyPart(const uint32_t dst, const T* plane, const int rowBase, const int seqLen, const int rank) {
        #pragma unroll
        for (int n = 0; n < KV_GROUPS - GIVE; ++n) {
            const int idx = ((n + rank * GIVE) * THREADS + (int)threadIdx.x) * 8;
            const bool inside = rowBase + idx / HEAD_DIM < seqLen;
            attention_mma_detail::cp_async_8(dst + (uint32_t)idx, plane + (inside ? (long)rowBase * HEAD_DIM + idx : 0L), inside ? 8 : 0);
        }
    }
    template <int GIVE, typename StageIOp>
    FK_DEVICE_FUSE void convertPart(char* smemBytes, const uint32_t smemBase, const uint32_t bytesOff, const uint32_t valuesOff, const uint32_t bufOff, const StageIOp& stage, const int rowBase, const int seqLen,
                                    const int bh, const int rank) {
        #pragma unroll
        for (int n = 0; n < KV_GROUPS - GIVE; ++n) {
            const int idx = ((n + rank * GIVE) * THREADS + (int)threadIdx.x) * 8, r = idx / HEAD_DIM;
            const uint64_t packed = *reinterpret_cast<const uint64_t*>(smemBytes + bytesOff + idx);
            using Value = typename attention_mma_detail::TokenValueOf<StageIOp>::type;
            const uint4 v = StageIOp::Operation::exec(make_tuple(packed, Point{ idx % HEAD_DIM, rowBase + r, bh }, rowBase + r < seqLen), reinterpret_cast<const Value*>(smemBytes + valuesOff)[r]);
            const uint32_t at = bufOff + swz(idx * 2u);
            *reinterpret_cast<uint4*>(smemBytes + at) = v;
            if constexpr (WAY == 2) {   // push: also into the other block, the groups that it does not convert
                if (rank == 0 ? n < GIVE : n >= KV_GROUPS - 2 * GIVE) {
                    uint32_t a;
                    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(a) : "r"(smemBase + at), "r"(1 - rank));
                    asm volatile("st.shared::cluster.v4.u32 [%0], {%1, %2, %3, %4};" :: "r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
                }
            }
        }
    }
    FK_DEVICE_FUSE uint32_t takenAt(const int n, const int give, const int rank) { return swz((uint32_t)(((rank == 0 ? KV_GROUPS - give + n : n) * THREADS + (int)threadIdx.x) * 16)); }
    template <int GIVE>
    FK_DEVICE_FUSE void pullPart(uint4 (&v)[GIVE > 0 ? GIVE : 1], const uint32_t smemBase, const uint32_t bufOff, const int rank) {
        #pragma unroll
        for (int n = 0; n < GIVE; ++n) {
            uint32_t a;
            asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(a) : "r"(smemBase + bufOff + takenAt(n, GIVE, rank)), "r"(1 - rank));
            asm volatile("ld.shared::cluster.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v[n].x), "=r"(v[n].y), "=r"(v[n].z), "=r"(v[n].w) : "r"(a) : "memory");
        }
    }
    template <int GIVE>
    FK_DEVICE_FUSE void storePart(char* smemBytes, const uint4 (&v)[GIVE > 0 ? GIVE : 1], const uint32_t bufOff, const int rank) {
        #pragma unroll
        for (int n = 0; n < GIVE; ++n) { *reinterpret_cast<uint4*>(smemBytes + bufOff + takenAt(n, GIVE, rank)) = v[n]; }
    }
    FK_DEVICE_FUSE void clusterSync() { asm volatile("barrier.cluster.arrive.release.aligned;\\n\\tbarrier.cluster.wait.acquire.aligned;" ::: "memory"); }
    // a thread of this block arrives at the object of the other block; two objects in turn, because a block can be one tile ahead
    FK_DEVICE_FUSE void clusterArrive(const uint32_t smemBase, const int rank, int& arrival) {
        uint32_t a;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(a) : "r"(smemBase + SMEM_WITHOUT_OBJECTS_B + (arrival & 1) * 8), "r"(1 - rank));
        ++arrival;
        // a pull reads what this block has written into its own memory, a push has written into the other one's: the restricted fences do not exist for that direction (ptxas)
        if constexpr (WAY == 2) asm volatile("fence.release.cluster;" ::: "memory"); else asm volatile("fence.release.sync_restrict::shared::cta.cluster;" ::: "memory");
        asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];" :: "r"(a) : "memory");
    }
    FK_DEVICE_FUSE void clusterWait(const uint32_t smemBase, int& phase) {
        unsigned done = 0;
        while (!done) {
            asm volatile("{\\n\\t.reg .pred p;\\n\\tmbarrier.try_wait.parity.relaxed.cluster.shared::cta.b64 p, [%1], %2;\\n\\tselp.b32 %0, 1, 0, p;\\n\\t}"
                         : "=r"(done) : "r"(smemBase + SMEM_WITHOUT_OBJECTS_B + (phase & 1) * 8), "r"((phase >> 1) & 1) : "memory");
        }
        if constexpr (WAY == 2) asm volatile("fence.acquire.cluster;" ::: "memory"); else asm volatile("fence.acquire.sync_restrict::shared::cluster.cluster;" ::: "memory");
        ++phase;
    }

'''+c[i:]
# only the values of the rows that this block converts
c=sub(c,'const VStageIOp& vStage, const int rowBase, const int seqLen, const int bh) {','const VStageIOp& vStage, const int rowBase, const int seqLen, const int bh, const int rank) {')
c=sub(c,'''                if (t < BLOCK_KV) {
                    if constexpr (K_VALUE_B > 0) {''','''                const int group = r * HEAD_DIM / (int)GROUP_E;
                if (!(t < BLOCK_KV ? ownGroup<GIVE_K>(group, rank) : ownGroup<GIVE_V>(group, rank))) continue;
                if (t < BLOCK_KV) {
                    if constexpr (K_VALUE_B > 0) {''')
c=sub(c,'''                cpasyncQuantTile<KV_GROUPS>(smemBase + kBytes, kPlane, kv * BLOCK_KV, details.seqK);
                cpasyncQuantTile<KV_GROUPS>(smemBase + vBytes, vPlane, kv * BLOCK_KV, details.seqK);
''','''                copyPart<GIVE_K>(smemBase + kBytes, kPlane, kv * BLOCK_KV, details.seqK, rank);
                copyPart<GIVE_V>(smemBase + vBytes, vPlane, kv * BLOCK_KV, details.seqK, rank);
''')
c=sub(c,'''                                       details.seqK, bh);
                }
                cp_async_commit();
''','''                                       details.seqK, bh, rank);
                }
                cp_async_commit();
''')
c=sub(c,'''                stageTile<KV_GROUPS>(smemBytes, kBytes, kValues(i), kBuf(i), kStageOp, kv * BLOCK_KV,
                                     details.seqK, bh);
                stageTile<KV_GROUPS>(smemBytes, vBytes, vValues(i), vBuf(i), vStageOp, kv * BLOCK_KV,
                                     details.seqK, bh);
''','''                convertPart<GIVE_K>(smemBytes, smemBase, kBytes, kValues(i), kBuf(i), kStageOp, kv * BLOCK_KV, details.seqK, bh, rank);
                convertPart<GIVE_V>(smemBytes, smemBase, vBytes, vValues(i), vBuf(i), vStageOp, kv * BLOCK_KV, details.seqK, bh, rank);
''')
c=sub(c,'            const auto copyBytes = [&](const int kv, const int i) {\n','''            // two consecutive blocks of the grid; a block goes on to the end of the longer range, for the other one
            const int rank = (int)blockIdx.x % 2, firstBlock = (int)blockIdx.x - rank;
            const int longest = details.causal ? (int)gridDim.x - 1 - firstBlock : firstBlock + 1;
            const int end = details.causal && WAY != 3 ? (::min(details.seqK, (longest + 1) * BLOCK_Q) + BLOCK_KV - 1) / BLOCK_KV : itEnd;
            const auto copyBytes = [&](const int kv, const int i) {
''')
i=c.index('            // The loop visits only the active tiles. i counts them: the buffers alternate with it.\n'); j=c.index('        } else {\n            // ============== register-prefetch schedule',i)
c=c[:i]+'''            // WAY 0: pull before the PV products, store after them; 1: pull and store before the block barrier; 2: push; 3: nothing is exchanged (wrong output, the limit of the gain)
            int phase = 0, arrival = 0;
            uint4 kTaken[GIVE_K > 0 ? GIVE_K : 1], vTaken[GIVE_V > 0 ? GIVE_V : 1];
            const auto pull = [&](const int i) { if constexpr (WAY != 4) { pullPart<GIVE_K>(kTaken, smemBase, kBuf(i), rank); pullPart<GIVE_V>(vTaken, smemBase, vBuf(i), rank); } };
            const auto store = [&](const int i) { if constexpr (WAY != 4) { storePart<GIVE_K>(smemBytes, kTaken, kBuf(i), rank); storePart<GIVE_V>(smemBytes, vTaken, vBuf(i), rank); } };
            if constexpr (WAY != 3) {
                if (tid == 0) {
                    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n\\tmbarrier.init.shared::cta.b64 [%0+8], %1;\\n\\tfence.mbarrier_init.release.cluster;" :: "r"(smemBase + SMEM_WITHOUT_OBJECTS_B), "r"((unsigned)THREADS) : "memory");
                }
                clusterSync();   // the objects exist, and nobody needs the tile of Q any more
            }
            copyBytes(0, 0);
            tileBarrier();
            convert(0, 0);
            if (1 < end) copyBytes(1, 1);
            if constexpr (WAY != 3) { clusterArrive(smemBase, rank, arrival); clusterWait(smemBase, phase); }
            if constexpr (WAY < 2) { pull(0); store(0); }
            tileBarrier();
            for (int kv = 0; kv < end; ++kv) {
                const int offKV = kv * BLOCK_KV;
                const bool act = kv < itEnd, next = kv + 1 < end, take = kv + 1 < itEnd;
                const auto prepare = [&]() {
                    if (next) {
                        convert(kv + 1, kv + 1);
                        if (kv + 2 < end) copyBytes(kv + 2, kv + 2);
                        if constexpr (WAY < 2 || WAY == 4) clusterArrive(smemBase, rank, arrival);
                    }
                };
                if constexpr (CONVERT_FIRST) prepare();
                SPTile sp[WARP_Q / MMA_M];
                startTile<BLOCK_KV>(sp, start);
                if (act) sMmaStream<BLOCK_KV, CONVERT_FIRST>(qReg, smemBase + kBuf(kv), kThread, sp, qk);
                if constexpr (!CONVERT_FIRST) prepare();
                if (act) {
                    if (tileNeedsMask(offKV)) {
                        softmaxTile<false>(sp, oAcc, rowMax, rowSum, details, softmax, offKV, qBlockBase, warpId, laneId);
                    } else {
                        softmaxTile<true>(sp, oAcc, rowMax, rowSum, details, softmax, offKV, qBlockBase, warpId, laneId);
                    }
                }
                if constexpr (WAY == 0 || WAY == 4) { if (next) clusterWait(smemBase, phase); if (take) pull(kv + 1); }
                if (act) pvMmaStream<BLOCK_KV, CONVERT_FIRST && HEAD_DIM <= 64>(sp, smemBase + vBuf(kv), vThread, oAcc, pv);
                if constexpr (WAY == 0) { if (take) store(kv + 1); }
                if constexpr (WAY == 1) { if (next) clusterWait(smemBase, phase); if (take) { pull(kv + 1); store(kv + 1); } }
                if constexpr (WAY == 2) { if (next) { clusterArrive(smemBase, rank, arrival); clusterWait(smemBase, phase); } }
                tileBarrier();
            }
            if constexpr (WAY != 3) clusterSync();   // nobody leaves while the other block may still read its shared memory
'''+c[j:]
(out / 'cluster_body.h').write_text(c)
