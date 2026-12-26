"""kv_bytes.py <main worktree> <out.csv>: the bytes of K and V per call of the fused FP8 cache row and of the composition (a separate conversion to bf16, then the attention), 262,144 tokens, computed with global_bytes of
scripts/e16_summary.py, the function behind e16_q2_table.py: every byte once; what a kernel reads again for another tile is not in it"""
import csv, sys
sys.path.insert(0, sys.argv[1] + '/scripts'); sys.dont_write_bytecode = True
import e16_summary as es
T = 262144; rows = []
for d in (64, 128):
    for c in (0, 1):
        for s in (512, 1024, 2048, 4096, 8192):
            f, u = es.global_bytes('fp8 e4m3 K,V prologue', 'fused', T, d), es.global_bytes('fp8 e4m3 K,V prologue', 'separate', T, d)
            assert f == 2 * T * d + 2 * T * 4 and u == f + 2 * (2 * T * d * 2)   # 8-bit K and V and their fp32 scales; K and V in bf16 written and read
            rows.append(dict(d=d, causal=c, seq=s, bh=T // s, fused_bytes=f, composition_bytes=u, composition_over_fused=f'{u / f:.3f}'))
w = csv.DictWriter(open(sys.argv[2], 'w', newline=''), fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for d in (64, 128): r = next(x for x in rows if x['d'] == d); print(d, f"fused {r['fused_bytes'] / 1e6:.1f} MB ({r['fused_bytes'] / 2**20:.1f} MiB), composition {r['composition_bytes'] / 1e6:.1f} MB ({r['composition_bytes'] / 2**20:.1f} MiB), ratio {r['composition_over_fused']}, the same in all {sum(x['d'] == d and x['fused_bytes'] == r['fused_bytes'] for x in rows)} configurations")
