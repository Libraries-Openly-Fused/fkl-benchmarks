#!/usr/bin/env python3
"""E21-RPP: rpp against fkl_half_pixel, split as in E4: the interior (without the last column and row of every output plane), the last
column and the last row (their corner element in both), from the check pass's dumps (N x 3 x 224 x 224 float32, planes contiguous).

  e21_rpp_pairs_split.py <dump dir> <out csv>
"""
import array, csv, hashlib, os, sys

W = H = 224
d, out = sys.argv[1], sys.argv[2]


def load(name):
    a = array.array("f")
    with open(os.path.join(d, name), "rb") as f:
        a.frombytes(f.read())
    assert sys.byteorder == "little"
    return a


rows = []
last_col = [r * W + W - 1 for r in range(H)]
last_row = [(H - 1) * W + c for c in range(W)]
edge = sorted(set(last_col) | set(last_row))
interior = [r * W + c for r in range(H - 1) for c in range(W - 1)]
for n in (10, 150):
    for p in (0, 1):
        fa, fb = f"rpp_N{n}_P{p}.f32", f"fkl_half_pixel_N{n}_P{p}.f32"
        a, b = load(fa), load(fb)
        assert len(a) == len(b) == n * 3 * H * W
        acc = {k: [0, 0.0, 0.0, 0] for k in ("whole", "interior", "last_column", "last_row", "last_column_and_row")}
        for plane in range(n * 3):
            o = plane * H * W
            diff = [abs(x - y) for x, y in zip(a[o:o + H * W], b[o:o + H * W])]
            for k, idx in (("whole", None), ("interior", interior), ("last_column", last_col), ("last_row", last_row), ("last_column_and_row", edge)):
                v = diff if idx is None else [diff[i] for i in idx]
                s_ = acc[k]
                s_[0] += len(v); s_[1] = max(s_[1], max(v)); s_[2] += sum(v); s_[3] += sum(1 for x in v if x > 1e-4)
        for k, (cnt, mx, sm, above) in acc.items():
            rows.append({"n": n, "positions": p, "region": k, "elements": cnt, "max_abs_diff": f"{mx:.9g}", "mean_abs_diff": f"{sm / cnt:.9g}",
                         "elements_above_1e-4": above})
        for f in (fa, fb):
            print(hashlib.sha256(open(os.path.join(d, f), "rb").read()).hexdigest(), f)
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows:
    print(r)
