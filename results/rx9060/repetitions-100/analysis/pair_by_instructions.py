#!/usr/bin/env python3
"""The device functions that only one side of a scripts/devcode_compare.py --table file has (renamed kernels), paired by the hash of their instruction
text and by the number of crops of their batch.  python3 -I pair_by_instructions.py <table.tsv>"""
import csv, re, subprocess, sys, collections
rows = list(csv.reader(open(sys.argv[1]), delimiter='\t'))
head, rows = rows[0], rows[1:]
print("columns:", head)
A = {r[0]: r[1] for r in rows if r[1] and r[1] != '-' and (not r[2] or r[2] == '-')}
B = {r[0]: r[2] for r in rows if r[2] and r[2] != '-' and (not r[1] or r[1] == '-')}
print("only in the record", len(A), "only in the branch", len(B))
names = list(A) + list(B)
dem = dict(zip(names, subprocess.run(["c++filt"], input="\n".join(names), text=True, capture_output=True).stdout.splitlines()))
hb = collections.defaultdict(list)
for n, h in B.items(): hb[h].append(n)
def batch(n):
    m = re.search(r'BatchRead<\(?(?:int|unsigned long|unsigned int|size_t)?\)?(\d+)', dem[n]); return int(m.group(1)) if m else None
same = [n for n in A if A[n] in hb]
print("record functions whose instruction text is also in the branch:", len(same), "of", len(A))
miss = [n for n in A if A[n] not in hb]
print("without:", len(miss), "batches", sorted({batch(n) or -1 for n in miss})[:40])
for n in miss[:2]: print("  ", dem[n][:900])
for n in list(B)[:1]: print(" B ", dem[n][:900])
def crops(n):
    m = re.search(r'BatchRead<[^,<>]*(?:\([^)]*\))?[^,<>]*, (\d+)(?:ul)?', dem[n]) or re.search(r'BatchRead<(\d+)', dem[n]); return int(m.group(1)) if m else None
ok = bad = nob = 0
for n in same:
    a = crops(n); b = {crops(x) for x in hb[A[n]]}
    if a is None: nob += 1
    elif a in b: ok += 1
    else: bad += 1; print("BAD", a, b)
print(f"same instruction text at the same number of crops: {ok}, at another one: {bad}, kernels without a batch: {nob}; numbers of crops: {len({crops(n) for n in same if crops(n)})}")
