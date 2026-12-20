#!/usr/bin/env python3
"""E3-NOLINEINFO, after the sweep (not timed): the sections of the last cubin of every N. Files only; no program is executed.

  python3 -I nolineinfo_sections.py <worktree> <work dir> <N list> <sweep CSV> <out dir> <extraction dir>

For each N: the program file of the last compile (<work>/ad1dbbb_A_<N>): its size and its .nv_fatbin section (own ELF parse); the entries of its fat binary
(cuobjdump -lelf -lptx, and cuobjdump -elf: header lines and section table of every entry); every cubin that cuobjdump -arch sm_89 -xelf all extracts, and of
the one with the kernel (the cubin with .text sections) every section (own ELF parse: index, name, type, flags, size; and the complete readelf -S -W output);
the PTX that cuobjdump -xptx all extracts. cubin-summary.csv puts these next to the cubin_bytes and text_bytes columns of the sweep's last compile of that N
(the sweep takes the first .cubin that os.listdir returns; without -lineinfo there are two extracted .cubin files, and only one has the kernel).
"""
import csv
import hashlib
import os
import struct
import subprocess
import sys

W, WORK, NS, SWEEP_CSV, OUT, XDIR = sys.argv[1:7]
ARCH = "sm_89"
TYPES = {0: "NULL", 1: "PROGBITS", 2: "SYMTAB", 3: "STRTAB", 4: "RELA", 5: "HASH", 6: "DYNAMIC", 7: "NOTE", 8: "NOBITS", 9: "REL", 11: "DYNSYM",
         14: "INIT_ARRAY", 15: "FINI_ARRAY", 0x6ffffff6: "GNU_HASH", 0x6ffffffe: "VERNEED", 0x6fffffff: "VERSYM"}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sections(path):
    """[(index, name, type, flags, offset, size)] of an ELF64 little-endian file, from its section headers (readelf -S truncates long names)."""
    with open(path, "rb") as f:
        head = f.read(64)
        assert head[:4] == b"\x7fELF" and head[4] == 2 and head[5] == 1, path
        shoff, = struct.unpack_from("<Q", head, 0x28)
        shentsize, shnum, shstrndx = struct.unpack_from("<HHH", head, 0x3A)
        f.seek(shoff)
        raw = f.read(shentsize * shnum)
        hdrs = [struct.unpack_from("<IIQQQQIIQQ", raw, i * shentsize) for i in range(shnum)]
        f.seek(hdrs[shstrndx][4])
        names = f.read(hdrs[shstrndx][5])
    return [(i, names[h[0]:names.index(b"\0", h[0])].decode(), h[1], h[2], h[4], h[5]) for i, h in enumerate(hdrs)]


def type_name(t):
    return TYPES.get(t, f"0x{t:08x}")


def write_sections(path, secs):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["index", "name", "type", "flags_hex", "size_bytes"])
        for i, name, t, fl, _, size in secs:
            w.writerow([i, name, type_name(t), f"0x{fl:x}", size])


def run(cmd, cwd=None):
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, errors="replace")
    if p.returncode != 0:
        sys.exit(f"{' '.join(cmd)} failed (exit {p.returncode}): {p.stderr[:300]}")
    return p.stdout


def fatbin_entries(dump):
    """The entries of a fat binary, in order, from the text of cuobjdump -elf: each entry's header lines and, for an ELF, its '64-bit ELF' line and section table."""
    entries, cur, mode = [], None, None
    for line in open(dump, errors="replace"):
        line = line.rstrip("\n")
        if line.startswith(("Fatbin elf code:", "Fatbin ptx code:")):
            cur = {"kind": "ELF" if "elf" in line else "PTX", "header": [], "elf": "", "sections": []}
            entries.append(cur)
            mode = "header"
            continue
        if cur is None:
            continue
        if mode == "header":
            if line.startswith("===="):
                continue
            if not line.strip():
                mode = "after-header"
                continue
            cur["header"].append(line.strip())
        elif mode == "after-header":
            if line.startswith("64-bit ELF"):
                cur["elf"] = line.strip()
            elif line.startswith("Index Offset"):
                mode = "table"
        elif mode == "table":
            if not line.strip():
                mode = None
                continue
            f = line.split()
            cur["sections"].append((int(f[0], 16), int(f[2], 16), f[5], f[9] if len(f) > 9 else ""))
    out = []
    for i, e in enumerate(entries, 1):
        out.append(f"entry {i}: {e['kind']}; " + "; ".join(e["header"]))
        if e["kind"] == "ELF":
            out.append(f"  {e['elf']}")
            out.append(f"  {len(e['sections'])} sections, sum of section sizes {sum(s[1] for s in e['sections']):,} B")
            for idx, size, typ, nm in e["sections"]:
                out.append(f"  [{idx:2d}] {size:>12,} B  {typ:<16} {nm}")
    return out


def main():
    os.makedirs(OUT)
    os.makedirs(XDIR)
    rows = [r for r in csv.DictReader(line for line in open(SWEEP_CSV) if not line.startswith("#"))]
    cols = ["n", "output_file_bytes", "output_file_sha256", "nv_fatbin_bytes", "elf_entries", "ptx_entries", "extracted_cubins", "kernel_cubin_file",
            "kernel_cubin_bytes", "kernel_cubin_sha256", "kernel_cubin_sections", "kernel_text_bytes", "kernel_text_sha256", "ptx_bytes",
            "sweep_last_rep", "sweep_cubin_bytes", "sweep_text_bytes", "sweep_took_kernel_cubin"]
    with open(os.path.join(OUT, "cubin-summary.csv"), "w", newline="") as f:
        f.write("# the last compile of every N (the program file left in the work folder); sizes in bytes; written by nolineinfo_sections.py\n")
        w = csv.writer(f)
        w.writerow(cols)
        for n in (int(x) for x in NS.split(",")):
            binary = os.path.join(WORK, f"ad1dbbb_A_{n}")
            work = os.path.join(XDIR, str(n))
            os.makedirs(os.path.join(work, "elf"))
            os.makedirs(os.path.join(work, "ptx"))
            host = sections(binary)
            fat = [s for s in host if s[1] == ".nv_fatbin"]
            listing = run(["cuobjdump", "-lelf", "-lptx", binary])
            open(os.path.join(OUT, f"cuobjdump-lelf-lptx-{n}.txt"), "w").write(listing)
            dump = os.path.join(work, "cuobjdump-elf.txt")
            with open(dump, "w") as d:
                p = subprocess.run(["cuobjdump", "-elf", binary], stdout=d, stderr=subprocess.PIPE, text=True)
            assert p.returncode == 0, p.stderr
            open(os.path.join(OUT, f"fatbin-entries-{n}.txt"), "w").write("\n".join(fatbin_entries(dump)) + "\n")
            run(["cuobjdump", "-arch", ARCH, "-xelf", "all", binary], cwd=os.path.join(work, "elf"))
            cubins = sorted(x for x in os.listdir(os.path.join(work, "elf")) if x.endswith(".cubin"))
            info = {c: sections(os.path.join(work, "elf", c)) for c in cubins}
            kern = [c for c in cubins if any(s[1].startswith(".text.") for s in info[c])]
            assert len(kern) == 1, (n, cubins)
            cub = os.path.join(work, "elf", kern[0])
            secs = info[kern[0]]
            write_sections(os.path.join(OUT, f"cubin-sections-{n}.csv"), secs)
            open(os.path.join(OUT, f"readelf-S-W-cubin-{n}.txt"), "w").write(run(["readelf", "-S", "-W", cub]))
            for c in cubins:
                if c not in kern:
                    write_sections(os.path.join(OUT, f"cubin-sections-{n}-{c.split('.')[-3]}-no-kernel.csv"), info[c])
            texts = [s for s in secs if s[1].startswith(".text.")]
            k = max(texts, key=lambda s: s[5])
            with open(cub, "rb") as c:
                c.seek(k[4])
                ktext = c.read(k[5])
            run(["cuobjdump", "-xptx", "all", binary], cwd=os.path.join(work, "ptx"))
            ptxs = [x for x in os.listdir(os.path.join(work, "ptx")) if x.endswith(".ptx")]
            last = [r for r in rows if int(r["n"]) == n][-1]
            w.writerow([n, os.path.getsize(binary), sha(binary), fat[0][5] if len(fat) == 1 else f"{len(fat)} sections",
                        sum(1 for x in listing.splitlines() if x.startswith("ELF file")), sum(1 for x in listing.splitlines() if x.startswith("PTX file")),
                        "; ".join(f"{c} {os.path.getsize(os.path.join(work, 'elf', c))} B{' (kernel)' if c in kern else ' (no .text section)'}" for c in cubins),
                        kern[0], os.path.getsize(cub), sha(cub), len(secs) - 1, k[5], hashlib.sha256(ktext).hexdigest(),
                        sum(os.path.getsize(os.path.join(work, "ptx", x)) for x in ptxs), last["rep"], last["cubin_bytes"], last["text_bytes"],
                        "yes" if last["cubin_bytes"] and int(last["cubin_bytes"]) == os.path.getsize(cub) else "no"])
            print(f"N={n}: program {os.path.getsize(binary):,} B, kernel cubin {os.path.getsize(cub):,} B ({len(cubins)} cubins), sweep's cubin_bytes {last['cubin_bytes']}", flush=True)


if __name__ == "__main__":
    main()
