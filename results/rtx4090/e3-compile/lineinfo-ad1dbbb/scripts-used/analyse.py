#!/usr/bin/env python3
"""E3-LINEINFO analysis: the four builds (1000-L, 1000-N, 4000-L, 4000-N) of scratch/e3-lineinfo/run.sh, and the record's binaries of the same lengths.

  python3 -I analyse.py <scratch dir> <worktree> <record binaries dir> <record e3_table_chains.csv> <out dir>

Per build: the size of the output file of the sweep (the linked program), the sections of that host ELF (own parse; .nv_fatbin = the embedded fat binary),
the cubin as the sweep extracts it (cuobjdump -arch sm_89 -xelf all, the first .cubin), every cubin section (own ELF parse: index, name, type, flags, size;
and the complete readelf -S -W output), the PTX that cuobjdump -xptx all extracts, the kernel's .text bytes (sha256 of the section bytes), the SASS
(cuobjdump -arch sm_89 -sass; the kernel normalised as the sweep does, scripts/sass_tools.py), and from the sweep's CSV: registers, spills, stack,
cmem[0], SASS instructions, .text bytes, cubin bytes, GNU time and the nvcc --time phases. Files only: no program is executed.
"""
import csv
import hashlib
import os
import struct
import subprocess
import sys

S, W, RECBIN, RECCSV, OUT = sys.argv[1:6]
sys.path.insert(0, os.path.join(W, "scripts"))
import sass_tools as st  # noqa: E402

ARCH = "sm_89"
BUILDS = [("1000-L", 1000, "L"), ("1000-N", 1000, "N"), ("4000-L", 4000, "L"), ("4000-N", 4000, "N")]
RECORD = [("record-1000", 1000), ("record-4000", 4000)]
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
    out = []
    for i, h in enumerate(hdrs):
        name = names[h[0]:names.index(b"\0", h[0])].decode()
        out.append((i, name, h[1], h[2], h[4], h[5]))
    return out


def type_name(t):
    return TYPES.get(t, f"0x{t:08x}")


def section_bytes(path, offset, size):
    with open(path, "rb") as f:
        f.seek(offset)
        return f.read(size)


def run(cmd, cwd=None):
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, errors="replace")
    if p.returncode != 0:
        sys.exit(f"{' '.join(cmd)} failed (exit {p.returncode}): {p.stderr[:300]}")
    return p.stdout


def fatbin_entries(dump):
    """The entries of a fat binary, in order, from the text of cuobjdump -elf: each entry's header lines (arch, code version, compressed, identifier,
    ptxasOptions, ...) and, for an ELF, its '64-bit ELF' line and its section table (index, size, type, name; cuobjdump's hex sizes as decimal)."""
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


def write_sections(path, secs):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["index", "name", "type", "flags_hex", "size_bytes"])
        for i, name, t, fl, _, size in secs:
            w.writerow([i, name, type_name(t), f"0x{fl:x}", size])


def analyse(name, binary, work):
    """Everything about one program file; work = a new directory for the extracted files (on disk)."""
    os.makedirs(work)
    r = {"build": name, "output_file": binary, "output_file_bytes": os.path.getsize(binary), "output_file_sha256": sha(binary)}
    host = sections(binary)
    write_sections(os.path.join(OUT, "sections", f"host-sections-{name}.csv"), host)
    fat = [s for s in host if s[1] == ".nv_fatbin"]
    r["nv_fatbin_bytes"] = fat[0][5] if len(fat) == 1 else f"{len(fat)} sections"
    # the cubin as the sweep extracts it
    elf_dir = os.path.join(work, "elf")
    os.makedirs(elf_dir)
    listing = run(["cuobjdump", "-lelf", "-lptx", binary])
    open(os.path.join(OUT, "listings", f"cuobjdump-lelf-lptx-{name}.txt"), "w").write(listing)
    r["elf_entries"] = sum(1 for line in listing.splitlines() if line.startswith("ELF file"))
    r["ptx_entries"] = sum(1 for line in listing.splitlines() if line.startswith("PTX file"))
    run(["cuobjdump", "-arch", ARCH, "-xelf", "all", binary], cwd=elf_dir)
    cubins = sorted(f for f in os.listdir(elf_dir) if f.endswith(".cubin"))
    r["cubins"] = len(cubins)
    r["extracted_files"] = sorted(os.listdir(elf_dir))
    # the cubin with the kernel: the extracted .cubin that has .text sections (the sweep takes the first .cubin that os.listdir returns)
    with_text = [f for f in cubins if any(s[1].startswith(".text.") for s in sections(os.path.join(elf_dir, f)))]
    assert len(with_text) == 1, (binary, cubins, with_text)
    r["extracted_cubins"] = "; ".join(f"{f} {os.path.getsize(os.path.join(elf_dir, f))} B{' (kernel)' if f in with_text else ' (no .text section)'}" for f in cubins)
    for f in cubins:
        if f not in with_text:
            write_sections(os.path.join(OUT, "sections", f"cubin-sections-{name}-{f.split('.')[-3]}-no-kernel.csv"), sections(os.path.join(elf_dir, f)))
    cubin = os.path.join(elf_dir, with_text[0])
    r["cubin_file"] = os.path.basename(cubin)
    # every entry of the fat binary as cuobjdump -elf describes it (its header lines and, for an ELF, its section table)
    dump = os.path.join(work, "cuobjdump-elf.txt")
    with open(dump, "w") as f:
        p = subprocess.run(["cuobjdump", "-elf", binary], stdout=f, stderr=subprocess.PIPE, text=True)
    assert p.returncode == 0, p.stderr
    r["fatbin_entries"] = fatbin_entries(dump)
    r["cubin_bytes"] = os.path.getsize(cubin)
    r["cubin_sha256"] = sha(cubin)
    secs = sections(cubin)
    write_sections(os.path.join(OUT, "sections", f"cubin-sections-{name}.csv"), secs)
    open(os.path.join(OUT, "sections", f"readelf-S-W-cubin-{name}.txt"), "w").write(run(["readelf", "-S", "-W", cubin]))
    r["cubin_sections"] = len(secs) - 1
    r["sections"] = {s[1]: s for s in secs}
    dbg = [s for s in secs if s[1] == ".nv_debug_ptx_txt"]
    r["nv_debug_ptx_txt_bytes"] = dbg[0][5] if dbg else 0
    texts = [s for s in secs if s[1].startswith(".text.")]
    r["text_sections"] = len(texts)
    kernel = max(texts, key=lambda s: s[5])
    r["kernel_text_section"] = kernel[1]
    kname = kernel[1][len(".text."):]
    r["sections"] = {s[1].replace(kname, "<kernel>"): s for s in secs}      # keyed by the section name with the mangled kernel name written <kernel>
    r["kernel_text_bytes"] = kernel[5]
    r["kernel_text_sha256"] = hashlib.sha256(section_bytes(cubin, kernel[4], kernel[5])).hexdigest()
    r["text_sha256"] = {s[1]: hashlib.sha256(section_bytes(cubin, s[4], s[5])).hexdigest() for s in texts}
    # the embedded PTX
    ptx_dir = os.path.join(work, "ptx")
    os.makedirs(ptx_dir)
    run(["cuobjdump", "-xptx", "all", binary], cwd=ptx_dir)
    ptxs = sorted(f for f in os.listdir(ptx_dir) if f.endswith(".ptx"))
    r["ptx_files"] = len(ptxs)
    r["ptx_bytes"] = sum(os.path.getsize(os.path.join(ptx_dir, f)) for f in ptxs)
    r["ptx_sha256"] = sha(os.path.join(ptx_dir, ptxs[0])) if len(ptxs) == 1 else ""
    r["ptx_loc_lines"] = sum(1 for f in ptxs for line in open(os.path.join(ptx_dir, f), errors="replace") if line.lstrip().startswith(".loc"))
    r["ptx_file_lines"] = sum(1 for f in ptxs for line in open(os.path.join(ptx_dir, f), errors="replace") if line.lstrip().startswith(".file"))
    # what .nv_debug_ptx_txt holds, against the extracted PTX (data only)
    if dbg and len(ptxs) == 1:
        data = section_bytes(cubin, dbg[0][4], dbg[0][5])
        ptx = open(os.path.join(ptx_dir, ptxs[0]), "rb").read()
        blank = b"\0".join(b"" if x.lstrip().startswith((b".loc", b".file")) else x for x in ptx.split(b"\n"))
        prefix = next((i for i, (x, y) in enumerate(zip(data, blank)) if x != y), min(len(data), len(blank)))
        r["debug_ptx_note"] = (f".nv_debug_ptx_txt: {len(data):,} B; first 48 bytes {data[:48]!r}; {data.count(b'\0'):,} NUL bytes, the extracted PTX has {ptx.count(b'\n'):,} line ends; "
                               f"byte-equal to the extracted PTX: {data == ptx}; byte-equal to the extracted PTX with every line end written as NUL and the .loc/.file lines left empty "
                               f"({len(blank):,} B): {data == blank}, the first {prefix:,} B equal; at byte {prefix:,} the section has {data[prefix:prefix + 24]!r}, the transformed PTX {blank[prefix:prefix + 24]!r}")
    else:
        r["debug_ptx_note"] = ".nv_debug_ptx_txt: absent" if not dbg else f".nv_debug_ptx_txt: {dbg[0][5]:,} B; {len(ptxs)} PTX files, not compared"
    # the SASS as the sweep reads it
    sass = run(["cuobjdump", "-arch", ARCH, "-sass", binary])
    sass_path = os.path.join(work, f"sass-{name}.txt")
    open(sass_path, "w").write(sass)
    funcs = st.split_functions(sass)
    r["sass_functions"] = len(funcs)
    fname, body = max(funcs.items(), key=lambda kv: len(kv[1]))
    norm = st.normalise_sass(body, rename=False)
    r["kernel_name"] = fname
    r["sass_instructions_recount"] = st.classify(norm)[0]
    r["sass_normalised_sha256"] = hashlib.sha256("\n".join(norm).encode()).hexdigest()
    r["sass_text"] = sass
    return r


def sweep_row(n, k):
    path = os.path.join(S, "out", k, f"e3_lineinfo_{n}_{k}.csv")
    rows = [x for x in csv.DictReader(line for line in open(path) if not line.startswith("#"))]
    assert len(rows) == 1, path
    return rows[0]


def phases(n, k):
    """every row of the nvcc --time file: (phase, ms)."""
    path = os.path.join(S, "out", k, "nvcc-time", f"ad1dbbb_A_{n}_rep0.time.csv")
    out = []
    for r in csv.reader(open(path), skipinitialspace=True):
        if len(r) == 8 and r[7].strip() == "ms" and r[6].strip().replace(".", "", 1).isdigit():
            out.append((r[1].strip(), float(r[6])))
    return out


def masked(sass):
    """the cuobjdump -sass text without the lines that name the input file."""
    return [line for line in sass.splitlines() if "identifier" not in line]


def main():
    for d in ("sections", "listings"):
        os.makedirs(os.path.join(OUT, d))
    work = os.path.join(S, "analysis-work")
    res = {}
    for name, n, k in BUILDS:
        binary = os.path.join(S, f"work-{k}", f"ad1dbbb_A_{n}")
        res[name] = analyse(name, binary, os.path.join(work, name))
        res[name]["csv"] = sweep_row(n, k)
        res[name]["phases"] = phases(n, k)
        res[name]["n"], res[name]["k"] = n, k
    rec = {}
    for name, n in RECORD:
        rec[name] = analyse(name, os.path.join(RECBIN, f"9e20bd4e_A_{n}"), os.path.join(work, name))
        rec[name]["n"] = n
    recrows = {int(r["n"]): r for r in csv.DictReader(line for line in open(RECCSV) if not line.startswith("#"))}

    # one row per build
    for name in list(res) + list(rec):
        r = res.get(name) or rec[name]
        open(os.path.join(OUT, "listings", f"fatbin-entries-{name}.txt"), "w").write("\n".join(r["fatbin_entries"]) + "\n")
    cols = ["build", "n", "lineinfo", "status", "output_file_bytes", "nv_fatbin_bytes", "elf_entries", "ptx_entries", "cubins", "extracted_cubins", "cubin_file",
            "cubin_bytes", "cubin_bytes_sweep", "sweep_took_kernel_cubin", "cubin_sections",
            "ptx_files", "ptx_bytes", "ptx_loc_lines", "ptx_file_lines", "nv_debug_ptx_txt_bytes", "registers", "spill_stores", "spill_loads", "stack_bytes",
            "cmem0_bytes", "sass_instructions", "sass_instructions_recount", "text_bytes", "kernel_text_bytes", "kernel_text_sha256", "sass_normalised_sha256",
            "cubin_sha256", "ptx_sha256", "output_file_sha256", "cuda_wall_s", "cuda_user_s", "cuda_sys_s", "cuda_peak_rss_mib", "phase_cudafe_s", "phase_cicc_s",
            "phase_ptxas_s", "phase_gcc_s", "phase_other_s"]
    with open(os.path.join(OUT, "e3_lineinfo.csv"), "w", newline="") as f:
        f.write("# E3-LINEINFO: variant A at N = 1,000 and 4,000, compiled with (L) and without (N) -lineinfo; FKL ad1dbbb, fkl-benchmarks aa788652; nvcc 13.4.92, sm_89 + PTX\n")
        f.write("# sizes in bytes; cubin_bytes = the cubin re-extracted by analyse.py (cuobjdump -arch sm_89 -xelf all), cubin_bytes_sweep = the sweep's own column;"
                " cuda_peak_rss_mib = the sweep's cuda_peak_rss_mb column (GNU time KiB / 1024, i.e. MiB); times from GNU time and nvcc --time (by-product, one compile each)\n")
        w = csv.writer(f)
        w.writerow(cols)
        for name, n, k in BUILDS:
            r, c = res[name], res[name]["csv"]
            w.writerow([name, n, "yes" if k == "L" else "no", c["status"], r["output_file_bytes"], r["nv_fatbin_bytes"], r["elf_entries"], r["ptx_entries"], r["cubins"],
                        r["extracted_cubins"], r["cubin_file"], r["cubin_bytes"], c["cubin_bytes"], "yes" if int(c["cubin_bytes"]) == r["cubin_bytes"] else "no",
                        r["cubin_sections"], r["ptx_files"], r["ptx_bytes"], r["ptx_loc_lines"], r["ptx_file_lines"], r["nv_debug_ptx_txt_bytes"], c["registers"],
                        c["spill_stores"], c["spill_loads"], c["stack_bytes"], c["cmem0_bytes"], c["sass_instructions"], r["sass_instructions_recount"], c["text_bytes"],
                        r["kernel_text_bytes"], r["kernel_text_sha256"], r["sass_normalised_sha256"], r["cubin_sha256"], r["ptx_sha256"], r["output_file_sha256"],
                        c["cuda_wall_s"], c["cuda_user_s"], c["cuda_sys_s"], c["cuda_peak_rss_mb"], c["phase_cudafe_s"], c["phase_cicc_s"], c["phase_ptxas_s"],
                        c["phase_gcc_s"], c["phase_other_s"]])
    # the record's binaries, the same quantities (files only)
    with open(os.path.join(OUT, "record-binaries.csv"), "w", newline="") as f:
        f.write(f"# the record's programs (results/rtx4090/e3-compile/repeat-pr423-9e20bd4e; the last of the three compiles of each length, kept in {RECBIN}), read by analyse.py\n")
        w = csv.writer(f)
        rc = ["build", "n", "output_file_bytes", "nv_fatbin_bytes", "elf_entries", "ptx_entries", "cubins", "extracted_cubins", "cubin_bytes", "cubin_bytes_record_table",
              "cubin_sections", "ptx_bytes", "ptx_loc_lines",
              "nv_debug_ptx_txt_bytes", "kernel_text_bytes", "kernel_text_sha256", "sass_instructions_recount", "sass_normalised_sha256", "cubin_sha256"]
        w.writerow(rc)
        for name, n in RECORD:
            r = rec[name]
            w.writerow([name, n, r["output_file_bytes"], r["nv_fatbin_bytes"], r["elf_entries"], r["ptx_entries"], r["cubins"], r["extracted_cubins"], r["cubin_bytes"],
                        recrows[n]["cubin_bytes"], r["cubin_sections"], r["ptx_bytes"],
                        r["ptx_loc_lines"], r["nv_debug_ptx_txt_bytes"], r["kernel_text_bytes"], r["kernel_text_sha256"], r["sass_instructions_recount"],
                        r["sass_normalised_sha256"], r["cubin_sha256"]])
    # the nvcc --time phases, every row
    with open(os.path.join(OUT, "nvcc-time-phases.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["build", "phase", "ms"])
        for name, n, k in BUILDS:
            for ph, ms in res[name]["phases"]:
                w.writerow([name, ph, ms])

    md = ["# E3-LINEINFO comparisons (analyse.py)", ""]
    md += ["## The entries of each fat binary (cuobjdump -elf; listings/fatbin-entries-*.txt)", "",
           "| build | entry | kind | compressed | identifier | sections | sum of section sizes (B) |", "|---|---:|---|---|---|---:|---:|"]
    for name in list(res) + list(rec):
        r = res.get(name) or rec[name]
        for line in r["fatbin_entries"]:
            if not line.startswith("entry "):
                continue
            head = line.split(": ", 1)[1]
            kind = head.split(";")[0]
            md.append(f"| {name} | {line.split(':')[0][6:]} | {kind} | {'yes' if '; compressed' in head else 'no'} | "
                      f"{'yes' if 'identifier = ' in head else 'none'} | | |")
        ents = [x for x in r["fatbin_entries"]]
        # the section counts and sums of the ELF entries, in order
        elf_info = [x.strip() for x in ents if x.strip().endswith(" B") and "sections, sum of section sizes" in x]
        rows = [i for i, x in enumerate(md) if x.startswith(f"| {name} |") and "| ELF |" in x]
        for i, info in zip(rows, elf_info):
            cnt = info.split(" sections")[0]
            tot = info.split("sum of section sizes ")[1][:-2]
            md[i] = md[i][: md[i].rindex("| | |")] + f"| {cnt} | {tot} |"
    md.append("")
    for name in list(res) + list(rec):
        r = res.get(name) or rec[name]
        md.append(f"- {name}: cuobjdump -lelf lists {r['elf_entries']} ELF and {r['ptx_entries']} PTX entries; -xelf all leaves {r['cubins']} .cubin file(s): {r['extracted_cubins']}")
    md.append("")
    # L against N
    for n in (1000, 4000):
        L, N = res[f"{n}-L"], res[f"{n}-N"]
        md += [f"## N = {n:,}: with -lineinfo (L) against without (N)", ""]
        same_text = L["text_sha256"] == N["text_sha256"]
        md.append(f"- .text sections: L {len(L['text_sha256'])}, N {len(N['text_sha256'])}; names equal: {sorted(L['text_sha256']) == sorted(N['text_sha256'])}; "
                  f"bytes identical (sha256 of every .text section): {'yes' if same_text else 'NO'}")
        md.append(f"- kernel .text: {L['kernel_text_bytes']:,} B (L) / {N['kernel_text_bytes']:,} B (N); sha256 {L['kernel_text_sha256'][:16]}… / {N['kernel_text_sha256'][:16]}…")
        md.append(f"- SASS of the kernel, normalised as the sweep does: {'identical' if L['sass_normalised_sha256'] == N['sass_normalised_sha256'] else 'DIFFERENT'} "
                  f"({L['sass_instructions_recount']:,} / {N['sass_instructions_recount']:,} instructions); kernel name equal: {L['kernel_name'] == N['kernel_name']}")
        ml, mn = masked(L["sass_text"]), masked(N["sass_text"])
        fl, fn = os.path.join(S, "analysis-work", f"{n}-L", "sass-masked.txt"), os.path.join(S, "analysis-work", f"{n}-N", "sass-masked.txt")
        open(fl, "w").write("\n".join(ml) + "\n")
        open(fn, "w").write("\n".join(mn) + "\n")
        d = subprocess.run(["diff", fl, fn], capture_output=True, text=True).stdout.splitlines()
        changed = [x for x in d if x.startswith(("<", ">"))]
        md.append(f"- complete cuobjdump -sass text (all functions, encodings and addresses included), the lines naming the input file removed "
                  f"({len(L['sass_text'].splitlines()) - len(ml)} in L, {len(N['sass_text'].splitlines()) - len(mn)} in N): {len(ml):,} / {len(mn):,} lines; "
                  f"diff L N gives {len(changed)} changed line(s): " + "; ".join(f"`{x.strip()}`" for x in changed))
        c1, c2 = L["csv"], N["csv"]
        q = ["registers", "spill_stores", "spill_loads", "stack_bytes", "cmem0_bytes", "sass_instructions", "text_bytes"]
        md.append("- ptxas and sweep quantities: " + "; ".join(f"{x} {c1[x]} / {c2[x]}{'' if c1[x] == c2[x] else ' (DIFFER)'}" for x in q))
        md.append(f"- cubin: {L['cubin_bytes']:,} B (L) / {N['cubin_bytes']:,} B (N), difference {L['cubin_bytes'] - N['cubin_bytes']:,} B; sections {L['cubin_sections']} / {N['cubin_sections']}")
        md.append(f"- L {L['debug_ptx_note']}")
        md.append(f"- N {N['debug_ptx_note']}")
        md.append(f"- output file of the sweep: {L['output_file_bytes']:,} / {N['output_file_bytes']:,} B; .nv_fatbin {L['nv_fatbin_bytes']:,} / {N['nv_fatbin_bytes']:,} B; "
                  f"PTX extracted {L['ptx_bytes']:,} / {N['ptx_bytes']:,} B (.loc lines {L['ptx_loc_lines']:,} / {N['ptx_loc_lines']:,}; .file lines {L['ptx_file_lines']} / {N['ptx_file_lines']})")
        only_l = [s for nm, s in L["sections"].items() if nm not in N["sections"]]
        only_n = [s for nm, s in N["sections"].items() if nm not in L["sections"]]
        md += ["", "Sections only in L (with -lineinfo):", "", "| section | type | bytes |", "|---|---|---:|"]
        md += [f"| `{s[1]}` | {type_name(s[2])} | {s[5]:,} |" for s in sorted(only_l, key=lambda s: -s[5])]
        md.append(f"| sum | | {sum(s[5] for s in only_l):,} |")
        md += ["", "Sections only in N: " + (", ".join(f"`{s[1]}` {s[5]:,} B" for s in only_n) or "none"), ""]
        both = [(nm, L["sections"][nm], N["sections"][nm]) for nm in L["sections"] if nm in N["sections"] and nm]
        dif = [(nm, a, b) for nm, a, b in both if a[5] != b[5] or a[2] != b[2]]
        md += ["Sections in both whose size or type differs:", "", "| section | L bytes | N bytes | L - N |", "|---|---:|---:|---:|"]
        md += [f"| `{nm}` | {a[5]:,} | {b[5]:,} | {a[5] - b[5]:+,} |" for nm, a, b in dif]
        md.append(f"| sum | {sum(a[5] for _, a, _ in dif):,} | {sum(b[5] for _, _, b in dif):,} | {sum(a[5] - b[5] for _, a, b in dif):+,} |")
        md.append("")
        md.append(f"Sections in both with equal size: {len(both) - len(dif)}. The sum of the sizes of all sections is {sum(s[5] for s in L['sections'].values()):,} (L) and "
                  f"{sum(s[5] for s in N['sections'].values()):,} (N); the rest of each cubin file (ELF header, program and section headers, alignment) is "
                  f"{L['cubin_bytes'] - sum(s[5] for s in L['sections'].values() if s[2] != 8):,} / {N['cubin_bytes'] - sum(s[5] for s in N['sections'].values() if s[2] != 8):,} B "
                  "(NOBITS sections take no file space).")
        md.append("")
    # L against the record
    md += ["## L against the record (repeat-pr423-9e20bd4e), as data", ""]
    q = [("cubin_bytes", "cubin_bytes"), ("registers", "registers"), ("spill_stores", "spill_stores_bytes"), ("spill_loads", "spill_loads_bytes"), ("stack_bytes", "stack_bytes"),
         ("cmem0_bytes", "cmem0_bytes_ptxas"), ("sass_instructions", "sass_instructions"), ("text_bytes", "text_bytes")]
    md += ["| N | quantity | record (e3_table_chains.csv) | L (sweep CSV) | equal |", "|---:|---|---:|---:|---|"]
    for n in (1000, 4000):
        c, rr = res[f"{n}-L"]["csv"], recrows[n]
        for mine, theirs in q:
            md.append(f"| {n:,} | {mine} | {int(rr[theirs]):,} | {int(c[mine]):,} | {'yes' if int(rr[theirs]) == int(c[mine]) else 'no'} |")
    md.append("")
    for n in (1000, 4000):
        L, R = res[f"{n}-L"], rec[f"record-{n}"]
        md += [f"### N = {n:,}: L against the record's program file (`9e20bd4e_A_{n}`)", ""]
        md.append(f"- kernel .text bytes identical: {'yes' if L['kernel_text_sha256'] == R['kernel_text_sha256'] else 'NO'}; normalised SASS identical: "
                  f"{'yes' if L['sass_normalised_sha256'] == R['sass_normalised_sha256'] else 'NO'}; cubin {R['cubin_bytes']:,} (record) / {L['cubin_bytes']:,} (L)")
        names = sorted(set(L["sections"]) | set(R["sections"]), key=lambda nm: -max(L["sections"].get(nm, (0,) * 6)[5], R["sections"].get(nm, (0,) * 6)[5]))
        dif = [nm for nm in names if nm and L["sections"].get(nm, (0,) * 6)[5] != R["sections"].get(nm, (0,) * 6)[5]]
        md += ["", "| section | record bytes | L bytes | L - record |", "|---|---:|---:|---:|"]
        for nm in dif:
            a = R["sections"].get(nm)
            b = L["sections"].get(nm)
            md.append(f"| `{nm}` | {a[5] if a else 'absent'} | {b[5] if b else 'absent'} | {(b[5] if b else 0) - (a[5] if a else 0):+,} |")
        md.append(f"\nSections of equal size: {sum(1 for nm in names if nm and nm not in dif)}; output file {R['output_file_bytes']:,} (record) / {L['output_file_bytes']:,} (L); "
                  f"PTX {R['ptx_bytes']:,} / {L['ptx_bytes']:,}; .nv_fatbin {R['nv_fatbin_bytes']:,} / {L['nv_fatbin_bytes']:,}")
        md.append("")
    import re
    kern = sorted({r["kernel_name"] for r in list(res.values()) + list(rec.values())})
    md.insert(1, "")
    md.insert(2, "The mangled kernel name (fk::launchDPP_Kernel<...> at FKL ad1dbbb, fk::launchTransformDPP_Kernel<...> in the record's programs, FKL 9e20bd4e) is written "
              "`<kernel>` in this file, and sections are matched by that masked name; the full names are in sections/*.csv. Kernel names: " +
              "; ".join(f"{len(k):,} characters, sha256 {hashlib.sha256(k.encode()).hexdigest()[:16]}… ("
                        + ", ".join(b for b, r in list(res.items()) + list(rec.items()) if r["kernel_name"] == k) + ")" for k in kern))
    text = re.sub(r"_ZN2fk[0-9]+launch[A-Za-z]*DPP_Kernel[A-Za-z0-9_]+", "<kernel>", "\n".join(md) + "\n")
    open(os.path.join(OUT, "compare.md"), "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
