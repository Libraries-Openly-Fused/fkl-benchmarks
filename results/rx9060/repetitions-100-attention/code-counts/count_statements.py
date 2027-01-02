#!/usr/bin/env python3
"""E21 code counts (Table III): the statements a user writes for the E21 pipeline in each row, counted from cross-library/ at a commit.
Reads the sources with `git show <commit>:cross-library/<file>` (nothing is built or run), counts every region of counts.csv by the rule
below, prints the counts per region and row, and exits non-zero if a count or a check differs from counts.csv (or alternatives.csv).

  count_statements.py <commit> [--csv counts.csv] [--alternatives alternatives.csv] [--repo <git checkout>]

THE RULE (unit: statements)
  C++ (e21_cross_library.cu, e21_halide.cpp): in the comment- and string-free text of a region, every ';' at parenthesis depth 0, plus
      every `for` and every `if`, plus every function definition. The function definitions are listed in counts.csv (the line of the
      function's name); the script also finds them (a name, its parameter list, then '{') and stops if the two lists differ. A region whose
      label ends in "!noif" does not count its `if` (the Halide row's `if (gpu)`, the switch of its CPU test, which a user does not write).
  Python (e21_tvm.py, e21_torch.py, e21_jax.py, e21_triton.py): every statement of the function's body (ast; nested statements included),
      without the def line and the docstring. A decorator (@jax.jit, @triton.jit) and the torch.compile line count 1 statement each.
  Physical lines: the lines of the regions that are neither blank nor comment-only.
REGIONS (counts.csv, column regions): "label=A-B" or "label=A", separated by "; ".
  C++: the label is the region's part (call, host <name>, gpu <name>); the lines A-B are counted as above.
  Python: a function's name (its body must span A-B), "@<decorator>" (that decorator on line A, e.g. @jax.jit, @triton.jit),
      "torch.compile" (the assignment on line A whose value calls torch.compile), or "line" (the statements that start on line A; used by
      alternatives.csv).
CHECKS: gpu_code is yes or no. Every gpu_code_at line lies in the row's regions and holds its words; a CUDA C++ (.cu) yes line also holds
  __device__ or __global__ (halide's yes lines are Halide code, the Funcs and the GPU schedule from which Halide generates the kernel); a C++
  row without GPU code has neither word in its regions. Every own_compiler_at line holds its token. yes and no agree with these columns.
"""
import argparse
import ast
import csv
import os
import re
import subprocess
import sys

ap = argparse.ArgumentParser()
ap.add_argument("commit")
here = os.path.dirname(os.path.abspath(__file__))
ap.add_argument("--csv", default=os.path.join(here, "counts.csv"))
ap.add_argument("--alternatives", default=os.path.join(here, "alternatives.csv"))
ap.add_argument("--repo", default=here)
a = ap.parse_args()
problems = []


def path(name):
    # E21-RPP (results/rx9060/e21-cross-library-rpp): a file name with a directory is a path from the repository root (rpp/e21_rpp.h)
    return name if "/" in name else f"cross-library/{name}"


def source(name):
    r = subprocess.run(["git", "-C", a.repo, "show", f"{a.commit}:{path(name)}"], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"{path(name)} does not exist at {a.commit}: the rows of {os.path.basename(a.csv)} need a commit that holds all "
                         f"their files (the triton and halide rows: main 7988975 or later)")
    return r.stdout


def strip_cpp(text):
    """The text with every comment blanked (its characters, the markers included, become spaces) and the contents of every string and
    character literal blanked (the quotes stay); newlines are kept, so line i of the result is line i of the source."""
    out, i, n, state = [], 0, len(text), "code"
    while i < n:
        c = text[i]
        if state == "code":
            if text.startswith("//", i):
                state = "line"; out.append("  "); i += 2; continue
            if text.startswith("/*", i):
                state = "block"; out.append("  "); i += 2; continue
            if c in "\"'":
                state = c; out.append(c); i += 1; continue
            out.append(c); i += 1
        elif state == "line":
            if c == "\n":
                state = "code"; out.append("\n")
            else:
                out.append(" ")
            i += 1
        elif state == "block":
            if text.startswith("*/", i):
                state = "code"; out.append("  "); i += 2; continue
            out.append("\n" if c == "\n" else " "); i += 1
        else:   # inside a string (") or a character literal (')
            if c == "\\":
                out.append("  "); i += 2; continue
            if c == state:
                state = "code"; out.append(c); i += 1; continue
            if c == "\n":
                raise SystemExit("an unterminated literal")
            out.append(" "); i += 1
    return "".join(out)


KEYWORDS = {"if", "for", "while", "switch", "return", "sizeof", "catch", "static_cast", "reinterpret_cast", "const_cast", "dynamic_cast",
            "decltype", "alignof", "static_assert", "noexcept",
            "constexpr"}   # Part E: `if constexpr (...) {` (e16_attention.cu's tile switch) is not a function definition


def cpp_definitions(code_lines, lo, hi):
    """The lines (lo..hi) on which a function definition starts: a name (or operator()), its parameter list, optional qualifiers, then '{'."""
    text = "\n".join(code_lines[lo - 1:hi])
    found = set()
    for m in re.finditer(r"(\boperator\s*\(\s*\)|\b[A-Za-z_]\w*)\s*\(", text):
        name = m.group(1)
        if name in KEYWORDS or text[:m.start()].rstrip().endswith((".", "->")):
            continue
        depth, j = 0, m.end() - 1
        while j < len(text):
            depth += {"(": 1, ")": -1}.get(text[j], 0)
            if depth == 0:
                break
            j += 1
        rest = text[j + 1:]
        q = re.match(r"\s*((const|noexcept|override|final)\s*)*\{", rest)
        if q:
            found.add(lo + text[:m.start()].count("\n"))
    return found


def count_cpp(code_lines, lo, hi, count_if=True):
    """(statements without the definitions, physical lines) of lines lo..hi: ';' at parenthesis depth 0, plus for and (unless count_if is
    False) if."""
    depth, semis, kw, phys = 0, 0, 0, 0
    for ln in code_lines[lo - 1:hi]:
        if ln.strip():
            phys += 1
        kw += len(re.findall(r"\b(for|if)\b" if count_if else r"\bfor\b", ln))
        for ch in ln:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            elif ch == ";" and depth == 0:
                semis += 1
    if depth != 0:
        problems.append(f"lines {lo}-{hi}: the parentheses are not balanced (depth {depth} at the end)")
    return semis + kw, phys


def parse_regions(s):
    out = []
    for part in [p.strip() for p in s.split(";") if p.strip()]:
        label, rng = part.rsplit("=", 1)
        lo, _, hi = rng.partition("-")
        out.append((label.strip(), int(lo), int(hi or lo)))
    return out


def count_python(src, tree, label, lo, hi):
    """(statements, physical lines) of one Python region."""
    lines = src.splitlines()
    if label.startswith("@"):
        ok = any(isinstance(f, ast.FunctionDef) and any(ast.unparse(d) == label[1:] and d.lineno == lo for d in f.decorator_list) for f in ast.walk(tree))
        if not ok:
            problems.append(f"line {lo}: no {label} decorator")
        return 1, 1
    if label == "torch.compile":
        ok = any(isinstance(s, ast.Assign) and s.lineno == lo and isinstance(s.value, ast.Call) and ast.unparse(s.value.func) == "torch.compile"
                 for s in ast.walk(tree))
        if not ok:
            problems.append(f"line {lo}: no assignment of torch.compile(...)")
        return 1, 1
    if label == "line":
        st = [s for s in ast.walk(tree) if isinstance(s, ast.stmt) and s.lineno == lo]
        if not st:
            problems.append(f"line {lo}: no statement starts there")
        return len(st), sum(1 for k in range(lo, hi + 1) if lines[k - 1].strip() and not lines[k - 1].strip().startswith("#"))
    fns = [f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef) and f.name == label]
    if len(fns) != 1:
        problems.append(f"{label}: {len(fns)} functions of that name")
        return 0, 0
    f = fns[0]
    body = f.body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
        body = body[1:]   # the docstring
    first, last = body[0].lineno, f.end_lineno
    if (first, last) != (lo, hi):
        problems.append(f"{label}: its body spans {first}-{last}, counts.csv says {lo}-{hi}")
    stmts = sum(1 for s in body for x in ast.walk(s) if isinstance(x, ast.stmt))
    phys = sum(1 for k in range(first, last + 1) if lines[k - 1].strip() and not lines[k - 1].strip().startswith("#"))
    return stmts, phys


cache = {}


def is_cpp(name):
    return name.endswith((".cu", ".cpp", ".h", ".hip", ".hip.in"))   # E21-RPP: also .h (rpp/e21_rpp.h); E16-ROCM: also .hip and the CMake template of CK's tiles


def load(name):
    if name not in cache:
        src = source(name)
        cache[name] = (src, strip_cpp(src).split("\n") if is_cpp(name) else None, ast.parse(src) if name.endswith(".py") else None)
    return cache[name]


def count_row(name, regions, defs_listed, out_lines, label):
    src, code, tree = load(name)
    total = phys = 0
    parts = {}
    if is_cpp(name):
        found = set()
        for lab, lo, hi in regions:
            s, p = count_cpp(code, lo, hi, count_if=not lab.endswith("!noif"))
            d = cpp_definitions(code, lo, hi)
            found |= d
            total += s + len(d); phys += p
            kind = lab.split()[0]
            parts[kind] = parts.get(kind, 0) + s + len(d)
            out_lines.append(f"    {lab:28} {lo}-{hi}: {s + len(d):3} statements ({s} by ';', for and if; {len(d)} definition(s){': ' + ', '.join(map(str, sorted(d))) if d else ''}), {p} physical lines")
        if defs_listed is not None and found != defs_listed:
            problems.append(f"{label}: function definitions found {sorted(found)}, counts.csv lists {sorted(defs_listed)}")
    else:
        for lab, lo, hi in regions:
            s, p = count_python(src, tree, lab, lo, hi)
            total += s; phys += p
            out_lines.append(f"    {lab:28} {lo}-{hi}: {s:3} statements, {p} physical lines")
    return total, phys, parts


def line_text(name, k, cleaned=False):
    src, code, _ = load(name)
    return (code if cleaned and code else src.splitlines())[k - 1]


print(f"E21 code counts at {subprocess.run(['git', '-C', a.repo, 'rev-parse', a.commit], check=True, capture_output=True, text=True).stdout.strip()} "
      f"(read with git show; regions and expected counts: {os.path.basename(a.csv)}, {os.path.basename(a.alternatives)})")
rows = list(csv.DictReader(open(a.csv)))
results = {}
for r in rows:
    name, regions = r["file"], parse_regions(r["regions"])
    defs = {int(x) for x in r["function_definition_lines"].split(";") if x.strip()} if is_cpp(name) else None
    lines = []
    total, phys, parts = count_row(name, regions, defs, lines, r["row"])
    results[r["row"]] = (r, regions)
    ok = total == int(r["statements"]) and phys == int(r["physical_lines"])
    if not ok:
        problems.append(f"{r['row']}: counted {total} statements and {phys} physical lines, counts.csv says {r['statements']} and {r['physical_lines']}")
    split = (" (" + ", ".join(f"{k} {v}" for k, v in parts.items()) + ")") if len(parts) > 1 else ""
    print(f"{r['row']:19} {name}: statements {total}{split} [counts.csv {r['statements']}], physical lines {phys} [counts.csv {r['physical_lines']}]"
          f"{'' if ok else '  DIFFERENT'}")
    print("\n".join(lines))
    # the GPU-code and own-compiler columns
    gpu_at = [x.strip() for x in r["gpu_code_at"].split(";") if x.strip()]
    if r["gpu_code"] not in ("yes", "no") or (r["gpu_code"] == "yes") != bool(gpu_at):
        problems.append(f"{r['row']}: gpu_code {r['gpu_code']} with gpu_code_at '{r['gpu_code_at']}'")
    for g in gpu_at:
        m = re.match(r"(\S+):(\d+) (.+)$", g)
        f, k, words = m.group(1), int(m.group(2)), m.group(3).split()
        t = line_text(f, k)
        if f != name or not any(lo <= k <= hi for _, lo, hi in regions) or not all(w in t for w in words[:-1]) \
                or words[-1].split("::")[-1] not in t \
                or (r["gpu_code"] == "yes" and f.endswith((".cu", ".hip")) and not any(w in t for w in ("__device__", "__global__"))):
            problems.append(f"{r['row']}: gpu_code_at {g}: the line is '{t.strip()[:100]}'")
    if r["gpu_code"] == "no" and is_cpp(name):
        _, code, _ = load(name)
        if any(re.search(r"__(device|global)__", code[k - 1]) for _, lo, hi in regions for k in range(lo, hi + 1)):
            problems.append(f"{r['row']}: no GPU code in counts.csv, but its regions hold __device__ or __global__")
    comp_at = [x.strip() for x in r["own_compiler_at"].split(";") if x.strip()]
    if (r["own_compiler"] == "yes") != bool(comp_at):
        problems.append(f"{r['row']}: own_compiler {r['own_compiler']} with own_compiler_at '{r['own_compiler_at']}'")
    for g in comp_at:
        m = re.match(r"(\S+):(\d+) (\S+)$", g)
        t = line_text(m.group(1), int(m.group(2)))
        if m.group(3) not in t:
            problems.append(f"{r['row']}: own_compiler_at {g}: the line is '{t.strip()[:100]}'")
    print(f"    GPU code: {r['gpu_code']}{' (' + r['gpu_code_at'] + ')' if gpu_at else ''}; own compiler: {r['own_compiler']}"
          f"{' (' + r['own_compiler_at'] + ')' if comp_at else ''}")

print("\nThe alternatives (alternatives.csv): the row's regions with these added or removed, counted by the same rule")
for r in csv.DictReader(open(a.alternatives)):
    base, regions = results[r["row"]]
    add, remove = parse_regions(r["add"]), parse_regions(r["remove"])
    new = [x for x in regions if (x[1], x[2]) not in {(lo, hi) for _, lo, hi in remove}] + add
    if len(new) != len(regions) - len(remove) + len(add):
        problems.append(f"alternative {r['choice']} {r['row']}: a region to remove is not one of the row's")
    lines = []
    total, _, _ = count_row(base["file"], new, None, lines, r["row"])
    ok = total == int(r["statements"])
    if not ok:
        problems.append(f"alternative {r['choice']} {r['row']}: counted {total}, alternatives.csv says {r['statements']}")
    print(f"  ({r['choice']}) {r['row']:19} {r['change']}: {base['statements']} -> {total} [alternatives.csv {r['statements']}]{'' if ok else '  DIFFERENT'}")

print("\n" + ("every count and check equals counts.csv and alternatives.csv" if not problems else "DIFFERENCES:\n  " + "\n  ".join(problems)))
sys.exit(1 if problems else 0)
