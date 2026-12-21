#!/usr/bin/env python3
"""E16-COMPOSE probe: the record's extract of an nvrtc-shim log (CPU only; reads the log, writes two files; prints counts only).

  probe_shim_extract.py <nvrtc-shim-<pid>.log> --hashes out-hashes.txt --errors out-error-lines.txt

The record rules (coordinator, 2026-12-21):
1. Options: each option's length and SHA-256 only, never the bytes. Nothing is decoded.
2. NVRTC logs: only the error lines verbatim (file, line, message) and the "N errors detected" line; the quoted source lines and the caret lines are
   dropped. The full logs and the sources stay in scratch, local only.
The hashes file gives, per nvrtcCompileProgram call: its number, result and time; the program name and the function that created it; the source's
length and SHA-256 (as the shim logged them: the shim hashed the bytes cuDNN passed); per header the include name's length and SHA-256 (the
name's bytes are not written either) and the header's length and SHA-256 (as logged); the __nvrtcCPEx attributes (kind, value) as logged; per option
its length in bytes and SHA-256 (computed here from the logged line); the program log's size. The lines of the shim's own start and exit (the
library paths and the per-function call counts) are copied as they are. A destroyed program's line (CUBIN and PTX sizes) is copied as it is.
The error-lines file gives, per call, the program log's lines that match `<file>(<line>): error: ...` or `<file>(<line>): catastrophic error: ...`
and the `N error(s) detected in the compilation of ...` line; every other line of the program log is dropped and counted.
"""
import argparse, hashlib, re

ap = argparse.ArgumentParser()
ap.add_argument("log"); ap.add_argument("--hashes", required=True); ap.add_argument("--errors", required=True)
a = ap.parse_args()
raw = open(a.log, "rb").read()
text = raw.decode("utf-8", errors="surrogateescape")
lines = text.split("\n")
H, E = [f"# extract of {a.log.split('/')[-1]} ({len(raw)} bytes, sha256 {hashlib.sha256(raw).hexdigest()}); the log stays in scratch"], [f"# error lines of {a.log.split('/')[-1]}"]
ERR = re.compile(r"^.*\(\d+\): (catastrophic )?error: .*$")
DET = re.compile(r"^\d+ errors? detected in the compilation of .*$")
counts = dict(calls=0, options=0, error_lines=0, detected_lines=0, dropped_lines=0, headers=0)
i = 0
while i < len(lines):
    l = lines[i]
    if l.startswith("# nvrtc-shim") or l.startswith("# nvrtcCreateProgram returned") or l.startswith("# __nvrtcCPEx returned") or re.match(r"^#   \w+ \d+$", l):
        H.append(l); i += 1; continue
    if l.startswith("=== nvrtcDestroyProgram"):
        H.append(l); i += 1
        while i < len(lines) and not lines[i].startswith("=== end of destroyed program"):
            l = lines[i]
            m = re.match(r"^  header (\d+) include name (.*): (\d+ bytes, sha256 [0-9a-f]{64}|\(null\))$", l)
            if (l.startswith("program name:") or l.startswith("source:") or l.startswith("headers:") or l.startswith("__nvrtcCPEx attributes:")
                    or re.match(r"^  attribute \d+: kind -?\d+, value 0x[0-9a-f]+$", l) or l.startswith("program: not created") or l.startswith("nvrtcGetCUBINSize")):
                H.append(l); i += 1; continue
            if m:
                counts["headers"] += 1
                nb = m.group(2).encode("utf-8", errors="surrogateescape")
                H.append(f"  header {m.group(1)} include name: {len(nb)} bytes, sha256 {hashlib.sha256(nb).hexdigest()}; content: {m.group(3)}"); i += 1; continue
            raise SystemExit(f"unexpected line {i + 1} in a destroyed program's block (not written)")
        H.append(lines[i]); i += 1
        continue
    if l.startswith("=== nvrtcCompileProgram #"):
        counts["calls"] += 1
        H.append(l); E.append(l); i += 1
        while i < len(lines) and not lines[i].startswith("=== end #"):
            l = lines[i]
            m = re.match(r"^  header (\d+) include name (.*): (\d+ bytes, sha256 [0-9a-f]{64}|\(null\))$", l)
            if l.startswith("program name:") or l.startswith("source:") or l.startswith("headers:") or l.startswith("__nvrtcCPEx attributes:") or re.match(r"^  attribute \d+: kind -?\d+, value 0x[0-9a-f]+$", l):
                H.append(l); i += 1; continue
            if m:
                counts["headers"] += 1
                nb = m.group(2).encode("utf-8", errors="surrogateescape")
                H.append(f"  header {m.group(1)} include name: {len(nb)} bytes, sha256 {hashlib.sha256(nb).hexdigest()}; content: {m.group(3)}"); i += 1; continue
            if l.startswith("options: "):
                n = int(l.split()[1]); H.append(f"options: {n} (each: length in bytes and SHA-256 of the option string; the bytes are not written)"); i += 1
                for k in range(n):
                    mo = re.match(r"^  \[(\d+)\] (.*)$", lines[i])
                    assert mo and int(mo.group(1)) == k, f"option line {k} not found at line {i + 1}"
                    ob = mo.group(2).encode("utf-8", errors="surrogateescape")
                    H.append(f"  option {k}: {len(ob)} bytes, sha256 {hashlib.sha256(ob).hexdigest()}"); counts["options"] += 1; i += 1
                continue
            mp = re.match(r"^program log \((\d+) bytes\):$", l)
            if mp:
                H.append(f"program log: {mp.group(1)} bytes (kept in scratch; its error lines are in the error-lines file)"); i += 1
                while i < len(lines) and not lines[i].startswith("=== end #"):
                    if ERR.match(lines[i]):
                        E.append(lines[i]); counts["error_lines"] += 1
                    elif DET.match(lines[i]):
                        E.append(lines[i]); counts["detected_lines"] += 1
                    elif lines[i].strip():
                        counts["dropped_lines"] += 1
                    i += 1
                continue
            if l.startswith("program log"):
                H.append(l); i += 1; continue
            raise SystemExit(f"unexpected line {i + 1} inside a call (not written; first 40 characters masked)")
        H.append(lines[i]); E.append(lines[i]); i += 1
        continue
    if l == "":
        i += 1; continue
    raise SystemExit(f"unexpected line {i + 1} outside a call (not written)")
open(a.hashes, "w").write("\n".join(H) + "\n")
open(a.errors, "w").write("\n".join(E) + "\n")
print(f"{a.log.split('/')[-1]}: {counts['calls']} compile calls, {counts['headers']} headers, {counts['options']} options (hashed), "
      f"{counts['error_lines']} error lines and {counts['detected_lines']} 'detected' lines kept, {counts['dropped_lines']} other non-empty log lines dropped")
