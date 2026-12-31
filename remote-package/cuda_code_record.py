#!/usr/bin/env python3
# Copyright 2026 Oscar Amoros Huguet
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Keeps a measured CUDA program with its machine code, and shows later whether another build of it has the same machine code.

  cuda_code_record.py record <program> <new folder> [<other file to keep, such as the build log>...]
      copies the program and the other files to the folder and writes next to them
        *.cubin       the code objects in the program, one per source file and architecture (cuobjdump -xelf); with a number before the name if two have the same one
        code.sass     their disassembly (cuobjdump -sass)
        kernels.tsv   one line per kernel: architecture, bytes of machine code, SHA-256 of it, name
        record.txt    SHA-256 of every file, and the compiler, its version and its options as the code objects name them
      The program is copied first. If cuobjdump is not there, the rest can be made later from the copy.
  cuda_code_record.py compare <A> <B>
      A and B are programs, code objects or folders of `record`. Pairs the kernels by architecture and name and compares their machine code byte by byte; a kernel without a partner is looked for
      by its code. Exit code 0: every kernel of A and B has the same code in the other.

The machine code of a kernel is its .text section, with its relocations and its constants. Line tables, PTX text and paths are not part of it: a build in another folder has other ones. The name
of a kernel in an anonymous namespace holds hashes that depend on the path of the source file; they are set to zero here.
cuobjdump is taken from PATH (scripts/env-cuda13.4.sh) or from the environment variable CUOBJDUMP.
"""
import argparse
import glob
import hashlib
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile

CUOBJDUMP = os.environ.get("CUOBJDUMP", "cuobjdump")
EM_CUDA = 190
CONTAINER = rb"\x50\xed\x55\xba\x01\x00\x10\x00"   # the first 8 bytes of a container of code objects (fatbin); its size is in the next 8
FILE_HASH = re.compile(r"(_GLOBAL__N__|_INTERNAL_)[0-9a-f]{8}(_\d+_\w+?_(?:cu|cpp|cc|cxx)_)([0-9a-f]{8})?")


def without_file_hash(name):
    return FILE_HASH.sub(lambda m: m[1] + "0" * 8 + m[2] + "0" * len(m[3] or ""), name)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    with open(path, "rb") as f:
        return f.read()


def is_code_object(data):
    return data[:4] == b"\x7fELF" and struct.unpack_from("<H", data, 18)[0] == EM_CUDA


def sections_of(data):
    """name -> contents of the sections of a 64-bit ELF file"""
    start, = struct.unpack_from("<Q", data, 40)
    size, count, names = struct.unpack_from("<HHH", data, 58)
    headers = [struct.unpack_from("<IIQQQQIIQQ", data, start + i * size) for i in range(count)]
    contents = [b"" if h[1] == 8 else data[h[4]:h[4] + h[5]] for h in headers]   # type 8: no contents in the file
    return {contents[names][h[0]:contents[names].index(b"\0", h[0])].decode(): c for h, c in zip(headers, contents)}


def printable(data):
    return [s.decode() for s in re.findall(rb"[\x20-\x7e]{3,}", data)]


def kernels_of_code_object(data):
    """[(architecture, bytes of code, SHA-256, name)]"""
    sections = sections_of(data)
    symbols, strings = sections[".symtab"], sections[".strtab"]

    def symbol(index):
        name, = struct.unpack_from("<I", symbols, 24 * index)
        return without_file_hash(strings[name:strings.index(b"\0", name)].decode())

    arch = re.search(r"-arch (\w+)", " ".join(printable(sections.get(".note.nv.tkinfo", b""))))
    kernels = []
    for section, code in sections.items():
        if not section.startswith(".text."):
            continue
        name = section[len(".text."):]
        relocations = sections.get(".rela" + section, b"")
        parts = [code] + [f"{at} {info & 0xffffffff} {addend} {symbol(info >> 32)}".encode() for at, info, addend in struct.iter_unpack("<QQq", relocations)]
        parts += [c for s, c in sorted(sections.items()) if re.fullmatch(r"\.nv\.constant\d+\." + re.escape(name), s)]
        kernels.append((arch.group(1) if arch else "?", len(code), sha256(b"".join(struct.pack("<Q", len(p)) + p for p in parts)), without_file_hash(name)))
    return kernels


def extract(program, folder):
    """writes the code objects of a program to an empty folder"""
    if shutil.which(CUOBJDUMP) is None:
        sys.exit(f"{CUOBJDUMP} not found: source scripts/env-cuda13.4.sh or set CUOBJDUMP")
    res = subprocess.run([CUOBJDUMP, "-xelf", "all", os.path.abspath(program)], cwd=folder, capture_output=True, text=True)
    files = sorted(glob.glob(os.path.join(folder, "*.cubin")))
    listed = res.stdout.count("Extracting ELF file")
    if res.returncode == 0 and len(files) < listed:   # objects of one source file have one name, and cuobjdump writes them over each other: container by container, with its number before the name
        for f in files:
            os.remove(f)
        data = read(program)
        for i, start in enumerate(m.start() for m in re.finditer(CONTAINER, data)):
            with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as part:
                with open(os.path.join(part, "x.fatbin"), "wb") as f:
                    f.write(data[start:start + 16 + struct.unpack_from("<Q", data, start + 8)[0]])
                subprocess.run([CUOBJDUMP, "-xelf", "all", "x.fatbin"], cwd=part, capture_output=True)
                for f in glob.glob(os.path.join(part, "*.cubin")):
                    shutil.move(f, os.path.join(folder, f"{i}-{os.path.basename(f)}"))
        files = sorted(glob.glob(os.path.join(folder, "*.cubin")))
    if res.returncode != 0 or not files or len(files) != listed:
        sys.exit(f"cuobjdump -xelf on {program}: exit code {res.returncode}, {listed} code objects listed, {len(files)} written\n{res.stderr}")
    return files


def kernels_of(path):
    if os.path.isdir(path):
        with open(os.path.join(path, "kernels.tsv")) as f:
            return [(a, int(n), h, k) for a, n, h, k in (line.rstrip("\n").split("\t") for line in f if not line.startswith("#"))]
    data = read(path)
    if is_code_object(data):
        return kernels_of_code_object(data)
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as folder:
        return [k for file in extract(path, folder) for k in kernels_of_code_object(read(file))]


def record(args):
    os.makedirs(args.folder)
    kept = [shutil.copy2(f, args.folder) for f in [args.program] + args.files]
    print(f"{kept[0]} sha256 {sha256(read(kept[0]))}")
    cubins = extract(args.program, args.folder)
    kernels = [k for file in cubins for k in kernels_of_code_object(read(file))]
    with open(os.path.join(args.folder, "kernels.tsv"), "w") as f:
        f.write("# architecture\tbytes of machine code\tsha256 of the machine code\tkernel\n")
        f.writelines("\t".join(map(str, k)) + "\n" for k in kernels)
    sass = os.path.join(args.folder, "code.sass")
    with open(sass, "w") as f:
        subprocess.run([CUOBJDUMP, "-sass", args.program], stdout=f, check=True)
    lines = [f"program: {os.path.abspath(args.program)}", "", "sha256:"]
    lines += [f"  {sha256(read(f))}  {os.path.basename(f)}" for f in kept + cubins + [sass, os.path.join(args.folder, "kernels.tsv")]]
    lines += ["", "the compiler as the code objects name it:"]
    lines += [f"  {os.path.basename(f)}: " + "; ".join(printable(sections_of(read(f)).get(".note.nv.tkinfo", b""))) for f in cubins]
    lines += ["", "made with " + subprocess.run([CUOBJDUMP, "--version"], capture_output=True, text=True).stdout.strip().splitlines()[-1]]
    with open(os.path.join(args.folder, "record.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"{len(cubins)} code objects, {len(kernels)} kernels -> {args.folder}")


def compare(args):
    a, b = kernels_of(args.a), kernels_of(args.b)
    only_a, only_b, same, different = [], list(b), 0, []
    for k in a:
        partners = [x for x in only_b if (x[0], x[3]) == (k[0], k[3])]
        if not partners:
            only_a.append(k)
            continue
        partner = next((x for x in partners if x[2] == k[2]), partners[0])
        only_b.remove(partner)
        if partner[2] == k[2]:
            same += 1
        else:
            different.append((k, partner))
    renamed = 0
    for k in list(only_a):
        partner = next((x for x in only_b if (x[0], x[2]) == (k[0], k[2])), None)
        if partner:
            only_a.remove(k)
            only_b.remove(partner)
            renamed += 1
    print(f"A = {args.a}: {len(a)} kernels\nB = {args.b}: {len(b)} kernels")
    print(f"same machine code: {same}; same machine code under another name: {renamed}; different: {len(different)}; only in A: {len(only_a)}; only in B: {len(only_b)}")

    def readable(name):
        return subprocess.run(["c++filt", name], capture_output=True, text=True).stdout.strip()[:args.width]

    for k, partner in different:
        print(f"  different ({k[0]}, {k[1]} and {partner[1]} bytes): {readable(k[3])}")
    for title, kernels in (("only in A", only_a), ("only in B", only_b)):
        for k in kernels:
            print(f"  {title} ({k[0]}, {k[1]} bytes): {readable(k[3])}")
    sys.exit(1 if different or only_a or only_b else 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("record")
    p.add_argument("program")
    p.add_argument("folder")
    p.add_argument("files", nargs="*")
    p.set_defaults(run=record)
    p = commands.add_parser("compare")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--width", type=int, default=200, help="characters of a kernel's name that are printed")
    p.set_defaults(run=compare)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
