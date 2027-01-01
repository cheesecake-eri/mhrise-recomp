#!/usr/bin/env python3
"""Collects Rise's shaders from its SDF files into one pack, for the runtime to build its shader cache ahead of time.

An SDF (found with rise_shader_scan.py) is a header and names, then its programs, nearly back to back to the end of the
file: for each, the control section size (0x880), the code size, the control section, the code. The control section says
the stage at +0x714 (0 vertex, 1 pixel, 5 compute) and where the code's constants start at +0x700, and the shader's
print in the runtime's log is FNV-1a over the code up to there, so a pack can be checked against a log.

  python rise_shader_pack.py ROMFS_FOLDER [DLC_ROMFS_FOLDER ...] [--out FOLDER] [--all] [--find PRINT ...]

Give the DLC folders too (Sunbreak's shaders are in its own paks). The pack, rise_shaders.pack, has the compute shaders (the ones that stop the game when they first show up; with --all
every stage), each once. Its report, rise_shader_pack.txt, goes with it. --find says whether those prints are there.
Copy the pack to the port's data folder (where mhr.ini is): the runtime builds them into spirv_warm.bin in the
background.
"""

import argparse
import collections
import os
import struct
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rise_shader_scan as scan  # noqa: E402

CONTROL_SIZE = 0x880
STAGES = {0: "vertex", 1: "pixel", 2: "tess control", 3: "tess eval", 4: "geometry", 5: "compute"}
PACK_MAGIC = b"RSPK"
PACK_VERSION = 1


def print_of(control, code):
    begin = struct.unpack_from("<I", control, 0x700)[0]
    if not begin or begin > len(code):
        return 0
    h = 0xcbf29ce484222325
    for b in code[:begin]:
        h = ((h ^ b) * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return h


def variant_of(p, control, code):
    """One per shader as the translation sees it: the print carried on over the constants and the control section
    (program.cpp's pack_variant). One print is many shaders: RE Engine bakes a material's values into the constants."""
    begin, end = struct.unpack_from("<II", control, 0x700)
    h = p
    if end > begin and begin < len(code):
        for b in code[begin:min(end, len(code))]:
            h = ((h ^ b) * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    for b in control:
        h = ((h ^ b) * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return h


def programs(data):
    """(stage, control, code) of each program in an SDF: wherever a control section sits after its two sizes (they
    mostly follow each other, with some other data between a few of them)."""
    at = data.find(scan.CONTROL_MAGIC)
    while at >= 0:
        if at % 4 == 0 and at >= 8:
            size, code_size = struct.unpack_from("<II", data, at - 8)
            end = at + CONTROL_SIZE + code_size
            if size == CONTROL_SIZE and end <= len(data):
                control = data[at:at + CONTROL_SIZE]
                yield struct.unpack_from("<I", control, 0x714)[0], control, data[at + CONTROL_SIZE:end]
        at = data.find(scan.CONTROL_MAGIC, at + 4)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("romfs", nargs="+")
    ap.add_argument("--out", default=".")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--find", nargs="*", default=[])
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    lines = []

    def say(text=""):
        print(text)
        lines.append(text)

    files = {}
    for path in scan.find_paks(args.romfs):
        for e in scan.read_pak(path)[0]:
            files[e.hash] = e
    handles, start = {}, time.time()
    seen = {}  # variant -> (print, stage, control, code)
    prints = {}  # print -> stage
    per_stage = collections.Counter()
    sdf_files = left_over = 0
    for n, e in enumerate(files.values(), 1):
        f = handles.get(e.pak) or handles.setdefault(e.pak, open(e.pak, "rb"))
        try:
            if scan.read_entry(f, e, 4) != b"SDF\0":
                continue
            data = scan.read_entry(f, e)
        except Exception:
            continue
        sdf_files += 1
        found = 0
        for stage, control, code in programs(data):
            per_stage[stage] += 1
            p = print_of(control, code)
            if p:
                prints.setdefault(p, stage)
                seen.setdefault(variant_of(p, control, code), (p, stage, control, code))
            found += 1
        if data.count(scan.CONTROL_MAGIC) > found:
            left_over += 1
        if n % 5000 == 0:
            print(f"  {n}/{len(files)} files, {sdf_files} SDF, {time.time() - start:.0f} s", file=sys.stderr)
    for h in handles.values():
        h.close()

    say(f"{sdf_files} SDF files, {sum(per_stage.values())} programs, {len(seen)} different shaders "
        f"({len(prints)} different codes)")
    if left_over:
        say(f"{left_over} SDF files with control sections not after their sizes (another layout inside)")
    unique = collections.Counter(s for _, s, _, _ in seen.values())
    for stage in sorted(per_stage):
        size = sum(len(c) for _, s, _, c in seen.values() if s == stage)
        say(f"  {STAGES.get(stage, stage):<12} {per_stage[stage]:7} programs, {unique[stage]:6} different, "
            f"{size / 2**20:7.1f} MB of code")
    computes = sorted({(len(c), p) for p, s, _, c in seen.values() if s == 5}, reverse=True)
    say("The biggest compute shaders (print, code bytes):")
    for size, p in computes[:20]:
        say(f"  {p:016x} {size}")
    for text in args.find:
        p = int(text, 16)
        say(f"{p:016x}: {STAGES.get(prints[p], prints[p]) + ' shader' if p in prints else 'not found'}")

    wanted = [v for v in seen.values() if args.all or v[1] == 5]
    pack = os.path.join(args.out, "rise_shaders.pack")
    with open(pack, "wb") as f:
        f.write(PACK_MAGIC + struct.pack("<II", PACK_VERSION, len(wanted)))
        for p, stage, control, code in wanted:
            f.write(struct.pack("<QII", p, stage, len(code)) + control + code)
    say(f"{pack}: {len(wanted)} shaders, {os.path.getsize(pack) / 2**20:.1f} MB")
    with open(os.path.join(args.out, "rise_shader_pack.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"({time.time() - start:.0f} s)")


if __name__ == "__main__":
    main()
