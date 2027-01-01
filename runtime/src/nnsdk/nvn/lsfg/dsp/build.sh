#!/bin/bash
# Builds libfgflow_skel.so (fgflow.cpp, for the Hexagon DSP) next to this script. It's in the repo, as shaders/spirv.h is, so
# that the app builds without this: only after changing fgflow.cpp. No Hexagon SDK: a clang with the Hexagon target and
# ld.lld (LLVM 18 or later: Debian's and Ubuntu's clang-18 and lld-18 have it). CLANG and LLD say which, else those on the PATH.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
CLANG="${CLANG:-$(command -v clang++-18 || command -v clang++)}"
LLD="${LLD:-$(command -v ld.lld-18 || command -v ld.lld)}"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
"$CLANG" --target=hexagon-unknown-none-elf -mv73 -mhvx -mhvx-length=128B -G0 -fpic -O2 -fdata-sections -fvisibility=hidden \
  -fno-stack-protector -fno-unwind-tables -fno-asynchronous-unwind-tables -fno-ident -nostdlibinc -nostdinc++ -I"$here/sys" -Wall \
  -x c++ -std=c++17 -fno-exceptions -fno-rtti -fno-threadsafe-statics -c -o "$tmp/fgflow.o" "$here/fgflow.cpp"
"$LLD" -shared -soname libfgflow_skel.so -Bsymbolic --strip-all --threads=1 --hash-style=sysv -z max-page-size=4096 -z norelro \
  --no-rosegment -z separate-loadable-segments -o "$here/libfgflow_skel.so" "$tmp/fgflow.o"
# What it takes from the DSP's own process: anything else there would keep it from loading
readelf -W --dyn-syms "$here/libfgflow_skel.so" | awk '$7 == "UND" && $8 != "" { print $8 }' | sort -u > "$tmp/needs"
if grep -vxFf "$here/sys/imports.txt" "$tmp/needs"; then echo "the DSP may not have the above" >&2; exit 1; fi
ls -l "$here/libfgflow_skel.so"
