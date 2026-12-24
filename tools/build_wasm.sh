#!/bin/sh
# usage: tools/build_wasm.sh <python with ziglang installed>
cd "$(dirname "$0")/.." && "$1" -m ziglang cc -target wasm32-freestanding -mcpu=generic+simd128+bulk_memory+nontrapping_fptoint -O3 -ffast-math -nostdlib -Wl,--no-entry -Wl,--export-memory -o web/lib/flow.wasm src-wasm/flow.c && ls -la web/lib/flow.wasm
