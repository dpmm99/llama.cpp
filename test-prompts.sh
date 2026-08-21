#!/bin/bash
# quick prompt-variation probe (fast now: --simple-io + /dev/null)
set -u
MODEL=/mnt/c/AI/Falcon-H1-Tiny-R-90M.Q8_0.gguf
BIN=/home/depro/src/llama.cpp/build-lb/bin

try() {
    local label="$1" prompt="$2"; shift 2
    echo "================ $label ================"
    timeout 90 $BIN/llama-cli -m $MODEL -p "$prompt" -n 120 -c 8192 -dev CUDA0 --temp 0 -ngl 99 --ignore-eos -s 42 --simple-io < /dev/null "$@" 2>&1 \
        | grep -vE "^\[|██|build|ftype|modalities|available|/exit|/regen|/clear|/read|/glob|Loading|t/s" | grep -v "^$" | tail -18
    echo
}

try "A: instruction + primed lines" $'Repeat the line "I am a small model" twenty times, one per line.\nI am a small model\nI am a small model\nI am a small model'
try "B: primed lines only" $'I am a small model\nI am a small model\nI am a small model'
try "C: instruction only" 'Repeat the line "I am a small model" twenty times.'
try "D: instruction + primed, no quotes" $'Repeat this line twenty times: I am a small model\nI am a small model\nI am a small model'
