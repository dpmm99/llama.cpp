#!/bin/bash
# Test the loop-break sampler with the 90M model
set -u
MODEL=/mnt/c/AI/Falcon-H1-Tiny-R-90M.Q8_0.gguf
BIN=/home/depro/src/llama.cpp/build-lb/bin
# the ocean prompt makes the 90M model repeat the same line (>=5 tokens) many
# times in a row at the default (64K) context; -st runs one non-interactive
# turn and exits after generation (without it the CLI busy-loops redrawing
# the interactive prompt until the timeout fires)
PROMPT="List ten facts about the ocean, one per line."

run() {
    local label="$1"; shift
    echo "=============================================================="
    echo "=== $label"
    echo "=== args: $*"
    echo "=============================================================="
    local out
    out=$(timeout 120 "$@" 2>&1)
    # key evidence: loop-break detection/fallback messages (filtered out below otherwise)
    echo "$out" | grep -E "loop break|loop_break"
    echo "$out" | grep -vE "^\[|load_|model |sampling|slot |system |graph |compute|offload|tensor|print|ggml_|llama_|vulkan|CUDA|cuInit|device |warn" | tail -30
    echo
}

# default chain with loop_break prepended; fixed seed so runs are comparable
LB_SAMPLERS="loop_break;penalties;dry;top_n_sigma;top_k;typ_p;top_p;min_p;xtc;temperature"

run "Test 1: baseline (no loop-break)" \
    $BIN/llama-cli -m $MODEL -p "$PROMPT" -n 300 -st -dev CUDA0 --temp 0 -ngl 99 --ignore-eos -s 42

run "Test 2: loop-break (CPU sampling)" \
    $BIN/llama-cli -m $MODEL -p "$PROMPT" -n 300 -st -dev CUDA0 --temp 0 -ngl 99 --ignore-eos -s 42 \
    --samplers "$LB_SAMPLERS"

run "Test 3: loop-break + ngram speculation" \
    $BIN/llama-cli -m $MODEL -p "$PROMPT" -n 300 -st -dev CUDA0 --temp 0 -ngl 99 --ignore-eos -s 42 \
    --samplers "$LB_SAMPLERS" --spec-type ngram-mod

run "Test 4: loop-break + backend sampling (should warn + fall back)" \
    $BIN/llama-cli -m $MODEL -p "$PROMPT" -n 300 -st -dev CUDA0 --temp 0 -ngl 99 --ignore-eos -s 42 -bs \
    --samplers "$LB_SAMPLERS"
