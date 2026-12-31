#!/bin/bash
# 实验：多出来的位数花在哪类权重上最划算。基准 Q4_K_S + imatrix，每次只把一类权重升到 8 bit。
# 用法：layer_exp.sh 输出目录
set -euo pipefail
cd "$(dirname "$0")"
BIN=${LLAMA_BIN:-$HOME/code/llama.cpp/build/bin}; G=${GGUF:-$HOME/models/gguf}; OUT=$1; mkdir -p "$OUT"
declare -A T=([base]="" [attn]="attn_q attn_k attn_v attn_output" [down]="ffn_down" [up]="ffn_up" [gate]="ffn_gate")
NAMES="base attn down up gate"
quant() {
    local n=$1 opt=(); [ -f "$OUT/$n.gguf" ] && return # 已经做好的不重做
    for t in ${T[$n]}; do opt+=(--tensor-type "$t=q8_0"); done
    "$BIN/llama-quantize" --imatrix "$G/imatrix.gguf" "${opt[@]}" "$G/qwen2.5-1.5b-f16.gguf" "$OUT/$n.tmp" Q4_K_S 6 > "$OUT/$n.quant.log" 2>&1
    mv "$OUT/$n.tmp" "$OUT/$n.gguf" # 做完才改名，中断了不会留下半个模型
}
for group in "base attn" "down up" "gate"; do
    pids=(); for n in $group; do quant "$n" & pids+=($!); done
    for p in "${pids[@]}"; do wait "$p"; done
done
for text in wikitext2_test missing_semester; do
    for group in "base attn" "down up" "gate"; do # 每次最多两个，6 GB 显存放得下
        pids=()
        for n in $group; do
            "$BIN/llama-perplexity" -m "$OUT/$n.gguf" -f "data/$text.txt" -ngl 99 -c 512 -b 2048 > "$OUT/$n.$text.log" 2>&1 & pids+=($!)
        done
        for p in "${pids[@]}"; do wait "$p"; done
    done
done
echo "text,model,size_MiB,ppl"
for text in wikitext2_test missing_semester; do for n in $NAMES; do
    size=$(grep -oP 'quant size\s*=\s*\K[\d.]+' "$OUT/$n.quant.log")
    ppl=$(grep -oP 'Final estimate: PPL = \K[\d.]+' "$OUT/$n.$text.log"); echo "$text,$n,$size,$ppl"
done; done
