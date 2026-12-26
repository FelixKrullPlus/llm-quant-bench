#!/bin/bash
# 精度：在 wikitext-2 测试集上算困惑度（越低越好）。用法：eval_ppl.sh 模型.gguf ...（同时跑，注意显存）
set -uo pipefail
cd "$(dirname "$0")"
BIN=${LLAMA_PPL:-$HOME/code/llama.cpp/build/bin/llama-perplexity}
pids=()
for m in "$@"; do
    log=results/raw/ppl_$(basename "$m" .gguf).log
    "$BIN" -m "$m" -f data/wikitext2_test.txt -ngl "${NGL:-99}" -c 512 -b 2048 > "$log" 2>&1 & pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
for m in "$@"; do
    log=results/raw/ppl_$(basename "$m" .gguf).log
    echo "$(basename "$m" .gguf): $(grep -E 'Final estimate' "$log" || echo "失败，见 $log")"
done
exit $rc
