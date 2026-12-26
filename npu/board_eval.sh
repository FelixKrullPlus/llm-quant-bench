#!/bin/bash
# 在板子上测一批 .rkllm：先全部测速（中间不跑别的），再算困惑度。先固定频率。
# 用法：board_eval.sh 模型.rkllm ...    环境变量 WIKI=100 表示 wikitext 只算前 100 段（0 = 全部）
cd "$(dirname "$0")"; mkdir -p results
for m in "$@"; do
    echo "== $(basename "$m" .rkllm)"
    timeout 120 ./rkllm_bench speed "$m" 128 64 3 2>&1 | grep -v "I rkllm"
done
for m in "$@"; do
    n=$(basename "$m" .rkllm)
    timeout 900 ./rkllm_bench ppl "$m" course.bin 0 > "results/ppl_course_$n.log" 2>&1
    timeout 1800 ./rkllm_bench ppl "$m" wikitext2.bin "${WIKI:-100}" > "results/ppl_wiki_$n.log" 2>&1
    echo "$n 课程 $(grep 困惑度 "results/ppl_course_$n.log" | grep '^\[' | tail -1)；wikitext $(grep '^\[' "results/ppl_wiki_$n.log" | tail -1)$(grep -h 出错 "results/ppl_course_$n.log" "results/ppl_wiki_$n.log")"
done
