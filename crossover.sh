#!/bin/bash
# 板子上运行：CPU Q4_K_M 和 NPU W8A8，从提问到答完谁更快。先固定频率。
# 用法：crossover.sh 输出目录 [生成长度] [次数] [提示词长度...]    先 CPU 后 NPU，不能同时跑（会抢内存带宽）
set -euo pipefail
cd "$(dirname "$0")"
out=$1 gen=${2:-1024} reps=${3:-3}
shift $(($# < 3 ? $# : 3))
[[ $# -gt 0 ]] || set -- 64 128 256 320 512
models=${MODELS:-/dev/shm}
mkdir -p "$out"
for d in cpu npu; do echo "prompt_tokens,rep,token_index,ms" > "$out/crossover_$d.csv"; done
status() {
    echo "$(date +%T) $1 $(($(cat /sys/class/thermal/thermal_zone0/temp) / 1000))°C 大核 $(($(cat /sys/devices/system/cpu/cpufreq/policy4/scaling_cur_freq) / 1000)) 内存 $(($(cat /sys/class/devfreq/dmc/cur_freq) / 1000000)) NPU $(($(cat /sys/class/devfreq/fdab0000.npu/cur_freq) / 1000000)) MHz"
}
./monitor.sh > "$out/crossover_monitor.csv" &
watcher=$!
trap 'kill $watcher 2>/dev/null || true' EXIT
status "CPU 开始"
timeout 3600 taskset -c 4-7 ./cpu_bench timeline "$models/qwen2.5-1.5b-q4_k_m.gguf" "$gen" "$reps" "$@" >> "$out/crossover_cpu.csv"
status "CPU 跑完，NPU 开始"
timeout 3600 ./rkllm_bench timeline "$models/qwen2.5-1.5b-w8a8.rkllm" "$gen" "$reps" "$@" 2>&1 | grep -v "I rkllm" >> "$out/crossover_npu.csv"
status "NPU 跑完"
