#!/bin/bash
# 板子上运行：连续满载，看会不会因为过热而降频、变慢。
# 用法：sustain.sh cpu|npu|both 秒数 输出目录 [fixed|auto]
#   both = CPU 和 NPU 同时跑；auto = 不固定频率，用系统默认的自动调频（默认是 fixed，跑完会恢复成 fixed）
# 输出（auto 时名字多一段 _auto）：
#   sustain_设备_speed.csv     每轮的速度；both 时分成 both_cpu 和 both_npu 两个文件
#   sustain_设备_monitor.csv   每 10 秒的温度和实际频率
set -euo pipefail
cd "$(dirname "$0")"
device=$1 seconds=$2 out=$3 freq=${4:-fixed}
models=${MODELS:-/dev/shm}
[[ $device =~ ^(cpu|npu|both)$ && $freq =~ ^(fixed|auto)$ ]] || { echo "参数不对，看文件开头的用法"; exit 1; }
suffix=; [[ $freq == auto ]] && suffix=_auto
mkdir -p "$out"
if pgrep -x "cpu_bench|rkllm_bench|llama-bench|realtime|chat" > /dev/null; then
    echo "有别的测试在跑，数字会不准，退出"; exit 1
fi
if [[ $freq == auto ]]; then sudo -n /usr/local/sbin/fix-freq off; else sudo -n /usr/local/sbin/fix-freq; fi
./monitor.sh > "$out/sustain_$device${suffix}_monitor.csv" &
watcher=$!
trap 'kill $watcher 2>/dev/null || true; [[ $freq == fixed ]] || sudo -n /usr/local/sbin/fix-freq' EXIT

run_cpu() {
    timeout $((seconds + 300)) taskset -c 4-7 ./cpu_bench sustain "$models/qwen2.5-1.5b-q4_k_m.gguf" 512 256 "$seconds" >> "$1"
}
run_npu() {
    timeout $((seconds + 300)) ./rkllm_bench sustain "$models/qwen2.5-1.5b-w8a8.rkllm" 512 256 "$seconds" 2>&1 | grep -v "I rkllm" >> "$1"
}
echo "$(date '+%F %T') 开始 $device $freq"
pids=() files=()
for d in cpu npu; do
    [[ $device == "$d" || $device == both ]] || continue
    name=$d; [[ $device == both ]] && name=both_$d
    f=$out/sustain_$name${suffix}_speed.csv
    echo "elapsed_s,prompt_tok_s,gen_tok_s" > "$f"
    "run_$d" "$f" &
    pids+=($!) files+=("$f")
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=$?; done
for f in "${files[@]}"; do echo "$(date '+%F %T') 跑完 $(basename "$f")，共 $(($(wc -l < "$f") - 1)) 轮"; done
[[ $status == 0 ]] || echo "有程序出错，退出码 $status"
exit $status
