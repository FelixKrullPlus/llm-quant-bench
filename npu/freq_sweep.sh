#!/bin/bash
# 板子上运行，要 sudo：一次只降一个硬件（大核 / 内存 / NPU）的频率，看 W8A8 生成一个 token 慢多少，找出时间花在哪。
# 用法：sudo ./freq_sweep.sh 输出目录        转到后台跑，断开 SSH 也不影响；进度看 输出目录/sweep.log
#       ./freq_sweep.sh 输出目录 dry        不用 sudo，不改频率，只测一次基准，检查流程
# 需要同目录下的 rkllm_bench、membw、npu_membw；结果用 freq_sweep_analyze.py 汇总。
#
# 判断标准（测之前定的）。每个旋钮用 T = A + B/f 拟合，B/f 在最高频时的值记为它的贡献：
#   1. 贡献最大的一项，比第二名多 20% 以上才说“最大”，否则说“分不出”；
#   2. 拟合误差超过 5%（某一档的预测和实测相差），这一项只报原始数字，不报贡献；
#   3. 搬权重至少要约 49 ms（1489 MiB ÷ 29.8 GiB/s），剩下约 14 ms。大核的贡献 ≥ 7 ms = 剩余时间主要归 CPU；
#      ≤ 3 ms = 主要不归 CPU；中间 = 说不清；
#   4. 首尾和中间的基准相差超过 3%，说明测试过程有漂移，整组作废；
#   5. NPU 降频会同时降低 NPU 读内存的能力，所以每一档都测带宽：生成和带宽同比例变慢时，不能说是“计算”慢。
set -uo pipefail
cd "$(dirname "$(readlink -f "$0")")"
out=${1:?要给输出目录}; mode=${2:-start}
model=${MODEL:-/dev/shm/qwen2.5-1.5b-w8a8.rkllm}
user=orangepi
C=/sys/devices/system/cpu/cpufreq D=/sys/class/devfreq/dmc N=/sys/class/devfreq/fdab0000.npu
export LD_LIBRARY_PATH=/home/orangepi/rknn_model_zoo/3rdparty/rknpu2/Linux/aarch64

[[ -f $model ]] || { echo "没有模型 $model"; exit 1; }
if pgrep -x "cpu_bench|rkllm_bench|llama-bench|realtime|chat|spec_decode|npu_membw|membw" > /dev/null; then
    echo "有别的测试在跑，退出"; exit 1
fi
if [[ $mode == start ]]; then
    [[ $EUID == 0 ]] || { echo "要用 sudo 运行"; exit 1; }
    runuser -u $user -- mkdir -p "$out"
    setsid nohup "$PWD/${0##*/}" "$out" run > "$out/sweep.log" 2>&1 < /dev/null &
    sleep 1
    echo "已在后台开始，约 10 分钟。进度：$out/sweep.log"; exit 0
fi
mkdir -p "$out"

as_user() { if [[ $EUID == 0 ]]; then runuser -u $user -- "$@"; else "$@"; fi; }
freqs() { echo "$(($(<$C/policy4/scaling_cur_freq) / 1000)),$(($(<$C/policy6/scaling_cur_freq) / 1000)),$(($(<$D/cur_freq) / 1000000)),$(($(<$N/cur_freq) / 1000000))"; }

if [[ $mode == run ]]; then
    # 记下现在的设置，不管怎么退出都恢复
    old=(); files=($C/policy4/scaling_governor $C/policy6/scaling_governor $D/governor $N/governor
                   $C/policy4/scaling_max_freq $C/policy6/scaling_max_freq $D/max_freq $N/max_freq)
    for f in "${files[@]}"; do old+=("$(<"$f")"); done
    restore() {
        for i in 4 5 6 7 0 1 2 3; do echo "${old[$i]}" > "${files[$i]}"; done
        sleep 1; echo "已恢复：$(freqs)（大核,大核,内存,NPU MHz）"
    }
    trap restore EXIT
    trap 'exit 1' INT TERM HUP
    for f in "${files[@]:0:4}"; do echo performance > "$f"; done
fi

set_freq() { # 大核 内存 NPU，单位 MHz
    [[ $mode == dry ]] && return
    for p in 4 6; do echo $(($1 * 1000)) > $C/policy$p/scaling_max_freq; done
    echo $(($2 * 1000000)) > $D/max_freq
    echo $(($3 * 1000000)) > $N/max_freq
    sleep 2
    [[ $(freqs) == "$1,$1,$2,$3" ]] || { echo "频率没设成功：想要 $1,$1,$2,$3，实际 $(freqs)"; exit 1; }
}

watch_freqs() { # 每 0.5 秒记一次实际频率和最高温度
    while true; do
        echo "$(freqs),$(cat /sys/class/thermal/thermal_zone*/temp | sort -n | tail -1)"; sleep 0.5
    done
}

echo "point,knob,cpu_mhz,dmc_mhz,npu_mhz,rep,index,ms" > "$out/tokens.csv"
echo "point,cpu_mhz,dmc_mhz,npu_mhz,cores,M,K,N,B_MiB_per_core,ms_median,GiB_s_median,GiB_s_min,GiB_s_max,correct" > "$out/npu_bw.csv"
echo "point,cpu_mhz,dmc_mhz,npu_mhz,cpu_membw" > "$out/cpu_bw.csv"
echo "point,cpu4_mhz,cpu6_mhz,dmc_mhz,npu_mhz,max_temp_mc" > "$out/freqs.csv"

# 顺序打乱，基准在开头、中间和最后各测一次
points=("base 2256 2400 1000" "npu 2256 2400 600" "cpu 1200 2400 1000" "dmc 2256 1320 1000" "cpu 1800 2400 1000"
        "npu 2256 2400 800" "base 2256 2400 1000" "dmc 2256 534 1000" "cpu 816 2400 1000" "npu 2256 2400 400"
        "dmc 2256 1968 1000" "base 2256 2400 1000")
[[ $mode == dry ]] && points=("base 2256 2400 1000")
i=0
for point in "${points[@]}"; do
    i=$((i + 1)); read -r knob cpu dmc npu <<< "$point"
    set_freq "$cpu" "$dmc" "$npu"
    echo "$(date +%T) 第 $i/${#points[@]} 档：$knob 大核 $cpu 内存 $dmc NPU $npu"
    watch_freqs > "$out/.watch" & w=$!
    as_user timeout 300 ./rkllm_bench timeline "$model" 64 5 128 2> /dev/null > "$out/.tok"; status=$?
    kill $w; wait $w 2> /dev/null
    grep -E '^128,' "$out/.tok" | cut -d, -f2- | sed "s/^/$i,$knob,$cpu,$dmc,$npu,/" >> "$out/tokens.csv"
    sed "s/^/$i,/" "$out/.watch" >> "$out/freqs.csv"
    n=$(grep -cE '^128,' "$out/.tok")
    [[ $status == 0 && $n == 320 ]] || { echo "生成测试失败：退出码 $status，$n 行"; exit 1; }
    as_user timeout 120 taskset -c 4-7 ./npu_membw 4096 4096 1 3 3 1 | grep '^3,' | sed "s/^/$i,$cpu,$dmc,$npu,/" >> "$out/npu_bw.csv"
    b=$(as_user timeout 60 taskset -c 4-7 ./membw 4 | tr '\n' ' ')
    echo "$i,$cpu,$dmc,$npu,\"$b\"" >> "$out/cpu_bw.csv"
done
rm -f "$out/.watch" "$out/.tok"
[[ $EUID == 0 ]] && chown -R $user: "$out"
echo "$(date +%T) 全部跑完"
