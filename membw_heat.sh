#!/bin/bash
# 板子上运行：内存热了以后，带宽会不会变小？先在凉的时候测，用 CPU 推理加热 5 分钟，再边降温边测。
# 用法：membw_heat.sh 输出.csv
set -euo pipefail
cd "$(dirname "$0")"
sudo -n /usr/local/sbin/fix-freq > /dev/null
measure() { # 每次记录测之前和测之后的温度、频率
    for _ in $(seq "$2"); do
        local a b f g bw
        a=$(cat /sys/class/thermal/thermal_zone0/temp) f=$(cat /sys/devices/system/cpu/cpufreq/policy4/scaling_cur_freq)
        bw=$(taskset -c 4-7 ./membw 4 | grep -oP '[\d.]+(?= GiB)')
        b=$(cat /sys/class/thermal/thermal_zone0/temp) g=$(cat /sys/devices/system/cpu/cpufreq/policy4/scaling_cur_freq)
        echo "$1,$SECONDS,$bw,$a,$b,$((f / 1000)),$((g / 1000)),$(($(cat /sys/class/devfreq/dmc/cur_freq) / 1000000))"
        [[ $1 == cold ]] && sleep 3
    done
    return 0
}
{
    echo "phase,elapsed_s,GiB_s,soc_before,soc_after,cpu_before,cpu_after,dmc"
    measure cold 8
    taskset -c 4-7 ./cpu_bench sustain /dev/shm/qwen2.5-1.5b-q4_k_m.gguf 512 256 300 > /dev/null
    measure hot 40
    sleep 90
    measure cooled 8
} > "$1"
