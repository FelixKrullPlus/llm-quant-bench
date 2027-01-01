#!/bin/bash
# 板子上运行：每 10 秒输出一行温度、实际频率、温控降频档位（0 = 没降）和风扇，直到被结束。
T=/sys/class/thermal
echo "elapsed_s,soc_c,bigcore0_c,bigcore1_c,npu_c,cpu4_mhz,cpu6_mhz,npu_mhz,dmc_mhz,cool_cpu4,cool_cpu6,cool_dmc,fan_pwm"
while true; do
    echo "$((SECONDS)),$(for z in 0 1 2 6; do awk '{printf "%.1f,", $1 / 1000}' $T/thermal_zone$z/temp; done)$(for p in 4 6; do awk '{printf "%d,", $1 / 1000}' /sys/devices/system/cpu/cpufreq/policy$p/scaling_cur_freq; done)$(for f in fdab0000.npu dmc; do awk '{printf "%d,", $1 / 1000000}' /sys/class/devfreq/$f/cur_freq; done)$(cat $T/cooling_device1/cur_state),$(cat $T/cooling_device2/cur_state),$(cat $T/cooling_device3/cur_state),$(cat /sys/class/hwmon/hwmon*/pwm1 | head -1)"
    sleep 10
done
