#!/bin/bash
# 在板子上编译并运行 attn_cost。用法：./attn_cost.sh 模型.gguf 输出目录
# 先固定大核和内存频率，测试时不要跑别的程序。
set -euo pipefail
model=$1 out=$2
here=$(cd "$(dirname "$0")" && pwd)
L=$HOME/llama.cpp P=$HOME/llama.cpp-optime
if [ ! -e "$P/build/bin/libggml-cpu.so" ]; then
    mkdir "$P"
    (cd "$L" && tar cf - --exclude=./build .) | tar xf - -C "$P"
    python3 "$here/optime_patch.py" "$P"
    cmake -S "$P" -B "$P/build" -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF > "$P/cmake.log" 2>&1
    cmake --build "$P/build" --target llama -j 4 > "$P/build.log" 2>&1
fi
g++ -O2 -std=c++17 "$here/attn_cost.cpp" -o "$here/attn_cost" -I"$P/include" -I"$P/ggml/include" \
    -L"$P/build/bin" -lllama -lggml -lggml-cpu -lggml-base -Wl,-rpath,"$P/build/bin"
mkdir -p "$out"
taskset -c 4-7 "$here/attn_cost" "$model" "$here/course.bin" 4 "/dev/shm/attn_cost_$(basename "$model").kv" 3 > "$out/attn_cost.csv"
echo 完成
