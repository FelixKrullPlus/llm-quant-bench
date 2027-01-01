// 一次 128 维点积要多少个时钟周期？比较 KV Cache 用的 FP16 和量化后的 INT8。数据都在 L1 缓存里，只看计算。
// 编译（板子上，一条命令）：P=~/llama.cpp; g++ -O2 -std=c++17 dot_cost.cpp -o dot_cost -I$P/ggml/include -L$P/build/bin -lggml-cpu -lggml-base -Wl,-rpath,$P/build/bin
// 用法：taskset -c 4 ./dot_cost 大核频率GHz（固定频率，例如 2.256）
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

#include "ggml-cpu.h"
#include "ggml.h"

int main(int argc, char **argv) {
    const double ghz = argc > 1 ? std::stod(argv[1]) : 2.256;
    const int n = 128, rows = 32, loops = 200000;
    ggml_cpu_init();
    std::vector<float> a(n * rows), b(n);
    for (size_t i = 0; i < a.size(); i++) a[i] = float((i * 37) % 101) / 50 - 1;
    for (int i = 0; i < n; i++) b[i] = float((i * 53) % 97) / 48 - 1;
    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q8_0}) {
        const auto *traits = ggml_get_type_traits_cpu(type);
        const size_t row = ggml_row_size(type, n);
        std::vector<char> ka(row * rows), kb(ggml_row_size(traits->vec_dot_type, n));
        if (type == GGML_TYPE_F32) {
            std::copy_n(reinterpret_cast<char *>(a.data()), ka.size(), ka.data());
            std::copy_n(reinterpret_cast<char *>(b.data()), kb.size(), kb.data());
        } else {
            for (int r = 0; r < rows; r++) traits->from_float(&a[r * n], &ka[r * row], n);
            ggml_get_type_traits_cpu(traits->vec_dot_type)->from_float(b.data(), kb.data(), n);
        }
        double best = 1e9;
        float s = 0, sum = 0;
        for (int k = 0; k < 7; k++) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < loops; i++) {
                traits->vec_dot(n, &s, 0, &ka[(i % rows) * row], 0, kb.data(), 0, 1);
                sum += s;
            }
            best = std::min(best, std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / loops);
        }
        printf("%-5s %6.1f ns  %6.1f 个周期  %5.1f 次乘加/周期  (校验 %.1f)\n", ggml_type_name(type), best, best * ghz, n / (best * ghz), sum);
    }
}
