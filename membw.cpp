// 实测 CPU 顺序读内存的带宽。生成一个 token 要把全部权重读一遍，所以它决定生成速度的上限。
// 编译：g++ -O3 -march=native -std=c++17 -pthread membw.cpp -o membw
// 用法：taskset -c 4-7 ./membw 线程数 [每个线程读多少 MiB，默认 512]
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

int main(int argc, char **argv) {
    const int threads = argc > 1 ? std::stoi(argv[1]) : 4;
    const size_t mib = argc > 2 ? std::stoul(argv[2]) : 512;
    const size_t n = mib * 1024 * 1024 / 8; // 远大于缓存，保证真的去读内存
    std::vector<std::vector<uint64_t>> data(threads);
    std::vector<uint64_t> sums(threads);

    auto all = [&](auto job) { // 每个线程做一份，等全部做完
        std::vector<std::thread> pool;
        for (int t = 0; t < threads; t++) {
            pool.emplace_back(job, t);
        }
        for (auto &t : pool) {
            t.join();
        }
    };
    all([&](int t) { data[t].assign(n, t + 1); });

    double best = 0;
    for (int k = 0; k < 8; k++) {
        auto t0 = std::chrono::steady_clock::now();
        all([&](int t) {
            uint64_t s = 0;
            for (uint64_t x : data[t]) {
                s += x;
            }
            sums[t] = s; // 结果要用到，否则编译器会删掉整个循环
        });
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        best = std::max(best, threads * mib / 1024.0 / sec);
    }
    uint64_t check = 0;
    for (int t = 0; t < threads; t++) {
        check += sums[t] - n * (t + 1);
    }
    printf("%d 线程：%.1f GiB/s（%.1f GB/s）%s\n", threads, best, best * 1.073741824, check == 0 ? "" : "，校验和不对");
    return check != 0;
}
