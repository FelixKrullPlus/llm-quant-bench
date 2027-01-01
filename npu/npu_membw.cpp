// 实测 RK3588 的 NPU 读内存的带宽：不加载模型，用公开的矩阵乘法接口算 C = A × B，INT8 × INT8 → INT32。
// B（相当于权重）有十几 MiB，远大于每个核 384 KiB 的片上缓存，所以每次运行都要从内存重新读一遍。
// 编译（板子上）：g++ -O2 -std=c++17 -pthread -I头文件目录 npu_membw.cpp -o npu_membw -L库目录 -lrknnrt
// 运行：LD_LIBRARY_PATH=库目录 taskset -c 4-7 ./npu_membw K N列表 M列表 核数列表 [轮数，默认 5] [每轮秒数，默认 1]
//   例：./npu_membw 4096 1024,2048,4096 1,2,4,8 1,2,3
// 输出 CSV。多核 = 每个核一个线程、各算各的矩阵，带宽是合计。
//
// 判断标准（测之前定的）：
//   1. 结果和 CPU 算的完全相同，改掉 B 以后结果也跟着变，否则作废；
//   2. M 从 1 加到 4，计算量是 4 倍，用时增加不到 30%，才能说测到的是读内存，不是计算；
//   3. 上限用 B 大小和用时的斜率算，扣掉每次下发任务的固定开销；
//   4. RKLLM 生成时的 23.3 GiB/s 达到上限的 80% 以上 = 支持“生成卡在带宽”，不到 60% = 不支持，中间 = 说不清。
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "rknn_matmul_api.h"

using Clock = std::chrono::steady_clock;

void check(int ret, const char *what) {
    if (ret) {
        fprintf(stderr, "%s 失败，返回 %d\n", what, ret);
        exit(1);
    }
}

std::vector<int> numbers(const std::string &s) {
    std::vector<int> v;
    std::stringstream in(s);
    for (std::string x; std::getline(in, x, ',');) v.push_back(std::stoi(x));
    return v;
}

struct Matmul {
    int M, K, N;
    rknn_matmul_info info{};
    rknn_matmul_ctx ctx = 0;
    rknn_matmul_io_attr io{};
    rknn_tensor_mem *a, *b, *c;
    std::vector<int8_t> x, w;
    std::mt19937 rng;

    Matmul(int m, int k, int n, int core) : M(m), K(k), N(n), x(size_t(m) * k), w(size_t(k) * n), rng(core) {
        info.M = M, info.K = K, info.N = N;
        info.type = RKNN_INT8_MM_INT8_TO_INT32;
        info.B_layout = RKNN_MM_LAYOUT_NATIVE;
        info.AC_layout = RKNN_MM_LAYOUT_NORM;
        check(rknn_matmul_create(&ctx, &info, &io), "创建");
        check(rknn_matmul_set_core_mask(ctx, rknn_core_mask(1 << core)), "选核");
        a = rknn_create_mem(ctx, io.A.size), b = rknn_create_mem(ctx, io.B.size), c = rknn_create_mem(ctx, io.C.size);
        check(!a || !b || !c, "申请内存");
        fill();
        check(rknn_matmul_set_io_mem(ctx, a, &io.A), "设置 A");
        check(rknn_matmul_set_io_mem(ctx, b, &io.B), "设置 B");
        check(rknn_matmul_set_io_mem(ctx, c, &io.C), "设置 C");
    }
    ~Matmul() {
        rknn_destroy_mem(ctx, a), rknn_destroy_mem(ctx, b), rknn_destroy_mem(ctx, c);
        rknn_matmul_destroy(ctx);
    }
    void fill() { // 随机填 A 和 B
        for (auto &v : x) v = int8_t(int(rng() % 255) - 127);
        for (auto &v : w) v = int8_t(int(rng() % 255) - 127);
        std::copy(x.begin(), x.end(), (int8_t *)a->virt_addr);
        check(rknn_B_normal_layout_to_native_layout(w.data(), b->virt_addr, K, N, &info), "转换 B 的排列");
        rknn_mem_sync(ctx, a, RKNN_MEMORY_SYNC_TO_DEVICE);
        rknn_mem_sync(ctx, b, RKNN_MEMORY_SYNC_TO_DEVICE);
    }
    void run() { check(rknn_matmul_run(ctx), "运行"); }
    bool correct() { // 和 CPU 逐个比
        rknn_mem_sync(ctx, c, RKNN_MEMORY_SYNC_FROM_DEVICE);
        const int32_t *got = (int32_t *)c->virt_addr;
        for (int m = 0; m < M; m++) {
            std::vector<int32_t> want(N);
            for (int k = 0; k < K; k++)
                for (int n = 0; n < N; n++) want[n] += int32_t(x[size_t(m) * K + k]) * w[size_t(k) * N + n];
            if (!std::equal(want.begin(), want.end(), got + size_t(m) * N)) return false;
        }
        return true;
    }
};

int main(int argc, char **argv) {
    if (argc < 5) return fprintf(stderr, "用法见文件开头\n"), 1;
    const int K = std::stoi(argv[1]), rounds = argc > 5 ? std::stoi(argv[5]) : 5;
    const double seconds = argc > 6 ? std::stod(argv[6]) : 1;
    printf("cores,M,K,N,B_MiB_per_core,ms_median,GiB_s_median,GiB_s_min,GiB_s_max,correct\n");
    for (int cores : numbers(argv[4]))
        for (int N : numbers(argv[2]))
            for (int M : numbers(argv[3])) {
                std::vector<Matmul *> mm;
                for (int i = 0; i < cores; i++) mm.push_back(new Matmul(M, K, N, i));
                const double mib = double(mm[0]->io.B.size) / (1 << 20);
                std::vector<double> ms, bw;
                for (int r = 0; r < rounds; r++) {
                    // 所有核一起开始；到时间就停，每个核都还在忙的时候才计数
                    std::atomic<int> ready{0};
                    std::atomic<bool> go{false}, stop{false};
                    std::vector<double> rate(cores), one(cores);
                    std::vector<std::thread> pool;
                    for (int i = 0; i < cores; i++)
                        pool.emplace_back([&, i] {
                            mm[i]->run(); // 预热
                            ready++;
                            while (!go) std::this_thread::yield();
                            auto t0 = Clock::now();
                            int count = 0;
                            while (!stop) mm[i]->run(), count++;
                            double s = std::chrono::duration<double>(Clock::now() - t0).count();
                            one[i] = s / count * 1000;
                            rate[i] = count * mib / 1024 / s;
                        });
                    while (ready < cores) std::this_thread::yield();
                    go = true;
                    std::this_thread::sleep_for(std::chrono::duration<double>(seconds));
                    stop = true;
                    for (auto &t : pool) t.join();
                    double sum = 0, t = 0;
                    for (int i = 0; i < cores; i++) sum += rate[i], t += one[i] / cores;
                    bw.push_back(sum), ms.push_back(t);
                }
                bool ok = true;
                for (auto *m : mm) {
                    ok = ok && m->correct();
                    m->fill(); // 换一份 B，再算一次，确认真的重新读了
                    m->run();
                    ok = ok && m->correct();
                    delete m;
                }
                std::sort(ms.begin(), ms.end()), std::sort(bw.begin(), bw.end());
                printf("%d,%d,%d,%d,%.2f,%.3f,%.2f,%.2f,%.2f,%s\n", cores, M, K, N, mib, ms[rounds / 2], bw[rounds / 2], bw[0], bw[rounds - 1], ok ? "yes" : "NO");
                fflush(stdout);
            }
}
