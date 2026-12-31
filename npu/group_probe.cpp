// 测 RK3588 的 NPU 能不能做 4 bit 分组：绕过 RKLLM，直接用公开的矩阵乘法接口 C = A × B。
// 只算一个 256×256×64 的小矩阵，不加载模型。
// 编译（板子上）：g++ -O2 -std=c++17 -I头文件目录 group_probe.cpp -o group_probe -L库目录 -lrknnrt
// 运行：LD_LIBRARY_PATH=库目录 ./group_probe
//
// 怎么判断：A 用单位矩阵，C 就等于 NPU 实际使用的权重（整数 × scale）。
// 每组给不同的 scale，读出来一比，就知道分组是真的生效，还是（比如）所有组都用了第一组的 scale。
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

#include "rknn_matmul_api.h"

constexpr int M = 256, K = 256, N = 64; // A 是 M×K，B（权重）是 K×N；分组沿 K（输入）方向

struct Case {
    const char *name;
    rknn_matmul_type type;
    int quant; // 0 整层一个 scale，1 逐通道，2 分组
    int group;
    int a_bits, b_bits; // A 是 16 时表示 FP16，否则是整数
    int c_bytes;        // C 每个数几字节
    bool c_float;
};

const Case CASES[] = {
    // 对照：RKLLM 在 RK3588 上接受 8 bit 分组，用来确认分组的测法没写错
    {"对照 INT8xINT8 分组128", RKNN_INT8_MM_INT8_TO_FLOAT32, 2, 128, 8, 8, 4, true},
    {"对照 INT8xINT8 分组32", RKNN_INT8_MM_INT8_TO_FLOAT32, 2, 32, 8, 8, 4, true},
    // 对照：官方头文件写明 RK3588 有 INT4xINT4
    {"对照 INT4xINT4 不分组", RKNN_INT4_MM_INT4_TO_INT16, 0, 0, 4, 4, 2, false},
    {"对照 FP16xINT4 逐通道", RKNN_FLOAT16_MM_INT4_TO_FLOAT32, 1, 0, 16, 4, 4, true},
    {"对照 INT8xINT4 逐通道", RKNN_INT8_MM_INT4_TO_INT32, 1, 0, 8, 4, 4, false},
    // 要回答的问题：4 bit 分组
    {"FP16xINT4 分组32", RKNN_FLOAT16_MM_INT4_TO_FLOAT16, 2, 32, 16, 4, 2, true},
    {"FP16xINT4 分组64", RKNN_FLOAT16_MM_INT4_TO_FLOAT16, 2, 64, 16, 4, 2, true},
    {"FP16xINT4 分组128", RKNN_FLOAT16_MM_INT4_TO_FLOAT16, 2, 128, 16, 4, 2, true},
    {"FP16xINT4 分组32 FP32输出", RKNN_FLOAT16_MM_INT4_TO_FLOAT32, 2, 32, 16, 4, 4, true},
    {"INT4xINT4 分组32", RKNN_INT4_MM_INT4_TO_INT16, 2, 32, 4, 4, 2, false},
    {"INT8xINT4 分组32", RKNN_INT8_MM_INT4_TO_FLOAT16, 2, 32, 8, 4, 2, true},
};

uint16_t to_half(float f) { // 只处理本程序用到的普通大小的数
    if (f == 0) return 0;
    int e;
    float m = std::frexp(std::fabs(f), &e); // |f| = m × 2^e，0.5 <= m < 1
    int frac = int(std::lround((m * 2 - 1) * 1024)), exp = e - 1 + 15;
    if (frac == 1024) frac = 0, exp++;
    if (exp <= 0) return 0;
    return uint16_t((f < 0) << 15 | exp << 10 | frac);
}

float from_half(uint16_t h) {
    int exp = h >> 10 & 31, frac = h & 1023;
    float v = exp == 31 ? (frac ? NAN : INFINITY) : exp ? std::ldexp(1 + frac / 1024.f, exp - 15) : std::ldexp(frac / 1024.f, -14);
    return h >> 15 ? -v : v;
}

// 把第 i 个数写进 p。4 bit 时两个数挤一个字节，偶数在低位（和官方示例一致）
void put(uint8_t *p, size_t i, float v, int bits) {
    if (bits == 16) {
        uint16_t h = to_half(v);
        memcpy(p + 2 * i, &h, 2);
    } else if (bits == 8) {
        p[i] = uint8_t(int8_t(v));
    } else {
        int code = int(v) & 15;
        p[i / 2] = i % 2 ? (p[i / 2] & 0x0f) | code << 4 : (p[i / 2] & 0xf0) | code;
    }
}

struct Matmul {
    const Case &c;
    rknn_matmul_ctx ctx = 0;
    rknn_matmul_io_attr io{};
    rknn_tensor_mem *a = nullptr, *b = nullptr, *out = nullptr;

    std::vector<float> run(const std::vector<float> &x) {
        // A 的原生排列：[K/subK, M, subK]
        int sub = io.A.dims[2];
        memset(a->virt_addr, 0, io.A.size);
        for (int m = 0; m < M; m++)
            for (int k = 0; k < K; k++)
                put((uint8_t *)a->virt_addr, size_t(k / sub) * M * sub + m * sub + k % sub, x[m * K + k], c.a_bits);
        rknn_mem_sync(ctx, a, RKNN_MEMORY_SYNC_TO_DEVICE);
        int ret = rknn_matmul_run(ctx);
        if (ret) {
            printf("运行失败 %d\n", ret);
            return {};
        }
        rknn_mem_sync(ctx, out, RKNN_MEMORY_SYNC_FROM_DEVICE);
        // C 的原生排列：[N/subN, M, subN]
        sub = io.C.dims[2];
        std::vector<float> y(M * N);
        for (int m = 0; m < M; m++)
            for (int n = 0; n < N; n++) {
                const uint8_t *p = (uint8_t *)out->virt_addr + (size_t(n / sub) * M * sub + m * sub + n % sub) * c.c_bytes;
                float f;
                int32_t i32;
                int16_t i16;
                uint16_t h;
                if (c.c_float && c.c_bytes == 4) memcpy(&f, p, 4);
                else if (c.c_float) memcpy(&h, p, 2), f = from_half(h);
                else if (c.c_bytes == 4) memcpy(&i32, p, 4), f = float(i32);
                else memcpy(&i16, p, 2), f = i16;
                y[m * N + n] = f;
            }
        return y;
    }
};

// 最大误差 ÷ 最大的期望值；出现 NaN 或无穷大也算错
double max_error(const std::vector<float> &got, const std::vector<float> &want) {
    double err = 0, top = 0;
    for (size_t i = 0; i < got.size(); i++) {
        if (!std::isfinite(got[i])) return INFINITY;
        err = std::fmax(err, std::fabs(got[i] - want[i]));
        top = std::fmax(top, std::fabs(want[i]));
    }
    return top > 0 ? err / top : INFINITY;
}

void probe(const Case &c) {
    rknn_matmul_info info{};
    info.M = M, info.K = K, info.N = N;
    info.type = c.type;
    info.B_layout = info.AC_layout = RKNN_MM_LAYOUT_NATIVE; // 运行库要求分组必须用原生排列
    info.B_quant_type = c.quant == 2 ? RKNN_QUANT_TYPE_PER_GROUP_SYM
                                     : (c.quant == 1 ? RKNN_QUANT_TYPE_PER_CHANNEL_SYM : RKNN_QUANT_TYPE_PER_LAYER_SYM);
    info.group_size = c.group;

    Matmul mm{c};
    int ret = rknn_matmul_create(&mm.ctx, &info, &mm.io);
    if (ret) {
        printf("拒绝（创建返回 %d）\n", ret);
        return;
    }
    if (c.quant == 2 && !c.c_float) {
        printf("接受（整数输出不带 scale，只能看接口收不收）\n");
        return;
    }
    rknn_matmul_set_core_mask(mm.ctx, RKNN_NPU_CORE_0);
    rknn_sdk_version ver{};
    if (rknn_query(mm.ctx, RKNN_QUERY_SDK_VERSION, &ver, sizeof(ver)) == 0)
        fprintf(stderr, "  运行库 %s，驱动 %s\n", ver.api_version, ver.drv_version);

    // 权重整数：4 bit 用 -7～7，8 bit 用 -127～127
    std::mt19937 rng(0);
    int top = c.b_bits == 4 ? 7 : 127;
    std::vector<float> code(K * N);
    for (float &v : code) v = float(std::uniform_int_distribution<int>(-top, top)(rng));

    // 每组一个不同的 scale。整数输出的类型不带 scale
    int groups = c.quant == 2 ? K / c.group : 1, size = K / groups;
    std::vector<float> scale(c.quant ? N * groups : 1, 1.f);
    int set_ret = 0;
    if (c.c_float) {
        for (float &s : scale) s = std::uniform_real_distribution<float>(0.1f, 1.f)(rng) / top;
        std::vector<int32_t> zp(scale.size(), 0);
        rknn_quant_params q{};
        memcpy(q.name, mm.io.B.name, RKNN_MAX_NAME_LEN);
        q.scale = scale.data(), q.scale_len = scale.size();
        q.zp = zp.data(), q.zp_len = zp.size();
        set_ret = rknn_matmul_set_quant_params(mm.ctx, &q);
    }

    mm.a = rknn_create_mem(mm.ctx, mm.io.A.size);
    mm.b = rknn_create_mem(mm.ctx, mm.io.B.size);
    mm.out = rknn_create_mem(mm.ctx, mm.io.C.size);
    if (!mm.a || !mm.b || !mm.out) {
        printf("申请内存失败\n");
        return;
    }
    if (c.b_bits == 4) {
        // 自己按头文件写的顺序 [N/subN, K/subK, subN, subK] 排：2.5.0 自带的转换函数处理 4 bit 时，
        // 实测有一半权重变成 0（官方示例也因此算错）
        int sn = mm.io.B.dims[2], sk = mm.io.B.dims[3];
        memset(mm.b->virt_addr, 0, mm.io.B.size);
        for (int n = 0; n < N; n++)
            for (int k = 0; k < K; k++)
                put((uint8_t *)mm.b->virt_addr, size_t(n / sn) * K * sn + size_t(k / sk) * sn * sk + n % sn * sk + k % sk, code[k * N + n], 4);
    } else {
        std::vector<uint8_t> bytes(K * N);
        for (int i = 0; i < K * N; i++) put(bytes.data(), i, code[i], 8);
        ret = rknn_B_normal_layout_to_native_layout(bytes.data(), mm.b->virt_addr, K, N, &info); // 分组时排列不同，只能用库函数
    }
    rknn_mem_sync(mm.ctx, mm.b, RKNN_MEMORY_SYNC_TO_DEVICE);
    ret = ret ? ret : rknn_matmul_set_io_mem(mm.ctx, mm.a, &mm.io.A);
    ret = ret ? ret : rknn_matmul_set_io_mem(mm.ctx, mm.b, &mm.io.B);
    ret = ret ? ret : rknn_matmul_set_io_mem(mm.ctx, mm.out, &mm.io.C);
    if (ret) {
        printf("接受，但准备数据失败 %d\n", ret);
        return;
    }

    std::vector<float> eye(M * K, 0.f);
    for (int i = 0; i < K; i++) eye[i * K + i] = 1;
    std::vector<float> real = mm.run(eye); // NPU 实际使用的权重
    if (real.empty()) return;
    bool all_zero = true;
    for (float v : real) all_zero = all_zero && v == 0;
    if (all_zero) {
        printf("接受；但输出全是 0，不能用（设置 scale 返回 %d）\n", set_ret);
        return;
    }

    // 文档没写 scale 的排列顺序，所以两种都比；再比几种可能的错误
    struct Guess {
        const char *text;
        bool ok;
        std::function<float(int g, int n)> s;
    };
    std::vector<Guess> guesses;
    if (c.quant == 2) {
        guesses.push_back({"正确，每组用了自己的 scale（顺序 [N][组]）", true, [&](int g, int n) { return scale[n * groups + g]; }});
        guesses.push_back({"正确，每组用了自己的 scale（顺序 [组][N]）", true, [&](int g, int n) { return scale[g * N + n]; }});
        guesses.push_back({"错误，所有组都用了第一组的 scale", false, [&](int, int n) { return scale[n * groups]; }});
        guesses.push_back({"错误，所有组都用了第一组的 scale", false, [&](int, int n) { return scale[n]; }});
    } else {
        guesses.push_back({"正确", true, [&](int, int n) { return scale[c.quant ? n : 0]; }});
    }
    if (c.c_float) guesses.push_back({"scale 没有生效，输出只是整数相乘", false, [](int, int) { return 1.f; }});

    double best = INFINITY;
    for (const Guess &guess : guesses) {
        std::vector<float> want(K * N);
        for (int k = 0; k < K; k++)
            for (int n = 0; n < N; n++) want[k * N + n] = code[k * N + n] * guess.s(k / size, n);
        double err = max_error(real, want);
        best = std::fmin(best, err);
        if (err > 0.01) continue;
        // 再用随机输入算一次完整的乘法，和 CPU 比
        std::vector<float> x(M * K), cpu(M * N, 0.f);
        for (float &v : x)
            v = c.a_bits == 16 ? std::uniform_real_distribution<float>(-1, 1)(rng) : float(std::uniform_int_distribution<int>(-7, 7)(rng));
        for (int m = 0; m < M; m++)
            for (int k = 0; k < K; k++)
                for (int n = 0; n < N; n++) cpu[m * N + n] += x[m * K + k] * want[k * N + n];
        std::vector<float> npu = mm.run(x);
        if (npu.empty()) return;
        double err2 = max_error(npu, cpu);
        printf("接受；%s；随机输入误差 %.3f%%%s\n", guess.text, err2 * 100, guess.ok && err2 > 0.01 ? "，太大，不能算通过" : "");
        return;
    }
    printf("接受；结果对不上任何一种猜测（最小误差 %.1f%%，设置 scale 返回 %d）\n", best * 100, set_ret);
}

int main() {
    for (const Case &c : CASES) {
        printf("%s：", c.name);
        fflush(stdout);
        pid_t pid = fork(); // 每项单独一个进程，某一项崩溃或卡住不影响后面
        if (pid == 0) {
            alarm(20);
            probe(c);
            fflush(stdout);
            _exit(0);
        }
        int status = 0;
        waitpid(pid, &status, 0);
        if (WIFSIGNALED(status)) printf("进程异常结束，信号 %d%s\n", WTERMSIG(status), WTERMSIG(status) == SIGALRM ? "（超过 20 秒）" : "");
    }
}
