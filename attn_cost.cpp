// 上下文变长后，CPU 生成一个 token 多花的时间在哪？按运算分类计时。
// 先用 optime_patch.py 给 llama.cpp 的副本加计时，编译见 attn_cost.sh。
// 用法：taskset -c 4-7 ./attn_cost 模型.gguf course.bin 线程数 KV缓存文件 [轮数=3] [最长上下文=4096] [KV类型 f16/f32]
// 前文的 token 只读一次，K、V 存进文件，以后直接恢复。换模型、长度或 KV 类型要换一个文件名
//
// 标准（实验前写下），看上下文从 16 变长后多出来的时间：
//   注意力占 70% 以上：注意力是主因；MLP 占 30% 以上：“MLP 是主因”的猜想有道理。
// 猜想（实验前写下）：MLP 的时间变化在 5% 以内，注意力占 80% 以上；
//   注意力里，数据已在缓存时重算一遍也快不了多少（省不到 30%），所以主要慢在计算，不是读内存。
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include "ggml.h"
#include "llama.h"

extern "C" {
extern void (*ggml_optime_cb)(const ggml_tensor *, int, double, double);
extern int ggml_optime_repeat;
}

using Clock = std::chrono::steady_clock;
struct Cost { double wall = 0, work = 0; int calls = 0; };
static std::map<std::tuple<std::string, std::string, int>, Cost> g_cost; // 类别、运算、第几遍
static long g_kv_cells = 0;

static std::string kind(const ggml_tensor *t) {
    const std::string name = t->name, src = t->src[0] ? t->src[0]->name : "";
    auto has = [](const std::string &s, const char *x) { return s.find(x) != std::string::npos; };
    if (t->op == GGML_OP_FLASH_ATTN_EXT) return "attention";
    if (t->op == GGML_OP_MUL_MAT && (has(src, "output.weight") || has(src, "token_embd")) && !has(src, "attn")) return "lm_head";
    if (t->op == GGML_OP_MUL_MAT && has(src, "attn_")) return "qkvo";
    if (has(name, "ffn_") && !has(name, "norm") && !has(name, "ffn_inp")) return "mlp";
    return "other";
}

static void on_op(const ggml_tensor *t, int pass, double wall, double work) {
    if (t->op == GGML_OP_FLASH_ATTN_EXT) g_kv_cells = t->src[1]->ne[1];
    Cost &c = g_cost[{kind(t), ggml_op_name(t->op), pass}];
    c.wall += wall;
    c.work += work;
    c.calls++;
}

static double soc_temp() {
    std::ifstream f("/sys/class/thermal/thermal_zone0/temp");
    double t = 0;
    f >> t;
    return t / 1000;
}

int main(int argc, char **argv) try {
    if (argc < 5) {
        std::cerr << "用法：attn_cost 模型.gguf tokens.bin 线程数 KV缓存文件 [轮数=3]\n";
        return 1;
    }
    const std::string saved = argv[4];
    const int threads = std::stoi(argv[3]), rounds = argc > 5 ? std::stoi(argv[5]) : 3;
    const int steps = 20, longest = argc > 6 ? std::stoi(argv[6]) : 4096;
    const bool f32 = argc > 7 && std::string(argv[7]) == "f32";
    std::vector<int> lengths; // 从长到短，只要删掉后面的 K、V
    for (int n : {4096, 2048, 1024, 512, 300, 128, 16}) if (n <= longest) lengths.push_back(n);
    std::vector<llama_token> text(longest + 1);
    std::ifstream file(argv[2], std::ios::binary);
    if (!file.read(reinterpret_cast<char *>(text.data()), text.size() * sizeof(llama_token))) throw std::runtime_error("token 文件太短或打不开");
    llama_log_set([](ggml_log_level level, const char *s, void *) { if (level == GGML_LOG_LEVEL_ERROR) std::cerr << s; }, nullptr);

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) throw std::runtime_error("模型加载失败");
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = longest + 64;
    cp.n_threads = cp.n_threads_batch = threads;
    if (f32) cp.type_k = cp.type_v = GGML_TYPE_F32;
    llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) throw std::runtime_error("创建上下文失败");
    llama_batch_ext *batch = llama_batch_ext_init(ctx);
    auto run = [&](int first, int n) {
        llama_batch_ext_clear(batch);
        for (int i = 0; i < n; i++) {
            const llama_pos pos = first + i;
            const int idx = llama_batch_ext_add_token(batch, 0, text[first + i]);
            if (idx < 0) throw std::runtime_error("一批放不下");
            llama_batch_ext_set_pos(batch, idx, &pos);
            if (i == n - 1) llama_batch_ext_set_output_logits(batch, idx, true);
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) throw std::runtime_error("推理失败");
        const float *row = llama_get_logits_ith(ctx, n - 1);
        return int(std::max_element(row, row + 1000) - row);
    };
    auto keep = [&](int n) {
        if (!llama_memory_seq_rm(llama_get_memory(ctx), 0, n, -1)) throw std::runtime_error("K、V 删不掉");
    };

    std::vector<llama_token> back(longest);
    size_t got = 0;
    if (!std::ifstream(saved) || llama_state_seq_load_file(ctx, saved.c_str(), 0, back.data(), back.size(), &got) == 0) {
        for (int i = 0; i < longest; i += 512) run(i, 512);
        if (llama_state_seq_save_file(ctx, saved.c_str(), 0, text.data(), longest) == 0) throw std::runtime_error("K、V 存不下来");
    } else if (got != size_t(longest) || !std::equal(back.begin(), back.end(), text.begin())) {
        throw std::runtime_error("KV 缓存文件和 token 对不上");
    }
    printf("round,repeat,context,kv_cells,step_ms,kind,op,pass,calls,wall_ms,work_ms,soc_c\n");
    for (int r = 1; r <= rounds; r++) {
        if (r > 1) {
            keep(0);
            if (llama_state_seq_load_file(ctx, saved.c_str(), 0, back.data(), back.size(), &got) == 0) throw std::runtime_error("K、V 恢复失败");
        }
        for (int n : lengths) for (int repeat : {0, 1}) {
            keep(n);
            for (int i = 0; i < 10 && soc_temp() > 60; i++) std::this_thread::sleep_for(std::chrono::milliseconds(500)); // 太热先等一下
            for (int i = 0; i < 3; i++) { run(n, 1); keep(n); } // 预热
            g_cost.clear();
            ggml_optime_cb = on_op;
            ggml_optime_repeat = repeat;
            std::vector<double> ms;
            for (int i = 0; i < steps; i++) {
                const auto t0 = Clock::now();
                run(n, 1);
                ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
                keep(n);
            }
            ggml_optime_cb = nullptr;
            ggml_optime_repeat = 0;
            std::sort(ms.begin(), ms.end());
            for (auto &[key, c] : g_cost) {
                auto &[k, op, pass] = key;
                printf("%d,%d,%d,%ld,%.2f,%s,%s,%d,%d,%.4f,%.4f,%.1f\n", r, repeat, n, g_kv_cells, ms[steps / 2], k.c_str(), op.c_str(), pass,
                       c.calls / steps, c.wall / 1000 / steps, c.work / 1000 / steps, soc_temp());
            }
            fflush(stdout);
        }
    }
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
} catch (const std::exception &e) {
    std::cerr << "出错：" << e.what() << "\n";
    return 1;
}
