// CPU 上的测速，用 llama.cpp。用法和输出格式与 npu/rkllm_bench.cpp 的同名模式相同，两边才能直接比。
// 编译（板子上，下面两行是一条命令）：L=~/llama.cpp; g++ -O2 -std=c++17 cpu_bench.cpp -o cpu_bench -I$L/include -I$L/ggml/include
//                 -L$L/build/bin -lllama -lggml -lggml-base -Wl,-rpath,$L/build/bin
// 用法（绑在大核上）：
//   taskset -c 4-7 ./cpu_bench timeline 模型.gguf 生成长度 次数 提示词长度...   每个 token 到达的时间，输出 CSV
//   taskset -c 4-7 ./cpu_bench sustain  模型.gguf 提示词长度 生成长度 秒数   连续跑，每轮输出一行速度
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "llama.h"

using Clock = std::chrono::steady_clock;
double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

class Model { // 构造时加载，析构时释放
public:
    Model(const std::string &path, int n_ctx) {
        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        model_ = llama_model_load_from_file(path.c_str(), mp);
        if (model_ == nullptr) {
            throw std::runtime_error("模型加载失败：" + path);
        }
        llama_context_params cp = llama_context_default_params(); // 其余和 llama-bench 的默认值一样
        cp.n_ctx = n_ctx;
        cp.n_batch = 2048;
        cp.n_ubatch = 512;
        cp.n_threads = cp.n_threads_batch = 4;
        ctx_ = llama_init_from_model(model_, cp);
        if (ctx_ == nullptr) {
            llama_model_free(model_);
            throw std::runtime_error("创建上下文失败");
        }
        batch_ = llama_batch_ext_init(ctx_);
        vocab_ = llama_vocab_n_tokens(llama_model_get_vocab(model_));
    }
    ~Model() {
        llama_batch_ext_free(batch_);
        llama_free(ctx_);
        llama_model_free(model_);
    }
    Model(const Model &) = delete;
    Model &operator=(const Model &) = delete;

    // 返回每个 token 到达的时间。遇到结束符也继续，保证生成长度固定。
    std::vector<Clock::time_point> run(const std::vector<llama_token> &prompt, int n_gen) {
        llama_memory_clear(llama_get_memory(ctx_), false);
        std::vector<Clock::time_point> times;
        llama_token next = decode(prompt.data(), prompt.size(), 0);
        times.push_back(Clock::now());
        for (int i = 1; i < n_gen; i++) {
            next = decode(&next, 1, prompt.size() + i - 1);
            times.push_back(Clock::now());
        }
        return times;
    }

private:
    llama_token decode(const llama_token *tokens, int n, int first_pos) { // 返回打分最高的 token
        llama_batch_ext_clear(batch_);
        for (int i = 0; i < n; i++) {
            const llama_pos pos = first_pos + i;
            const int idx = llama_batch_ext_add_token(batch_, 0, tokens[i]);
            if (idx < 0) {
                throw std::runtime_error("提示词太长，一批放不下");
            }
            llama_batch_ext_set_pos(batch_, idx, &pos);
        }
        llama_batch_ext_set_output_logits(batch_, n - 1, true);
        if (llama_process(ctx_, LLAMA_PROCESS_TYPE_DECODE, batch_) != 0) {
            throw std::runtime_error("推理失败");
        }
        const float *logits = llama_get_logits_ith(ctx_, -1);
        return std::max_element(logits, logits + vocab_) - logits;
    }

    llama_model *model_ = nullptr;
    llama_context *ctx_ = nullptr;
    llama_batch_ext *batch_ = nullptr;
    int vocab_ = 0;
};

std::vector<llama_token> random_tokens(int n, int k) { // 和 rkllm_bench 用同一个公式，每次不同
    std::vector<llama_token> tokens(n);
    for (int i = 0; i < n; i++) {
        tokens[i] = 1000 + (i * 7919LL + k * 104729LL) % 100000;
    }
    return tokens;
}

int main(int argc, char **argv) try {
    const std::string mode = argc > 1 ? argv[1] : "";
    if (argc < 6 || (mode != "timeline" && (mode != "sustain" || argc != 6))) {
        std::cerr << "用法：cpu_bench timeline 模型 生成长度 次数 提示词长度...\n"
                     "      cpu_bench sustain 模型 提示词长度 生成长度 秒数\n";
        return 1;
    }
    llama_log_set([](ggml_log_level level, const char *text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) {
            std::cerr << text;
        }
    }, nullptr);
    if (mode == "timeline") {
        const int n_gen = std::stoi(argv[3]), reps = std::stoi(argv[4]);
        std::vector<int> prompts;
        for (int i = 5; i < argc; i++) {
            prompts.push_back(std::stoi(argv[i]));
        }
        Model model(argv[2], *std::max_element(prompts.begin(), prompts.end()) + n_gen + 32);
        for (int j = 0; j <= reps * int(prompts.size()); j++) { // 第 0 次是预热，不输出
            const int k = j == 0 ? 0 : (j - 1) / prompts.size() + 1; // 第几次：每次把所有长度各跑一遍
            const int n_prompt = prompts[j == 0 ? 0 : (j - 1) % prompts.size()];
            const auto prompt = random_tokens(n_prompt, k);
            const auto t0 = Clock::now();
            const auto times = model.run(prompt, n_gen);
            for (int i = 0; k > 0 && i < n_gen; i++) {
                printf("%d,%d,%d,%.2f\n", n_prompt, k, i + 1, ms(t0, times[i]));
            }
            fflush(stdout);
        }
        return 0;
    }
    const int n_prompt = std::stoi(argv[3]), n_gen = std::stoi(argv[4]), limit = std::stoi(argv[5]);
    Model model(argv[2], n_prompt + n_gen + 32);
    const auto begin = Clock::now();
    for (int k = 0; ms(begin, Clock::now()) < limit * 1000.0; k++) {
        const auto prompt = random_tokens(n_prompt, k);
        const auto t0 = Clock::now();
        const auto times = model.run(prompt, n_gen);
        printf("%.1f,%.1f,%.2f\n", ms(begin, Clock::now()) / 1000, n_prompt * 1000 / ms(t0, times.front()),
               (n_gen - 1) * 1000 / ms(times.front(), times.back()));
        fflush(stdout);
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << "出错：" << e.what() << "\n";
    return 1;
}
