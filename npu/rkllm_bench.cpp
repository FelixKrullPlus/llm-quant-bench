// RK3588 NPU 上的测速和困惑度，用 Rockchip 的 RKLLM 运行库。
// 编译（板子上）：g++ -O2 -std=c++17 rkllm_bench.cpp -pthread -o rkllm_bench -L. -lrkllmrt -Wl,-rpath,'$ORIGIN'
// 用法：
//   rkllm_bench speed 模型.rkllm 提示词长度 生成长度 次数
//   rkllm_bench ppl   模型.rkllm tokens.bin 段数        段数 0 = 全部
//   rkllm_bench timeline 模型.rkllm 生成长度 次数 提示词长度...   每个 token 到达的时间，输出 CSV
//   rkllm_bench sustain  模型.rkllm 提示词长度 生成长度 秒数   连续跑，每轮输出一行速度
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "rkllm.h"

using Clock = std::chrono::steady_clock;
double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

// 一次 rkllm_run 期间的状态。运行库每生成一个 token 就调用一次 on_result。
struct Run {
    std::vector<Clock::time_point> times; // 每个 token 到达的时间
    RKLLMPerfStat perf{};                 // 运行库自己的统计
    const int32_t *tokens = nullptr;      // 算困惑度时：这一段的 token
    int n_ctx = 0;
    double nll = 0; // 负对数似然之和
    int count = 0;
    double score_ms = 0; // 上面这个和花了多久
    int logits_rows = 0; // 实际返回了多少个位置的打分
    bool error = false;
};

// 正确答案的 -log(概率)。logits 是 vocab 个打分。
double neg_log_prob(const float *logits, int vocab, int target) {
    float top = *std::max_element(logits, logits + vocab);
    double sum = 0;
    for (int i = 0; i < vocab; i++) {
        sum += std::exp(logits[i] - top); // 先减最大值，避免 exp 溢出
    }
    return std::log(sum) - (logits[target] - top);
}

int on_result(RKLLMResult *r, void *userdata, LLMCallState state) {
    Run &run = *static_cast<Run *>(userdata);
    if (state == RKLLM_RUN_ERROR) {
        run.error = true;
        return 0;
    }
    if (r == nullptr) {
        return 0;
    }
    if (r->perf.prefill_tokens > 0 || r->perf.generate_tokens > 0) {
        run.perf = r->perf;
    }
    if (state == RKLLM_RUN_FINISH) {
        return 0;
    }
    run.times.push_back(Clock::now());
    if (run.tokens != nullptr && r->logits.logits != nullptr) {
        run.logits_rows += r->logits.num_tokens;
        // 和 llama-perplexity 一样：只算后半段，第 i 个位置预测第 i+1 个 token。
        if (r->logits.num_tokens != run.n_ctx) { // 少一行就对不上位置，宁可报错
            run.error = true;
            return 0;
        }
        const int first = run.n_ctx / 2, last = run.n_ctx - 1;
        const int workers = 4;
        std::vector<double> part(workers); // 每个线程只写自己的一格，不用加锁
        std::vector<std::thread> pool;
        for (int w = 0; w < workers; w++) {
            pool.emplace_back([&, w] {
                double sum = 0;
                for (int i = first + w; i < last; i += workers) {
                    sum += neg_log_prob(r->logits.logits + size_t(i) * r->logits.vocab_size,
                                        r->logits.vocab_size, run.tokens[i + 1]);
                }
                part[w] = sum;
            });
        }
        for (auto &t : pool) {
            t.join();
        }
        for (double x : part) {
            run.nll += x;
        }
        run.count += last - first;
        run.score_ms += ms(run.times.back(), Clock::now());
    }
    return 0;
}

class Model { // 构造时加载，析构时释放
public:
    Model(const std::string &path, int max_context, int max_new) {
        RKLLMParam p = rkllm_createDefaultParam();
        p.model_path = path.c_str();
        p.max_context_len = max_context;
        p.max_new_tokens = max_new;
        p.top_k = 1; // 每次都取分数最高的，结果可重复
        p.repeat_penalty = 1.0;
        p.ignore_eos_token = true; // 遇到结束符也继续，保证生成长度固定
        p.extend_param.base_domain_id = 0;
        p.extend_param.embed_flash = 0; // 词向量放内存，不从硬盘读
        p.extend_param.enabled_cpus_num = 4;
        p.extend_param.enabled_cpus_mask = 0xF0; // 4–7 号大核
        RKLLMCallback cb{};
        cb.result_callback = on_result;
        if (rkllm_init(&handle_, &p, &cb) != 0) {
            throw std::runtime_error("模型加载失败：" + path);
        }
    }
    ~Model() { rkllm_destroy(handle_); }
    Model(const Model &) = delete;
    Model &operator=(const Model &) = delete;

    Run run(std::vector<int32_t> &tokens, RKLLMInferMode mode) {
        // 运行库会自动复用和上一次相同的前缀，复用的位置不返回打分，行号就会错位。所以每次都清空。
        rkllm_clear_kv_cache(handle_, 0, nullptr, nullptr);
        Run state;
        state.n_ctx = tokens.size();
        if (mode == RKLLM_INFER_GET_LOGITS) {
            state.tokens = tokens.data();
        }
        RKLLMInput in{};
        in.role = "user";
        in.input_type = RKLLM_INPUT_TOKEN; // 直接给 token，不套聊天模板
        in.token_input.input_ids = tokens.data();
        in.token_input.n_tokens = tokens.size();
        RKLLMInferParam infer{};
        infer.mode = mode;
        infer.keep_history = 0;
        if (rkllm_run(handle_, &in, &infer, &state) != 0 || state.error) {
            throw std::runtime_error("推理失败");
        }
        return state;
    }

private:
    LLMHandle handle_ = nullptr;
};

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int speed(const std::string &path, int n_prompt, int n_gen, int reps) {
    Model model(path, n_prompt + n_gen + 32, n_gen);
    std::vector<double> prefill, gen;
    RKLLMPerfStat perf{};
    for (int k = 0; k <= reps; k++) { // 第 0 次是预热，不算
        std::vector<int32_t> tokens(n_prompt);
        for (int i = 0; i < n_prompt; i++) {
            tokens[i] = 1000 + (i * 7919 + k * 104729) % 100000; // 每次不同，避免用上缓存
        }
        auto t0 = Clock::now();
        Run r = model.run(tokens, RKLLM_INFER_GENERATE);
        if (r.times.size() < 2) {
            throw std::runtime_error("生成的 token 太少");
        }
        if (k == 0) {
            continue;
        }
        prefill.push_back(n_prompt * 1000 / ms(t0, r.times.front()));
        gen.push_back((r.times.size() - 1) * 1000 / ms(r.times.front(), r.times.back()));
        perf = r.perf;
    }
    printf("提示词 %d：%.1f token/s（首字 %.0f ms）；生成 %d：%.1f token/s\n", n_prompt, median(prefill),
           n_prompt * 1000 / median(prefill), n_gen, median(gen));
    printf("运行库自报：提示词 %d 个 %.1f ms，生成 %d 个 %.1f ms，内存峰值 %.0f MB\n", perf.prefill_tokens,
           perf.prefill_time_ms, perf.generate_tokens, perf.generate_time_ms, perf.memory_usage_mb);
    return 0;
}

std::vector<int32_t> random_tokens(int n, int k) { // 和 speed 用同一个公式，每次不同
    std::vector<int32_t> tokens(n);
    for (int i = 0; i < n; i++) {
        tokens[i] = 1000 + (i * 7919LL + k * 104729LL) % 100000;
    }
    return tokens;
}

// 第 i 个 token 是从提问开始算起，第几毫秒出来的。跑一次就能知道生成任意长度要多久。
int timeline(const std::string &path, int n_gen, int reps, const std::vector<int> &prompts) {
    Model model(path, *std::max_element(prompts.begin(), prompts.end()) + n_gen + 32, n_gen);
    for (int j = 0; j <= reps * int(prompts.size()); j++) { // 第 0 次是预热，不输出
        const int k = j == 0 ? 0 : (j - 1) / prompts.size() + 1; // 第几次：每次把所有长度各跑一遍
        const int n_prompt = prompts[j == 0 ? 0 : (j - 1) % prompts.size()];
        std::vector<int32_t> tokens = random_tokens(n_prompt, k);
        auto t0 = Clock::now();
        Run r = model.run(tokens, RKLLM_INFER_GENERATE);
        if (int(r.times.size()) != n_gen) {
            throw std::runtime_error("生成的 token 数不对：" + std::to_string(r.times.size()));
        }
        for (int i = 0; k > 0 && i < n_gen; i++) {
            printf("%d,%d,%d,%.2f\n", n_prompt, k, i + 1, ms(t0, r.times[i]));
        }
        fflush(stdout);
    }
    return 0;
}

int sustain(const std::string &path, int n_prompt, int n_gen, int seconds) {
    Model model(path, n_prompt + n_gen + 32, n_gen);
    auto begin = Clock::now();
    for (int k = 0; ms(begin, Clock::now()) < seconds * 1000.0; k++) {
        std::vector<int32_t> tokens = random_tokens(n_prompt, k);
        auto t0 = Clock::now();
        Run r = model.run(tokens, RKLLM_INFER_GENERATE);
        if (int(r.times.size()) != n_gen) {
            throw std::runtime_error("生成的 token 数不对：" + std::to_string(r.times.size()));
        }
        printf("%.1f,%.1f,%.2f\n", ms(begin, Clock::now()) / 1000, n_prompt * 1000 / ms(t0, r.times.front()),
               (n_gen - 1) * 1000 / ms(r.times.front(), r.times.back()));
        fflush(stdout);
    }
    return 0;
}

int perplexity(const std::string &path, const std::string &file, int chunks) {
    const int n_ctx = 512;
    std::ifstream f(file, std::ios::binary | std::ios::ate);
    if (!f) {
        throw std::runtime_error("打不开：" + file);
    }
    std::vector<int32_t> all(size_t(f.tellg()) / 4);
    f.seekg(0);
    f.read(reinterpret_cast<char *>(all.data()), all.size() * 4);
    int total = all.size() / n_ctx;
    chunks = chunks > 0 ? std::min(chunks, total) : total;

    Model model(path, n_ctx + 32, 1);
    double nll = 0, score = 0;
    int count = 0;
    auto begin = Clock::now();
    for (int c = 0; c < chunks; c++) {
        std::vector<int32_t> tokens(all.begin() + c * n_ctx, all.begin() + (c + 1) * n_ctx);
        Run r = model.run(tokens, RKLLM_INFER_GET_LOGITS);
        if (r.count != n_ctx - 1 - n_ctx / 2) {
            throw std::runtime_error("返回的位置数不对：" + std::to_string(r.logits_rows));
        }
        nll += r.nll;
        count += r.count;
        score += r.score_ms;
        printf("段 %d %.4f\n", c, r.nll / r.count); // 这一段平均每个 token 的负对数似然，越大越差
        if ((c + 1) % 10 == 0 || c + 1 == chunks) {
            printf("[%d/%d] 困惑度 %.4f\n", c + 1, chunks, std::exp(nll / count));
            fflush(stdout);
        }
    }
    printf("每段 %.0f ms，其中统计困惑度 %.0f ms\n", ms(begin, Clock::now()) / chunks, score / chunks);
    return 0;
}

int main(int argc, char **argv) try {
    std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "speed" && argc == 6) {
        return speed(argv[2], std::stoi(argv[3]), std::stoi(argv[4]), std::stoi(argv[5]));
    }
    if (mode == "ppl" && argc == 5) {
        return perplexity(argv[2], argv[3], std::stoi(argv[4]));
    }
    if (mode == "timeline" && argc >= 6) {
        std::vector<int> prompts;
        for (int i = 5; i < argc; i++) {
            prompts.push_back(std::stoi(argv[i]));
        }
        return timeline(argv[2], std::stoi(argv[3]), std::stoi(argv[4]), prompts);
    }
    if (mode == "sustain" && argc == 6) {
        return sustain(argv[2], std::stoi(argv[3]), std::stoi(argv[4]), std::stoi(argv[5]));
    }
    std::cerr << "用法：rkllm_bench speed 模型 提示词长度 生成长度 次数\n"
                 "      rkllm_bench ppl 模型 tokens.bin 段数\n"
                 "      rkllm_bench timeline 模型 生成长度 次数 提示词长度...\n"
                 "      rkllm_bench sustain 模型 提示词长度 生成长度 秒数\n";
    return 1;
} catch (const std::exception &e) {
    std::cerr << "出错：" << e.what() << "\n";
    return 1;
}
