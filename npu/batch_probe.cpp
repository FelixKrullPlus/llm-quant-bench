// 推测解码值不值得做的小测试：NPU 一次处理 n 个新 token，比逐个生成 n 个快多少？
// 编译（板子上）：g++ -O2 -std=c++17 batch_probe.cpp -o batch_probe -L. -lrkllmrt -Wl,-rpath,'$ORIGIN'
// 用法：./batch_probe 模型.rkllm course.bin [次数]        先固定频率，不能同时跑别的测试
//
// 做法：先逐个生成 33 个 token 当标准答案；再把前 n 个当成“全猜对的草稿”，接在同样的上文后面一次送进去。
// 上文已经在 KV Cache 里，RKLLM 会自动复用相同的前缀，所以只计算这 n 个新 token。
//
// 标准（实验前定好），看 n = 8 的时间是逐个生成 1 个 token 的几倍：
//   <= 2 倍：值得做（平均每轮猜对 1 个就不亏）；>= 5 倍：放弃；中间：看实际能猜对几个。
// 猜想（实验前写下）：逐个生成 1 个约 62 ms，一次处理 8 个约 70 ms，因为权重都只搬一遍。
// 结果（2027-01-01，W8A8，上文 500 / 1000 个 token）：逐个生成 62.7 / 77.2 ms，一次处理 8 个 93.6 / 112.6 ms，
//   是 1.49 / 1.46 倍，速度达标。和正常生成相比，32 个位置里有 2 / 5 个不同，另写程序查过：
//   用 GET_LOGITS 逐个送和一次送 32 个，选出的词全部相同；不同的只是“正常生成”这条路径，都在前两名分数很接近的位置
//   （模型选的词只比正常生成的词高 0.19 分以内）。和 FP16 原模型比，两种做法都是 64 个位置里 56 个相同。
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "rkllm.h"

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

struct Run {
    bool want_best = true;               // 要不要找每一行分数最高的 token
    std::vector<int32_t> tokens;         // 逐个生成时：生成的 token
    std::vector<Clock::time_point> times;
    std::vector<int32_t> best;           // 一次处理多个时：每个新位置上，模型认为的下一个 token
    int rows = 0;                        // 返回了几个位置的打分 = 实际计算了几个新 token
    bool error = false;
};

int on_result(RKLLMResult *r, void *userdata, LLMCallState state) {
    Run &run = *static_cast<Run *>(userdata);
    if (state == RKLLM_RUN_ERROR) run.error = true;
    // WAITING：选出的词只是半个汉字，文字还不完整，但 token 和打分都有效。只认 NORMAL 会漏数中文词，核对时还会报“返回 0 行”
    if ((state != RKLLM_RUN_NORMAL && state != RKLLM_RUN_WAITING) || r == nullptr) return 0;
    if (r->logits.logits == nullptr) {
        run.tokens.push_back(r->token_id);
        run.times.push_back(Clock::now());
        return 0;
    }
    run.rows += r->logits.num_tokens;
    for (int i = 0; run.want_best && i < r->logits.num_tokens; i++) {
        const float *row = r->logits.logits + size_t(i) * r->logits.vocab_size;
        run.best.push_back(int32_t(std::max_element(row, row + r->logits.vocab_size) - row));
    }
    return 0;
}

class Model {
public:
    Model(const std::string &path, int max_context) {
        RKLLMParam p = rkllm_createDefaultParam();
        p.model_path = path.c_str();
        p.max_context_len = max_context;
        p.max_new_tokens = 1;
        p.top_k = 1; // 每次都取分数最高的，两种做法才能逐个比对
        p.repeat_penalty = 1.0;
        p.ignore_eos_token = true;
        p.extend_param.base_domain_id = 0;
        p.extend_param.embed_flash = 0;
        p.extend_param.enabled_cpus_num = 4;
        p.extend_param.enabled_cpus_mask = 0xF0; // 4–7 号大核，和 rkllm_bench 一致
        RKLLMCallback cb{};
        cb.result_callback = on_result;
        if (rkllm_init(&handle_, &p, &cb) != 0) throw std::runtime_error("模型加载失败：" + path);
    }
    ~Model() { rkllm_destroy(handle_); }
    Model(const Model &) = delete;
    Model &operator=(const Model &) = delete;

    void clear() { rkllm_clear_kv_cache(handle_, 0, nullptr, nullptr); }

    Run run(std::vector<int32_t> tokens, RKLLMInferMode mode, int n_gen = 1, bool want_best = true) {
        Run state;
        state.want_best = want_best;
        RKLLMInput in{};
        in.role = "user";
        in.input_type = RKLLM_INPUT_TOKEN;
        in.token_input.input_ids = tokens.data();
        in.token_input.n_tokens = tokens.size();
        RKLLMInferParam infer{};
        infer.mode = mode;
        infer.max_new_tokens = n_gen;
        if (rkllm_run(handle_, &in, &infer, &state) != 0 || state.error) throw std::runtime_error("推理失败");
        return state;
    }

private:
    LLMHandle handle_ = nullptr;
};

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// 上文 + 若干个新 token
std::vector<int32_t> join(std::vector<int32_t> a, const std::vector<int32_t> &b, int n) {
    a.insert(a.end(), b.begin(), b.begin() + n);
    return a;
}

// 从第 first 个新 token 开始，模型的判断和逐个生成的结果有几个相同
int same(const Run &r, const std::vector<int32_t> &answer, int first) {
    int count = 0;
    for (int i = 0; i < int(r.best.size()); i++) count += r.best[i] == answer[first + i + 1];
    return count;
}

int main(int argc, char **argv) try {
    if (argc < 3) {
        std::cerr << "用法：batch_probe 模型.rkllm tokens.bin [次数]\n";
        return 1;
    }
    const int reps = argc > 3 ? std::stoi(argv[3]) : 3;
    const std::vector<int> sizes = {1, 2, 4, 8, 16, 32}, contexts = {500, 1000}; // 故意不取 128 的倍数
    const int n_answer = sizes.back() + 1;
    std::ifstream f(argv[2], std::ios::binary);
    std::vector<int32_t> text(contexts.back());
    if (!f.read(reinterpret_cast<char *>(text.data()), text.size() * 4)) throw std::runtime_error("token 文件太短或打不开");

    Model model(argv[1], contexts.back() + n_answer + 32);
    for (int n_ctx : contexts) {
        const std::vector<int32_t> base(text.begin(), text.begin() + n_ctx);

        // 1. 逐个生成：标准答案，以及每个 token 要多久
        std::vector<double> step;
        std::vector<int32_t> answer;
        for (int k = 0; k <= reps; k++) { // 第 0 次预热，不算时间
            model.clear();
            Run r = model.run(base, RKLLM_INFER_GENERATE, n_answer);
            if (int(r.tokens.size()) != n_answer) throw std::runtime_error("生成的 token 数不对：" + std::to_string(r.tokens.size()));
            if (k > 0 && r.tokens != answer) throw std::runtime_error("同样的输入，两次生成的结果不同，没法比对");
            answer = r.tokens;
            if (k > 0) step.push_back(std::chrono::duration<double, std::milli>(r.times.back() - r.times.front()).count() / (n_answer - 1));
        }
        const double one = median(step);
        printf("\n上文 %d 个 token。逐个生成：每个 %.1f ms\n", n_ctx, one);
        printf("%6s %12s %14s %16s %14s\n", "n", "一次处理ms", "逐个生成的倍数", "全猜对时快几倍", "和逐个生成一致");

        // 2. 一次处理 n 个
        double at8 = 0;
        bool all_same = true; // 只要有一个和逐个生成不同，就先不谈快慢
        for (int n : sizes) {
            std::vector<double> t;
            int ok = 0;
            for (int k = 0; k < reps; k++) {
                model.clear();
                model.run(base, RKLLM_INFER_GET_LOGITS, 1, false); // 先把上文放进 KV Cache
                auto t0 = Clock::now();
                Run r = model.run(join(base, answer, n), RKLLM_INFER_GET_LOGITS);
                t.push_back(ms_since(t0));
                if (r.rows != n) throw std::runtime_error("应该只算 " + std::to_string(n) + " 个新 token，实际算了 " + std::to_string(r.rows) + " 个：前缀没有按预期复用");
                ok += same(r, answer, 0);
            }
            all_same = all_same && ok == n * reps;
            const double x = median(t);
            if (n == 8) at8 = x / one;
            printf("%6d %12.1f %14.2f %16.2f %10d/%d\n", n, x, x / one, n * one / x, ok, n * reps);
            fflush(stdout);
        }

        // 3. 猜错了能不能退回去：先送 4 对 + 4 错，再送 8 个对的，应该只重算后 4 个，而且结果正确
        std::vector<int32_t> wrong = answer;
        for (int i = 4; i < 8; i++) wrong[i] = answer[i] == 1000 ? 1001 : 1000;
        model.clear();
        model.run(base, RKLLM_INFER_GET_LOGITS, 1, false);
        model.run(join(base, wrong, 8), RKLLM_INFER_GET_LOGITS);
        Run back = model.run(join(base, answer, 8), RKLLM_INFER_GET_LOGITS);
        const int good = back.rows == 4 ? same(back, answer, 4) : 0;
        printf("猜错后退回：重算 %d 个（应为 4），一致 %d/4\n", back.rows, good);
        printf("按事先的标准：n = 8 是 %.2f 倍，%s\n", at8,
               !all_same || good != 4 ? "但结果和逐个生成不一致，先查原因" : at8 <= 2 ? "值得做" : at8 >= 5 ? "放弃" : "看实际能猜对几个");
        fflush(stdout);
    }
} catch (const std::exception &e) {
    std::cerr << "出错：" << e.what() << "\n";
    return 1;
}
