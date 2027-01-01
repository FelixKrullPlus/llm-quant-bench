// llama.cpp 一次处理 n 个新 token 要多久？用来估计推测解码在 CPU、GPU 上能快多少。NPU 上的同类测试是 npu/batch_probe.cpp。
// 不用 llama-bench：它每批只算最后一个位置的打分，而核对草稿时，每个位置的打分都要算，会低估耗时。
// 编译（下面两行是一条命令）：L=~/llama.cpp; g++ -O2 -std=c++17 batch_cost.cpp -o batch_cost -I$L/include -I$L/ggml/include
//                 -L$L/build/bin -lllama -lggml -lggml-base -Wl,-rpath,$L/build/bin
// 用法：batch_cost 模型.gguf course.bin 显卡层数 线程数 [次数=5]       板子上固定频率，前面加 taskset -c 4-7
// 结果（2027-01-01，上文 500 个 token，数据在 results/batch_cost.csv）：一次处理 8 个是 1 个的几倍：3060 Q4 3.27，RK3588 CPU Q4 4.19、Q8 2.29。
//   实验前按读提示词的速度估的是 1.0–1.2、2.8–3.4、1.2–2.0，全部偏乐观：那个速度是一次处理很多 token 时测的，只送几个时达不到。
//   CPU 上 4 个比 3 个还快：llama.cpp 每凑满 4 个才走快的算法（repack.cpp 的 nrows > 3）。所以 CPU 的草稿长度适合取 3，加上确定的词正好 4 个。
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "llama.h"

using Clock = std::chrono::steady_clock;
using Tokens = std::vector<llama_token>;

class Model {
public:
    Model(const std::string &path, int gpu_layers, int threads, int n_ctx) {
        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = gpu_layers;
        model_ = llama_model_load_from_file(path.c_str(), mp);
        if (model_ == nullptr) throw std::runtime_error("模型加载失败：" + path);
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = n_ctx;
        cp.n_threads = cp.n_threads_batch = threads;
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

    // 只留前 n 个 token 的 K、V，后面的删掉
    void keep(int n) {
        if (!llama_memory_seq_rm(llama_get_memory(ctx_), 0, n, -1)) throw std::runtime_error("K、V 删不掉");
    }
    // 接在第 first 个位置后面处理 n 个 token；all 为真时每个位置都算打分，否则只算最后一个。返回各位置分数最高的 token
    Tokens decode(const llama_token *tokens, int n, int first, bool all) {
        llama_batch_ext_clear(batch_);
        for (int i = 0; i < n; i++) {
            const llama_pos pos = first + i;
            const int idx = llama_batch_ext_add_token(batch_, 0, tokens[i]);
            if (idx < 0) throw std::runtime_error("一批放不下");
            llama_batch_ext_set_pos(batch_, idx, &pos);
            if (all || i == n - 1) llama_batch_ext_set_output_logits(batch_, idx, true);
        }
        if (llama_process(ctx_, LLAMA_PROCESS_TYPE_DECODE, batch_) != 0) throw std::runtime_error("推理失败");
        Tokens best;
        for (int i = all ? 0 : n - 1; i < n; i++) {
            const float *row = llama_get_logits_ith(ctx_, i);
            best.push_back(std::max_element(row, row + vocab_) - row);
        }
        return best;
    }

private:
    llama_model *model_ = nullptr;
    llama_context *ctx_ = nullptr;
    llama_batch_ext *batch_ = nullptr;
    int vocab_ = 0;
};

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main(int argc, char **argv) try {
    if (argc < 5) {
        std::cerr << "用法：batch_cost 模型.gguf tokens.bin 显卡层数 线程数 [次数=5]\n";
        return 1;
    }
    const int n_ctx = 500, reps = argc > 5 ? std::stoi(argv[5]) : 5;
    const std::vector<int> sizes = {2, 3, 4, 8, 16};
    const int longest = sizes.back();
    Tokens text(n_ctx);
    std::ifstream file(argv[2], std::ios::binary);
    if (!file.read(reinterpret_cast<char *>(text.data()), n_ctx * sizeof(llama_token))) throw std::runtime_error("token 文件太短或打不开");
    llama_log_set([](ggml_log_level level, const char *s, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) std::cerr << s;
    }, nullptr);

    Model model(argv[1], std::stoi(argv[3]), std::stoi(argv[4]), n_ctx + longest + 32);
    Tokens answer = model.decode(text.data(), n_ctx, 0, false); // 上文，以及第 1 个生成的 token
    std::map<int, std::vector<double>> times;
    std::map<int, int> same;
    for (int k = 0; k <= reps; k++) { // 第 0 次是预热，不算时间
        // 逐个生成：连续跑 16 步，每步都计时
        model.keep(n_ctx);
        Tokens now = {answer[0]};
        for (int i = 0; i < longest; i++) {
            const auto t0 = Clock::now();
            const llama_token next = model.decode(&now[i], 1, n_ctx + i, true)[0];
            if (k > 0) times[1].push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
            now.push_back(next);
        }
        if (k > 0 && now != answer) throw std::runtime_error("同样的输入，两次生成的结果不同，没法比对");
        answer = now;
        // 把前 n 个当成全猜对的草稿，一次处理
        for (int n : sizes) {
            model.keep(n_ctx);
            const auto t0 = Clock::now();
            const Tokens best = model.decode(answer.data(), n, n_ctx, true);
            if (k == 0) continue;
            times[n].push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
            for (int i = 0; i < n; i++) same[n] += best[i] == answer[i + 1];
        }
    }
    const double one = median(times[1]);
    printf("n,ms,min_ms,max_ms,times_of_one,same_as_one_by_one\n");
    for (auto &[n, t] : times) {
        printf("%d,%.2f,%.2f,%.2f,%.2f,", n, median(t), *std::min_element(t.begin(), t.end()), *std::max_element(t.begin(), t.end()), median(t) / one);
        n == 1 ? printf("-\n") : printf("%d/%d\n", same[n], n * reps);
    }
} catch (const std::exception &e) {
    std::cerr << "出错：" << e.what() << "\n";
    return 1;
}
