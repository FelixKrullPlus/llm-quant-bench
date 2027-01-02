// 推测解码（prompt lookup）：草稿直接从前文里抄，NPU 一次核对多个，猜对几个就省几次。
// 编译（板子上）：g++ -O2 -std=c++17 spec_decode.cpp -o spec_decode -L. -lrkllmrt -Wl,-rpath,'$ORIGIN'
// 用法：./spec_decode 模型.rkllm spec_prompts.txt [最多生成几个=128] [草稿长度=0,7,15] [最少几个词对上才抄=2]
//       先固定频率，不能同时跑别的测试。输出表格、spec_decode.csv 和 spec_tokens.txt（用 make_spec_prompts.py --decode 看文字）
//
// 每条提示词跑几遍：
//   正常      RKLLM 自己逐个生成，是速度的基准。
//   草稿 0    走推测解码的循环，但不带草稿，每轮只送 1 个。用来检查对错：带草稿时选出的词必须和它完全相同。
//   草稿 7、15 真正的推测解码。
// 和“正常”比，个别词可能不同（batch_probe 已经测到，原因见那里的说明），所以只报告从第几个词开始不同，不算错。
//
// 标准（实验前定好），看“总结 + 问答”合计的生成速度是正常的几倍：
//   >= 1.3 倍：值得用；< 1.1 倍：不值得；中间：只在抄得多的任务上用。带草稿和草稿 0 不一致：先查原因。
// 猜想（实验前写下），草稿 7：平均每轮猜对，总结 3 个、问答 1.2 个；速度是正常的，总结 1.5 倍、问答 1.1 倍。
// 结果（2027-01-01，W8A8，每条跑 1 次，数据在 results/spec_decode_rk3588.csv）：总结 + 问答合计，草稿 7 是 1.49 倍，草稿 15 是 1.48 倍，达标。
//   草稿 7：总结每轮猜对 0.57 个、1.41 倍；问答 0.86 个、1.62 倍；对照 0.02 个、0.95 倍。总结和问答各条差别很大：1.17 到 2.96 倍。
//   带草稿和草稿 0 选出的词完全一致。8 条都和正常生成不同，草稿 0 也一样，所以不是草稿造成的。
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "rkllm.h"

using Clock = std::chrono::steady_clock;
using Tokens = std::vector<int32_t>;
double ms(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }

bool is_end(int32_t token) { return token == 151645 || token == 151643; } // Qwen2.5 的 <|im_end|> 和 <|endoftext|>

// ---------- 1. 找草稿：纯字符串查找，不用模型 ----------
// 拿最后 n 个 token，在前文里找最近一次同样的出现，把它后面的最多 max_draft 个抄下来。先找长的，找不到再找短的。
Tokens find_draft(const Tokens &all, int max_draft, int min_match) {
    const int size = all.size();
    for (int n = 3; n >= min_match; n--) {
        for (int start = size - n - 1; start >= 0; start--) { // 从后往前；size - n 是结尾自己，要跳过
            if (std::equal(all.end() - n, all.end(), all.begin() + start)) {
                const int from = start + n, to = std::min(size, from + max_draft);
                return Tokens(all.begin() + from, all.begin() + to);
            }
        }
    }
    return {}; // 没找到：这一轮不带草稿
}

// ---------- 2. 调用 NPU ----------
struct Call { // 一次 rkllm_run 的结果
    Tokens tokens;                       // 正常生成时：生成的 token
    std::vector<Clock::time_point> times;
    Tokens best;                         // 核对时：每个新位置上，模型选的下一个 token
    std::vector<float> margin;           // 第一名比第二名高多少分，用来判断不一致是不是因为分数太接近
    bool error = false;
};

int on_result(RKLLMResult *r, void *userdata, LLMCallState state) {
    Call &call = *static_cast<Call *>(userdata);
    if (state == RKLLM_RUN_ERROR) call.error = true;
    // WAITING：选出的词只是半个汉字，文字还不完整，但 token 和打分都有效。只认 NORMAL 会漏数中文词，核对时还会报“返回 0 行”
    if ((state != RKLLM_RUN_NORMAL && state != RKLLM_RUN_WAITING) || r == nullptr) return 0;
    if (r->logits.logits == nullptr) {
        call.tokens.push_back(r->token_id);
        call.times.push_back(Clock::now());
        return 0;
    }
    const int vocab = r->logits.vocab_size;
    for (int i = 0; i < r->logits.num_tokens; i++) {
        const float *row = r->logits.logits + size_t(i) * vocab;
        int best = 0;
        float second = -1e30f;
        for (int j = 1; j < vocab; j++) {
            if (row[j] > row[best]) {
                second = row[best];
                best = j;
            } else if (row[j] > second) {
                second = row[j];
            }
        }
        call.best.push_back(best);
        call.margin.push_back(row[best] - second);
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
        p.top_k = 1; // 每次都取分数最高的。推测解码靠“选出的词相同”来核对，所以不能随机选
        p.repeat_penalty = 1.0;
        p.ignore_eos_token = false; // 说完就停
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
    Call generate(Tokens tokens, int n) { return run(tokens, RKLLM_INFER_GENERATE, n); }
    Call check(Tokens tokens) { return run(tokens, RKLLM_INFER_GET_LOGITS, 1); } // 每次给全部 token，相同的前缀由 RKLLM 自动复用

private:
    Call run(Tokens &tokens, RKLLMInferMode mode, int n) {
        Call call;
        RKLLMInput in{};
        in.role = "user";
        in.input_type = RKLLM_INPUT_TOKEN;
        in.token_input.input_ids = tokens.data();
        in.token_input.n_tokens = tokens.size();
        RKLLMInferParam infer{};
        infer.mode = mode;
        infer.max_new_tokens = n;
        if (rkllm_run(handle_, &in, &infer, &call) != 0 || call.error) throw std::runtime_error("推理失败");
        return call;
    }
    LLMHandle handle_ = nullptr;
};

// ---------- 3. 两种生成方式 ----------
struct Result {
    Tokens out;
    std::vector<float> margin;  // 和 out 一一对应；第 1 个来自正常生成，没有分数，记 -1
    double first_ms = 0;        // 首字延迟
    double decode_ms = 0;       // 第 1 个 token 出来以后，到结束
    int rounds = 0, with_draft = 0, drafted = 0, accepted = 0;
    int extra = 0;              // 本该在 KV Cache 里、却又重算的 token 数，正常是 0
    double speed() const { return decode_ms > 0 ? (out.size() - 1) * 1000 / decode_ms : 0; }
};

Result plain(Model &model, const Tokens &prompt, int max_new) {
    model.clear();
    const auto start = Clock::now();
    Call call = model.generate(prompt, max_new);
    if (call.tokens.empty()) throw std::runtime_error("没有生成任何 token");
    Result r;
    r.out = call.tokens;
    r.first_ms = ms(start, call.times.front());
    r.decode_ms = ms(call.times.front(), call.times.back());
    return r;
}

Result speculative(Model &model, const Tokens &prompt, int max_new, int max_draft, int min_match) {
    model.clear();
    const auto start = Clock::now();
    Result r;
    r.out = model.generate(prompt, 1).tokens; // 读提示词，得到第 1 个 token
    if (r.out.empty()) throw std::runtime_error("没有生成任何 token");
    r.margin.push_back(-1);
    const auto first = Clock::now();
    r.first_ms = ms(start, first);

    Tokens all = prompt; // 提示词 + 已经确定的 token
    all.push_back(r.out[0]);
    while (int(r.out.size()) < max_new && !is_end(r.out.back())) {
        // a. 抄草稿。这一轮最多确定“草稿 + 1”个，不要超过总数
        const int room = max_new - int(r.out.size()) - 1;
        const Tokens draft = find_draft(all, std::min(max_draft, room), min_match);
        const int n_draft = draft.size();

        // b. 最后一个确定的 token + 草稿，一次送进去。上一轮猜错的部分和现在的前缀不同，RKLLM 会自动丢掉
        Tokens input = all;
        input.insert(input.end(), draft.begin(), draft.end());
        const Call call = model.check(input);
        const int skip = int(call.best.size()) - (1 + n_draft); // 只要最后 1 + n_draft 行
        if (skip < 0) throw std::runtime_error("返回的行数不够：要 " + std::to_string(1 + n_draft) + " 行，只有 " + std::to_string(call.best.size()) + " 行");

        // c. 第 i 行是模型在第 i 个位置选的词：和草稿相同就收下，继续看下一行；第一个不同的地方，用模型的词，后面全部作废
        int used = 0; // 收下了几个草稿
        for (int i = 0; i <= n_draft; i++) {
            const int32_t token = call.best[skip + i];
            r.out.push_back(token);
            r.margin.push_back(call.margin[skip + i]);
            all.push_back(token);
            const bool hit = i < n_draft && token == draft[i];
            used += hit;
            if (!hit || is_end(token)) break;
        }
        r.rounds++;
        r.with_draft += n_draft > 0;
        r.drafted += n_draft;
        r.accepted += used;
        r.extra += skip;
    }
    r.decode_ms = ms(first, Clock::now());
    return r;
}

// 从第几个开始不同（从 0 数）；完全相同返回 -1
int first_diff(Tokens a, Tokens b) {
    while (!a.empty() && is_end(a.back())) a.pop_back(); // 正常生成不一定会把结束符交出来，比较时都去掉
    while (!b.empty() && is_end(b.back())) b.pop_back();
    const auto p = std::mismatch(a.begin(), a.end(), b.begin(), b.end());
    return p.first == a.end() && p.second == b.end() ? -1 : int(p.first - a.begin());
}

// ---------- 4. 读提示词、跑测试、汇总 ----------
struct Prompt {
    std::string kind, name;
    Tokens tokens;
};

std::vector<Prompt> load_prompts(const std::string &path) {
    std::ifstream file(path);
    std::vector<Prompt> prompts;
    std::string line;
    while (std::getline(file, line)) {
        std::istringstream in(line);
        Prompt p;
        in >> p.kind >> p.name;
        for (int32_t t; in >> t;) p.tokens.push_back(t);
        if (!p.tokens.empty()) prompts.push_back(p);
    }
    if (prompts.empty()) throw std::runtime_error("提示词文件打不开或是空的：" + path);
    return prompts;
}

struct Total { // 同一类任务的合计
    double tokens = 0, ms = 0;
    int rounds = 0, accepted = 0;
    void add(const Result &r) { tokens += r.out.size() - 1, ms += r.decode_ms, rounds += r.rounds, accepted += r.accepted; }
    double speed() const { return ms > 0 ? tokens * 1000 / ms : 0; }
};

int main(int argc, char **argv) try {
    if (argc < 3) {
        std::cerr << "用法：spec_decode 模型.rkllm spec_prompts.txt [最多生成几个=128] [草稿长度=0,7,15] [最少几个词对上才抄=2]\n";
        return 1;
    }
    const int max_new = argc > 3 ? std::stoi(argv[3]) : 128;
    std::vector<int> drafts;
    std::istringstream list(argc > 4 ? argv[4] : "0,7,15");
    for (std::string item; std::getline(list, item, ',');) drafts.push_back(std::stoi(item));
    const int min_match = argc > 5 ? std::stoi(argv[5]) : 2;
    if (drafts.empty() || drafts[0] != 0) throw std::runtime_error("草稿长度的第一个必须是 0，其他长度要和它比对");
    if (max_new < 2 || min_match < 1 || min_match > 3) throw std::runtime_error("最多生成几个至少是 2；最少几个词对上是 1 到 3");

    const std::vector<Prompt> prompts = load_prompts(argv[2]);
    size_t longest = 0;
    for (const Prompt &p : prompts) longest = std::max(longest, p.tokens.size());
    Model model(argv[1], int(longest) + max_new + 32);
    plain(model, prompts[0].tokens, 16); // 预热，不算

    std::ofstream csv("spec_decode.csv"), text("spec_tokens.txt");
    csv << "kind,name,prompt_tokens,mode,tokens,first_ms,decode_ms,tok_per_s,speedup,rounds,rounds_with_draft,drafted,accepted,extra,diff_from_draft0,diff_from_plain\n";
    std::map<std::string, std::map<std::string, Total>> totals; // 类型 -> 做法 -> 合计
    bool all_same = true;
    int extra = 0;

    for (const Prompt &p : prompts) {
        const Result base = plain(model, p.tokens, max_new);
        printf("\n%s %s（提示词 %zu 个 token）\n", p.kind.c_str(), p.name.c_str(), p.tokens.size());
        printf("  正常      %6.1f token/s，生成 %zu 个，首字 %.0f ms\n", base.speed(), base.out.size(), base.first_ms);
        Result zero;
        auto save = [&](const std::string &mode, const Result &r, int diff0, int diff_plain) {
            csv << p.kind << ',' << p.name << ',' << p.tokens.size() << ',' << mode << ',' << r.out.size() << ',' << r.first_ms << ',' << r.decode_ms << ','
                << r.speed() << ',' << (base.speed() > 0 ? r.speed() / base.speed() : 0) << ',' << r.rounds << ',' << r.with_draft << ',' << r.drafted << ','
                << r.accepted << ',' << r.extra << ',' << diff0 << ',' << diff_plain << '\n';
            text << p.kind << ' ' << p.name << ' ' << mode;
            for (int32_t t : r.out) text << ' ' << t;
            text << '\n';
            for (const std::string &kind : {p.kind, std::string(p.kind == "对照" ? "" : "总结+问答")})
                if (!kind.empty()) totals[kind][mode].add(r);
        };
        save("正常", base, -1, -1);
        for (int k : drafts) {
            const Result r = speculative(model, p.tokens, max_new, k, min_match);
            if (k == 0) zero = r;
            const int diff0 = first_diff(zero.out, r.out), diff_plain = first_diff(base.out, r.out);
            const std::string mode = "草稿" + std::to_string(k);
            printf("  草稿 %-3d  %6.1f token/s（%.2f 倍），生成 %zu 个用了 %d 轮；带草稿 %d 轮，抄 %d 个，猜对 %d 个，平均每轮猜对 %.2f 个\n", k, r.speed(),
                   base.speed() > 0 ? r.speed() / base.speed() : 0, r.out.size(), r.rounds, r.with_draft, r.drafted, r.accepted, r.rounds ? double(r.accepted) / r.rounds : 0);
            if (diff0 >= 0) {
                all_same = false;
                printf("            !! 从第 %d 个词开始和草稿 0 不同，草稿 0 在这里第一名只比第二名高 %.3f 分\n", diff0, diff0 < int(zero.margin.size()) ? zero.margin[diff0] : -1);
            }
            if (k == 0 && diff_plain >= 0) printf("            从第 %d 个词开始和正常生成不同\n", diff_plain);
            save(mode, r, diff0, diff_plain);
            extra += r.extra;
            fflush(stdout);
        }
    }

    printf("\n合计（只算生成阶段）\n");
    for (auto &[kind, modes] : totals) {
        const double base = modes["正常"].speed();
        printf("  %s：正常 %.1f token/s", kind.c_str(), base);
        for (int k : drafts) {
            const Total &t = modes["草稿" + std::to_string(k)];
            printf("；草稿 %d：%.1f（%.2f 倍，每轮猜对 %.2f 个）", k, t.speed(), base > 0 ? t.speed() / base : 0, t.rounds ? double(t.accepted) / t.rounds : 0);
        }
        printf("\n");
    }
    printf("带草稿和草稿 0 %s；多重算的 token：%d 个%s\n", all_same ? "完全一致" : "不一致，先查原因", extra, extra ? "（前缀没有按预期复用，速度偏慢）" : "");
} catch (const std::exception &e) {
    std::cerr << "出错：" << e.what() << "\n";
    return 1;
}
