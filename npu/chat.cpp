// 在 RK3588 NPU 上和模型对话：边生成边显示，每轮结束打印速度。
// 编译（板子上）：g++ -O2 -std=c++17 chat.cpp -o chat -L. -lrkllmrt -Wl,-rpath,'$ORIGIN'
// 用法：./chat 模型.rkllm        输入 clear 清空历史，exit 退出
#include <chrono>
#include <cstdio>
#include <iostream>
#include <string>

#include "rkllm.h"

using Clock = std::chrono::steady_clock;

struct Turn { // 一轮对话的计时
    Clock::time_point start, first;
    bool got_first = false;
    RKLLMPerfStat perf{};
};

int on_result(RKLLMResult *r, void *userdata, LLMCallState state) {
    Turn &turn = *static_cast<Turn *>(userdata);
    if (state == RKLLM_RUN_ERROR) {
        std::cerr << "\n推理出错\n";
    } else if (state == RKLLM_RUN_FINISH && r != nullptr) {
        turn.perf = r->perf; // 整轮的统计只在结束时给出
    } else if (state == RKLLM_RUN_NORMAL && r != nullptr && r->text != nullptr) {
        if (!turn.got_first) {
            turn.first = Clock::now();
            turn.got_first = true;
        }
        std::cout << r->text << std::flush; // 不 flush 的话，字会攒成一批才显示
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 2) {
        std::cerr << "用法：chat 模型.rkllm\n";
        return 1;
    }
    RKLLMParam p = rkllm_createDefaultParam();
    p.model_path = argv[1];
    p.max_context_len = 4096;
    p.max_new_tokens = 512;
    p.top_k = 1; // 每次取分数最高的词，回答可重复
    p.repeat_penalty = 1.1;
    p.skip_special_token = true;
    p.extend_param.enabled_cpus_num = 4;
    p.extend_param.enabled_cpus_mask = 0xF0; // 4–7 号大核
    RKLLMCallback cb{};
    cb.result_callback = on_result;
    LLMHandle model = nullptr;
    if (rkllm_init(&model, &p, &cb) != 0) {
        std::cerr << "模型加载失败：" << argv[1] << "\n";
        return 1;
    }

    std::string line;
    while (std::cout << "\n你：" << std::flush && std::getline(std::cin, line) && line != "exit") {
        if (line.empty()) {
            continue;
        }
        if (line == "clear") {
            rkllm_clear_kv_cache(model, 0, nullptr, nullptr);
            std::cout << "已清空历史\n";
            continue;
        }
        RKLLMInput in{};
        in.role = "user";
        in.input_type = RKLLM_INPUT_PROMPT; // 给文字，运行库自己套聊天模板、切 token
        in.prompt_input = line.c_str();
        RKLLMInferParam infer{};
        infer.mode = RKLLM_INFER_GENERATE;
        infer.keep_history = 1; // 保留 KV Cache，下一轮只需要读新的提问

        Turn turn;
        turn.start = Clock::now();
        std::cout << "模型：";
        if (rkllm_run(model, &in, &infer, &turn) != 0) {
            std::cerr << "推理失败\n";
            break;
        }
        double wait = std::chrono::duration<double, std::milli>(turn.first - turn.start).count();
        printf("\n[首字 %.0f ms；读入 %d 个 token；生成 %d 个，%.1f token/s；内存峰值 %.0f MB]\n",
               turn.got_first ? wait : 0.0, turn.perf.prefill_tokens, turn.perf.generate_tokens,
               turn.perf.generate_time_ms > 0 ? turn.perf.generate_tokens * 1000 / turn.perf.generate_time_ms : 0.0,
               turn.perf.memory_usage_mb);
        std::fflush(stdout);
    }
    rkllm_destroy(model);
    return 0;
}
