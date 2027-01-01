// 超过上下文上限时，RKLLM 是报错，还是悄悄截断？
// 编译（板子上）：g++ -O2 -std=c++17 limit_test.cpp -o limit_test -L. -lrkllmrt -Wl,-rpath,'$ORIGIN'
// 用法：limit_test 模型.rkllm tokens.bin 上下文上限 提示词长度:生成长度[:跳过前几个 token] ...
// 输出每次的返回值、错误状态、运行库说自己读了多少 token、生成了哪些 token。换一个大的上限再跑，就能比出内容对不对。
#include <cstdio>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "rkllm.h"

struct Run {
    std::vector<int> ids;
    int prefill = -1;
    bool error = false, finish = false;
};

int on_result(RKLLMResult *r, void *userdata, LLMCallState state) {
    Run &run = *static_cast<Run *>(userdata);
    run.error |= state == RKLLM_RUN_ERROR;
    run.finish |= state == RKLLM_RUN_FINISH;
    if (r != nullptr && r->perf.prefill_tokens > 0) {
        run.prefill = r->perf.prefill_tokens;
    }
    if (r != nullptr && (state == RKLLM_RUN_NORMAL || state == RKLLM_RUN_WAITING)) {
        run.ids.push_back(r->token_id);
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 5) {
        std::cerr << "用法：limit_test 模型.rkllm tokens.bin 上下文上限 提示词长度:生成长度[:跳过] ...\n";
        return 1;
    }
    std::ifstream f(argv[2], std::ios::binary);
    std::vector<int32_t> all(8192);
    if (!f.read(reinterpret_cast<char *>(all.data()), all.size() * 4)) {
        std::cerr << "tokens 文件打不开或太短\n";
        return 1;
    }
    RKLLMParam p = rkllm_createDefaultParam();
    p.model_path = argv[1];
    p.max_context_len = std::stoi(argv[3]);
    p.max_new_tokens = 64;
    p.top_k = 1; // 结果可重复，才能比较
    p.repeat_penalty = 1.0;
    p.ignore_eos_token = true;
    p.extend_param.embed_flash = 0;
    p.extend_param.enabled_cpus_num = 4;
    p.extend_param.enabled_cpus_mask = 0xF0;
    RKLLMCallback cb{};
    cb.result_callback = on_result;
    LLMHandle handle = nullptr;
    if (rkllm_init(&handle, &p, &cb) != 0) {
        std::cerr << "模型加载失败\n";
        return 1;
    }
    for (int i = 4; i < argc; i++) {
        int n_prompt = 0, n_gen = 0, skip = 0;
        if (sscanf(argv[i], "%d:%d:%d", &n_prompt, &n_gen, &skip) < 2 || skip + n_prompt > int(all.size())) {
            std::cerr << "参数不对：" << argv[i] << "\n";
            return 1;
        }
        std::vector<int32_t> tokens(all.begin() + skip, all.begin() + skip + n_prompt);
        rkllm_clear_kv_cache(handle, 0, nullptr, nullptr);
        Run run;
        RKLLMInput in{};
        in.role = "user";
        in.input_type = RKLLM_INPUT_TOKEN;
        in.token_input.input_ids = tokens.data();
        in.token_input.n_tokens = tokens.size();
        RKLLMInferParam infer{};
        infer.mode = RKLLM_INFER_GENERATE;
        infer.max_new_tokens = n_gen;
        const int rc = rkllm_run(handle, &in, &infer, &run);
        int cached = -1;
        rkllm_get_kv_cache_size(handle, &cached);
        printf("CASE 上限=%s 提示词=%d 跳过=%d 要生成=%d | 返回值=%d 错误=%d 结束=%d 读了=%d 缓存=%d 生成了=%zu |", argv[3],
               n_prompt, skip, n_gen, rc, run.error, run.finish, run.prefill, cached, run.ids.size());
        for (int id : run.ids) {
            printf(" %d", id);
        }
        printf("\n");
        fflush(stdout);
    }
    rkllm_destroy(handle);
    return 0;
}
