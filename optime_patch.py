"""给 llama.cpp 的副本加计时：每个运算做完后回调一次，报告用时。只改副本，不改原来的。
用法：python3 optime_patch.py llama.cpp副本的目录
"""
import pathlib
import sys

root = pathlib.Path(sys.argv[1])


def replace(path, old, new):
    text = path.read_text()
    assert text.count(old) == 1, f"{path} 里找到 {text.count(old)} 处，应该是 1 处：{old[:60]}"
    path.write_text(text.replace(old, new))


cpu = root / "ggml/src/ggml-cpu/ggml-cpu.c"
replace(cpu, "static thread_ret_t ggml_graph_compute_thread(void * data) {", '''// pass：0 = 正常计算；1–3 = 注意力紧接着重算（数据已在缓存里）：1 只做 Q·K，2 加上 softmax，3 全部
__attribute__((visibility("default"))) void (*ggml_optime_cb)(const struct ggml_tensor * node, int pass, double wall_us, double work_us) = NULL;
__attribute__((visibility("default"))) int ggml_optime_repeat = 0;
int ggml_optime_fa_mode = 3;
static int64_t optime_work[2][64];
static int64_t optime_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t) ts.tv_sec * 1000000000 + ts.tv_nsec;
}

static thread_ret_t ggml_graph_compute_thread(void * data) {''')
replace(cpu, "    for (int node_n = 0; node_n < cgraph->n_nodes && atomic_load_explicit(&tp->abort, memory_order_relaxed) != node_n; node_n++) {",
        "    int optime_k = 0;\n    int64_t optime_start = optime_ns();\n"
        "    for (int node_n = 0; node_n < cgraph->n_nodes && atomic_load_explicit(&tp->abort, memory_order_relaxed) != node_n; node_n++) {")
# 每个线程记下自己真正在算的时间；0 号线程在全部线程到齐后，记这个运算的总时间
DONE = '''optime_work[optime_k & 1][state->ith] = optime_ns() - optime_t0;
            ggml_barrier(state->threadpool);
            if (state->ith == 0 && ggml_optime_cb) {
                const int64_t now = optime_ns();
                int64_t work = 0;
                for (int i = 0; i < params.nth; i++) work += optime_work[optime_k & 1][i];
                ggml_optime_cb(node, PASS, (now - optime_start) / 1e3, work / 1e3 / params.nth);
            }
            optime_k++;
            optime_start = optime_ns();'''
replace(cpu, "        const int n_fused = ggml_cpu_try_fuse_ops(cgraph, node_n, &params, cplan);",
        "        int64_t optime_t0 = optime_ns();\n        const int n_fused = ggml_cpu_try_fuse_ops(cgraph, node_n, &params, cplan);")
replace(cpu, '''        if (node_n + 1 < cgraph->n_nodes) {
            ggml_barrier(state->threadpool);
        }
''', "        {\n            " + DONE.replace("PASS", "0") + '''
        }
        if (ggml_optime_repeat && node->op == GGML_OP_FLASH_ATTN_EXT) {
            for (int mode = 1; mode <= 3; mode++) {
                if (state->ith == 0) ggml_optime_fa_mode = mode;
                ggml_barrier(state->threadpool);
                optime_start = optime_t0 = optime_ns();
                ggml_compute_forward(&params, node);
                ''' + DONE.replace("PASS", "mode") + '''
            }
        }
''')

ops = root / "ggml/src/ggml-cpu/ops.cpp"
text = ops.read_text()
a = text.index("static void ggml_compute_forward_flash_attn_ext_f16_one_chunk(")
b = text.index("static void ggml_compute_forward_flash_attn_ext_tiled(")
part = text[a:b]


def sub(old, new):
    global part
    assert part.count(old) == 1, old
    part = part.replace(old, new)


sub("            s += mv; // apply mask\n", "            s += mv; // apply mask\n            if (fa_mode == 1) { S += s; continue; }\n")
sub("            // V += v*expf(s - M)\n", "            if (fa_mode == 2) { S = S*ms + vs; continue; }\n            // V += v*expf(s - M)\n")
sub("    int ith = params->ith;\n", "    int ith = params->ith;\n    const int fa_mode = ggml_optime_fa_mode;\n")
ops.write_text(text[:a] + 'extern "C" int ggml_optime_fa_mode;\n' + part + text[b:])

# llama.cpp 会把 FP32 的 KV 转回 FP16 再算注意力。设了环境变量 KEEP_F32_KV 就不转，FP32 的对照才有效
graph = root / "src/llama-graph.cpp"
for x in "kv":
    old = f"{x} = ggml_cast(ctx0, {x}, GGML_TYPE_F16);"
    replace(graph, old, f'if (!getenv("KEEP_F32_KV")) {old}')
graph.write_text("#include <cstdlib>\n" + graph.read_text())
print("改好了")
