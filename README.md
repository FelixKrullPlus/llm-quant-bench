# llm-quant-bench

Qwen2.5-1.5B-Instruct 在不同量化精度、不同硬件上的精度、速度和内存对比。进行中：RTX 3060 已测，RK3588 的 CPU 和 NPU 待测。

## 结果：RTX 3060 笔记本版（6 GB）
| 精度 | 权重 | 读提示词（512） | 生成（128） | 峰值显存 | 困惑度 ↓ |
|---|---|---|---|---|---|
| FP16 | 2945 MiB | 6252 token/s | 69.7 token/s | 3422 MiB | 10.037 ± 0.070 |
| Q8_0 | 1565 MiB | 7207 token/s | 121.5 token/s | 2016 MiB | 10.051 ± 0.070 |
| Q4_K_M | 935 MiB | 6786 token/s | 181.0 token/s | 1386 MiB | 10.565 ± 0.075 |

速度：llama-bench，跑 5 次取平均，标准差都小于 2%。困惑度：wikitext-2 测试集全文，上下文 512。± 是困惑度估计的标准误差；三个模型用同一份文本，差值的误差会更小（没有单独计算）。

## 运行
```bash
python bench_speed.py results/speed_3060.csv ~/models/gguf/*.gguf   # 测速时不要跑别的任务
./eval_ppl.sh 模型.gguf                                             # 文本放在 data/wikitext2_test.txt
```
llama.cpp 版本：525dba5（2026-12-25），CUDA 12.8 编译。
