"""把评测文本变成 token 文件，给 NPU 上的 rkllm_bench 用。

用法：python npu/make_tokens.py 模型目录 文本.txt 输出.bin [--check]
--check：在显卡上用 transformers 按同样的切法算一遍困惑度，应该和 llama.cpp 的 FP16 结果一致。
"""

import argparse
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

N_CTX = 512  # 每段多少个 token，和 llama-perplexity -c 512 一致
parser = argparse.ArgumentParser()
parser.add_argument("model")
parser.add_argument("text")
parser.add_argument("out")
parser.add_argument("--check", action="store_true")
args = parser.parse_args()

text = Path(args.text).read_text()
ids = AutoTokenizer.from_pretrained(args.model)(text, add_special_tokens=False)["input_ids"]
np.array(ids, dtype=np.int32).tofile(args.out)
print(f"{len(ids)} 个 token，{len(ids) // N_CTX} 段 -> {args.out}")

if args.check:
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16).cuda().eval()
    chunks = torch.tensor(ids[: len(ids) // N_CTX * N_CTX]).view(-1, N_CTX)
    nll = count = 0
    per_chunk = []  # 每段平均每个 token 的负对数似然，用来和 NPU 逐段对比
    with torch.no_grad():
        for i in range(0, len(chunks), 2):
            x = chunks[i : i + 2].cuda()
            # 只算后半段：第 k 个位置的打分预测第 k+1 个 token
            logits = model(x).logits[:, N_CTX // 2 : -1].float()
            target = x[:, N_CTX // 2 + 1 :]
            loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), target.flatten(), reduction="none")
            nll += loss.sum().item()
            per_chunk += loss.view(target.shape).mean(1).tolist()
            count += target.numel()
    np.savetxt(Path(args.out).with_suffix(".fp16.txt"), per_chunk, fmt="%.4f")
    print(f"transformers FP16 困惑度 {np.exp(nll / count):.4f}（{count} 个位置）")
