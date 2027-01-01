"""估计推测解码在各个硬件上能快几倍：实测的“一次处理 n 个要多久” × 板子上记录下来的猜对情况。

用法：python spec_estimate.py        先用 npu/make_spec_prompts.py 生成 data/spec_prompts.txt
前提：猜对几个由模型和文字决定，换硬件不变（文字用 NPU W8A8 生成的那一份）。
用 NPU 检查过这个办法：草稿 7 算出来 1.47 倍，实测 1.49 倍。CPU 和 3060 只有估算，没有真的跑推测解码循环。
"""

import csv
from pathlib import Path

MAX_NEW = 128  # 和 npu/spec_decode.cpp 一致
DRAFTS = (1, 2, 3, 7, 15)


def find_draft(tokens, max_draft):
    """和 spec_decode.cpp 的 find_draft 相同：最后 3 个（不行就 2 个）token 上次出现在哪，抄后面的。"""
    for n in (3, 2):
        for start in range(len(tokens) - n - 1, -1, -1):
            if tokens[start : start + n] == tokens[-n:]:
                return tokens[start + n :][:max_draft]
    return []


def batch_sizes(prompt, output, max_draft):
    """把记录下来的文字重放一遍，返回每轮送进去几个 token。"""
    done, sizes = 1, []
    while done < len(output):
        draft = find_draft(prompt + output[:done], min(max_draft, MAX_NEW - done - 1))
        hit = 0
        while hit < len(draft) and done + hit < len(output) and draft[hit] == output[done + hit]:
            hit += 1
        sizes.append(1 + len(draft))
        done += hit + 1
    return sizes


def cost(table, n):
    """一次处理 n 个要多少毫秒；没测过的个数用相邻两个连线估计（只有个别几轮会用到）。"""
    if n in table:
        return table[n]
    low, high = max(k for k in table if k < n), min(k for k in table if k > n)
    return table[low] + (table[high] - table[low]) * (n - low) / (high - low)


def read(path, n_key):
    rows = (line.split() for line in Path(path).read_text().splitlines())
    return {tuple(r[:n_key]): [int(t) for t in r[n_key:]] for r in rows}


prompts = read("data/spec_prompts.txt", 2)
outputs = read("results/spec_tokens_rk3588.txt", 3)
costs = {}
for row in csv.DictReader(open("results/batch_cost.csv")):
    costs.setdefault((row["device"], row["model"]), {})[int(row["n"])] = float(row["ms"])

groups = {"总结+问答": ("总结", "问答"), "对照": ("对照",)}
for device, table in costs.items():
    print(*device, f"：正常 {1000 / table[1]:.1f} token/s")
    for name, kinds in groups.items():
        for k in DRAFTS:
            tokens = ms = 0
            for (kind, prompt_name), prompt in prompts.items():
                if kind in kinds:
                    output = outputs[kind, prompt_name, "草稿0"]
                    tokens += len(output) - 1
                    ms += sum(cost(table, n) for n in batch_sizes(prompt, output, k))
            print(f"  {name} 草稿 {k:<2} {tokens * table[1] / ms:.2f} 倍，{tokens * 1000 / ms:.1f} token/s")
