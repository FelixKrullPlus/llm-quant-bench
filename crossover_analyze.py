"""分析 crossover.sh 的结果：从提问到答完，CPU 和 NPU 谁更快。

用法：python crossover_analyze.py 原始数据目录 results/crossover_rk3588.csv
"""

import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

raw, out = Path(sys.argv[1]), sys.argv[2]


def load(device):
    data = defaultdict(dict)  # (提示词长度, 第几次) -> {第几个 token: 毫秒}
    with open(raw / f"crossover_{device}.csv") as f:
        for r in csv.DictReader(f):
            data[int(r["prompt_tokens"]), int(r["rep"])][int(r["token_index"])] = float(r["ms"])
    return data


cpu, npu = load("cpu"), load("npu")
prompts = sorted({p for p, _ in cpu})
reps = sorted({k for _, k in cpu})
n_gen = max(cpu[prompts[0], reps[0]])
for name, data in ("CPU", cpu), ("NPU", npu):
    assert all(len(data[p, k]) == n_gen for p in prompts for k in reps), f"{name} 数据不完整"
    print(f"{name} 每次的总时间（秒）")
    for p in prompts:
        t = [data[p, k][n_gen] / 1000 for k in reps]
        print(f"  提示词 {p:3}：", *(f"{x:.2f}" for x in t), f"  相差 {(max(t) / min(t) - 1) * 100:.1f}%")

rows = []
for p in prompts:
    lead = {}  # 生成 n 个 token 时，CPU 比 NPU 早多少毫秒（负数 = 落后）
    for n in range(1, n_gen + 1):
        c, d = median(cpu[p, k][n] for k in reps), median(npu[p, k][n] for k in reps)
        lead[n] = d - c
    wins = [n for n in lead if lead[n] > 0]
    best = max(lead, key=lead.get)
    rows.append({
        "prompt_tokens": p,
        "cpu_ttft_ms": round(median(cpu[p, k][1] for k in reps)),
        "npu_ttft_ms": round(median(npu[p, k][1] for k in reps)),
        "cpu_total_s": round(median(cpu[p, k][n_gen] for k in reps) / 1000, 2),
        "npu_total_s": round(median(npu[p, k][n_gen] for k in reps) / 1000, 2),
        "cpu_wins_from": wins[0] if wins else "",
        "cpu_wins_to": wins[-1] if wins else "",
        "best_lead_s": round(lead[best] / 1000, 2),
        "best_lead_at": best,
    })  # fmt: skip
    print(rows[-1])
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys())
    w.writeheader()
    w.writerows(rows)
