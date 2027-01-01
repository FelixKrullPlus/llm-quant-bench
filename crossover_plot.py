"""画 CPU / NPU 分界线：线上方 CPU 先答完，线下方 NPU 先答完。

用法：python crossover_plot.py 固定频率.csv 默认调频.csv 输出.png
输入是 crossover_analyze.py 的输出。
"""

import csv
import sys

import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Noto Sans CJK JP"
INK, MUTED, MAX_GEN = "#191919", "#666666", 1024

fig, ax = plt.subplots(figsize=(8, 5), dpi=160)
series = ("固定频率", sys.argv[1], "#257de0"), ("默认调频", sys.argv[2], "#f47230")
for name, path, color in series:
    rows = list(csv.DictReader(open(path)))
    won = [(int(r["prompt_tokens"]), int(r["cpu_wins_from"])) for r in rows if r["cpu_wins_from"]]
    lost = [int(r["prompt_tokens"]) for r in rows if not r["cpu_wins_from"]]
    ax.plot(*zip(*won), color=color, lw=2, marker="o", ms=8, label=name, zorder=3)
    for x, y in won:
        ax.annotate(y, (x, y), (-8, 8), textcoords="offset points", ha="right", color=INK)
    for x in lost:  # 测到最长也没赢：只能说分界线在图的上方
        ax.plot(x, MAX_GEN, marker="^", ms=9, color=color, zorder=3)
        ax.annotate(f"提示词 {x}：到 {MAX_GEN} 也赢不了", (x, MAX_GEN), (10, -4),
                    textcoords="offset points", color=INK)  # fmt: skip
    x, y = won[-1]
    ax.annotate(name, (x, y), (10, -4), textcoords="offset points", color=INK, weight="bold")

ax.text(150, 860, "线上方：CPU 先答完", color=MUTED)
ax.text(760, 200, "线下方：NPU 先答完", color=MUTED)
ax.set(xlim=(64, 1180), ylim=(0, 1100), xlabel="提示词长度（token）", ylabel="生成长度（token）")
ax.set_xticks([128, 256, 384, 512, 768, 1024])
ax.set_title("CPU 至少要生成多少个 token，才能比 NPU 先答完", loc="left", color=INK)
ax.grid(color="#e8e8e8", lw=0.8)
ax.spines[["top", "right"]].set_visible(False)
ax.tick_params(colors=MUTED, length=0)
ax.legend(frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig(sys.argv[3])
