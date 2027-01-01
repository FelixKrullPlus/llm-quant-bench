"""汇总 attn_cost.csv：上下文变长后，多出来的时间在哪一类运算里。用法：python3 attn_cost_report.py attn_cost.csv"""
import csv
import statistics as st
import sys
from collections import defaultdict

KINDS = ["mlp", "qkvo", "lm_head", "attention", "other"]
wall = defaultdict(float)  # (轮, 是否重算, 上下文, 类别, 第几遍) -> ms
step, temp = {}, {}
for r in csv.DictReader(open(sys.argv[1])):
    key = (int(r["round"]), int(r["repeat"]), int(r["context"]))
    wall[(*key, r["kind"], int(r["pass"]))] += float(r["wall_ms"])
    step[key], temp[key] = float(r["step_ms"]), float(r["soc_c"])
rounds = sorted({k[0] for k in step})
contexts = sorted({k[2] for k in step})


def mid(f):
    return st.median(f(r) for r in rounds if (r, 1, contexts[0]) in step)


print("完整轮数:", sum((r, 1, contexts[0]) in step for r in rounds), " 温度:", min(temp.values()), "-", max(temp.values()))
print("上下文  每个token  " + "  ".join(f"{k:>9}" for k in KINDS) + "   token/s  三轮最小-最大")
for c in contexts:
    ok = [step[r, 0, c] for r in rounds if (r, 0, c) in step]
    print(f"{c:5d}  {mid(lambda r: step[r, 0, c]):8.1f}  " + "  ".join(f"{mid(lambda r: wall[r, 0, c, k, 0]):9.2f}" for k in KINDS)
          + f"  {1000 / st.median(ok):7.1f}  {min(ok):.1f}-{max(ok):.1f}")
print("\n和最短的上下文比，多出来的时间占比")
for c in contexts[1:]:
    more = {k: mid(lambda r: wall[r, 0, c, k, 0] - wall[r, 0, contexts[0], k, 0]) for k in KINDS}
    total = sum(more.values())
    print(f"{c:5d}  多 {total:5.1f} ms  " + "  ".join(f"{k} {v:+.2f} ({v / total:.0%})" for k, v in more.items()))
print("\n注意力：第一遍，以及紧接着重算（数据已在缓存里）")
for c in contexts:
    first, kq, soft, full = (mid(lambda r: wall[r, 1, c, "attention", p]) for p in range(4))
    print(f"{c:5d}  第一遍 {first:6.2f}  重算 {full:6.2f}（少 {1 - full / first:4.0%}）  其中 Q·K {kq:6.2f}  softmax {soft - kq:6.2f}  乘 V 累加 {full - soft:6.2f}")
