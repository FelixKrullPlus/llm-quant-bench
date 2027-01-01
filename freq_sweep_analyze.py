"""汇总 npu/freq_sweep.sh 的结果：每档的生成耗时、首字延迟、带宽，再对每个硬件拟合 T = A + B/f。
用法：python freq_sweep_analyze.py 输出目录 [汇总.csv]。判断标准写在 freq_sweep.sh 开头。"""
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np

out = Path(sys.argv[1])
WEIGHT_GIB = 1489 / 1024  # W8A8 每个 token 要读的权重
KNOBS = {"cpu": "cpu_mhz", "dmc": "dmc_mhz", "npu": "npu_mhz"}


def read(name):
    with open(out / name) as f:
        return list(csv.DictReader(f))


times = defaultdict(lambda: defaultdict(dict))
info = {}
for r in read("tokens.csv"):
    p = int(r["point"])
    times[p][int(r["rep"])][int(r["index"])] = float(r["ms"])
    info[p] = {k: r[k] for k in ("knob", "cpu_mhz", "dmc_mhz", "npu_mhz")}
npu_bw = {int(r["point"]): r for r in read("npu_bw.csv")}
cpu_bw = {int(r["point"]): r["cpu_membw"] for r in read("cpu_bw.csv")}
seen = defaultdict(list)
for r in read("freqs.csv"):
    seen[int(r["point"])].append(r)

rows = []
for p, reps in sorted(times.items()):
    gen = [(t[64] - t[1]) / 63 for t in reps.values()]
    i, s = info[p], seen[p]
    want = [i["cpu_mhz"], i["cpu_mhz"], i["dmc_mhz"], i["npu_mhz"]]
    held = np.mean([[r["cpu4_mhz"], r["cpu6_mhz"], r["dmc_mhz"], r["npu_mhz"]] == want for r in s])
    bw = float(npu_bw[p]["GiB_s_median"])
    m = re.findall(r"([\d.]+) GiB/s", cpu_bw[p])
    rows.append({"point": p, **i, "gen_ms": round(median(gen), 2), "gen_min": round(min(gen), 2), "gen_max": round(max(gen), 2),
                 "ttft_ms": round(median(t[1] for t in reps.values()), 1), "npu_bw_gib_s": bw, "npu_bw_correct": npu_bw[p]["correct"],
                 "cpu_bw_gib_s": m[-1] if m else "", "weight_ms_at_bw": round(WEIGHT_GIB / bw * 1000, 1),
                 "max_temp_c": max(int(r["max_temp_mc"]) for r in s) / 1000, "freq_held": f"{held:.0%}"})

w = csv.DictWriter(open(sys.argv[2], "w") if len(sys.argv) > 2 else sys.stdout, rows[0].keys(), lineterminator="\n")
w.writeheader()
w.writerows(rows)

base = [r for r in rows if r["knob"] == "base"]
b = [r["gen_ms"] for r in base]
print(f"\n基准 {b} ms，相差 {max(b) / min(b) - 1:.1%}（超过 3% 就作废）")
for key, name in (("gen_ms", "生成"), ("ttft_ms", "首字")):
    for knob, col in KNOBS.items():
        top = int(base[0][col])
        pts = [(top, median(r[key] for r in base))] + [(int(r[col]), r[key]) for r in rows if r["knob"] == knob]
        if len(pts) < 3:
            continue
        x, y = np.array([1 / f for f, _ in pts]), np.array([t for _, t in pts])
        B, A = np.polyfit(x, y, 1)
        err = np.abs(A + B * x - y) / y
        print(f"{name} {knob}: A = {A:.1f}，B/f = {B / top:.1f} ms，最大误差 {err.max():.1%}"
              f"{'（超过 5%，不报贡献）' if err.max() > 0.05 else ''}；各档 {[(f, t) for f, t in sorted(pts, reverse=True)]}")
