"""汇总 sustain.sh 的结果：每 5 分钟的速度、温度、频率。用法：python sustain_analyze.py 原始数据目录 results/sustain_rk3588.csv"""

import csv
import sys
from pathlib import Path
from statistics import mean, median

raw, out = Path(sys.argv[1]), sys.argv[2]


def read(name):
    with open(raw / name) as f:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]


rows = []
for path in sorted(raw.glob("sustain_*_speed.csv")):
    name = path.stem[len("sustain_"):-len("_speed")]
    speed = read(path.name)
    board = read(f"sustain_{name.replace('both_cpu', 'both').replace('both_npu', 'both')}_monitor.csv")
    for a in range(0, int(speed[-1]["elapsed_s"]) - 60, 300):
        s = [r for r in speed if a < r["elapsed_s"] <= a + 300]
        b = [r for r in board if a <= r["elapsed_s"] < a + 300]
        rows.append({
            "test": name, "from_min": a // 60, "rounds": len(s),
            "prompt_tok_s": round(median(r["prompt_tok_s"] for r in s), 1),
            "gen_tok_s": round(median(r["gen_tok_s"] for r in s), 2),
            "soc_c": round(mean(r["soc_c"] for r in b), 1), "bigcore_c": round(mean(r["bigcore0_c"] for r in b), 1),
            "npu_c": round(mean(r["npu_c"] for r in b), 1), "cpu_mhz_avg": round(mean(r["cpu4_mhz"] for r in b)),
            "cpu_mhz_min": round(min(r["cpu4_mhz"] for r in b)), "npu_mhz_min": round(min(r["npu_mhz"] for r in b)),
            "dmc_mhz_min": round(min(r["dmc_mhz"] for r in b)),
            "cooling_samples": sum(r["cool_cpu4"] + r["cool_cpu6"] + r["cool_dmc"] > 0 for r in b), "samples": len(b),
        })  # fmt: skip
        print(*rows[-1].values(), sep="\t")
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys())
    w.writeheader()
    w.writerows(rows)
