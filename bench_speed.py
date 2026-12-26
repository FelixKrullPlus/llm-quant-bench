"""测速：每个模型的读提示词速度、生成速度、峰值显存。逐个运行，不能同时跑别的任务。

用法：python bench_speed.py 结果.csv 模型1.gguf 模型2.gguf ... [--ngl 0 表示只用 CPU]
"""

import argparse
import csv
import json
import os
import subprocess
import threading
import time
from pathlib import Path

BENCH = os.environ.get("LLAMA_BENCH", str(Path.home() / "code/llama.cpp/build/bin/llama-bench"))
parser = argparse.ArgumentParser()
parser.add_argument("out")
parser.add_argument("models", nargs="+")
parser.add_argument("--ngl", type=int, default=99)  # 多少层放显卡，99 = 全部
parser.add_argument("--threads", type=int, default=8)
parser.add_argument("--reps", type=int, default=5)
args = parser.parse_args()


def gpu_mem(pid):
    """这个进程占的显存（MiB），没有显卡时返回 0。"""
    try:
        text = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], text=True
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return 0
    return sum(int(m) for p, m in (line.split(",") for line in text.splitlines()) if int(p) == pid)


rows = []
for model in args.models:
    cmd = [BENCH, "-m", model, "-ngl", str(args.ngl), "-t", str(args.threads),
           "-p", "512", "-n", "128", "-r", str(args.reps), "-o", "json"]  # fmt: skip
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    peak, done = [0], threading.Event()

    def watch():
        while not done.is_set():
            peak[0] = max(peak[0], gpu_mem(p.pid))
            time.sleep(0.2)

    t = threading.Thread(target=watch)
    t.start()
    out, err = p.communicate()
    done.set()
    t.join()
    if p.returncode != 0:
        raise SystemExit(f"{model} 失败：\n{err[-800:]}")
    result = {("prompt" if r["n_prompt"] else "gen"): r for r in json.loads(out)}
    size = result["gen"]["model_size"] / 2**20
    rows.append({
        "model": Path(model).stem, "ngl": args.ngl, "weights_MiB": round(size),
        "prompt_tok_s": round(result["prompt"]["avg_ts"], 1), "prompt_std": round(result["prompt"]["stddev_ts"], 1),
        "gen_tok_s": round(result["gen"]["avg_ts"], 1), "gen_std": round(result["gen"]["stddev_ts"], 1),
        "peak_vram_MiB": peak[0],
    })  # fmt: skip
    print(rows[-1], flush=True)
with open(args.out, "w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys())
    w.writeheader()
    w.writerows(rows)
