"""测速：每个模型的读提示词速度、生成速度、峰值显存和内存。逐个运行，不能同时跑别的任务。

用法：python bench_speed.py 结果.csv 模型1.gguf 模型2.gguf ... [--ngl 0 表示只用 CPU]
板子：加 --ngl 0 --threads 4 --cores 4-7 --prompt 128 --gen 32 --reps 3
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
parser.add_argument("--prompt", type=int, default=512)  # 读多少个 token
parser.add_argument("--gen", type=int, default=128)  # 生成多少个 token
parser.add_argument("--cores", default="")  # 绑定到哪些 CPU 核，例如 4-7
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


def ram(pid):
    """这个进程到目前为止的内存峰值（MiB）。权重文件用 mmap 读进来的部分也算在里面。"""
    try:
        text = Path(f"/proc/{pid}/status").read_text()
    except OSError:
        return 0
    return next((int(x.split()[1]) // 1024 for x in text.splitlines() if x.startswith("VmHWM")), 0)


rows = []
for model in args.models:
    cmd = [BENCH, "-m", model, "-ngl", str(args.ngl), "-t", str(args.threads),
           "-p", str(args.prompt), "-n", str(args.gen), "-r", str(args.reps), "-o", "json"]  # fmt: skip
    if args.cores:
        cmd = ["taskset", "-c", args.cores, *cmd]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    peak, done = [0, 0], threading.Event()

    def watch():
        while not done.is_set():
            peak[0] = max(peak[0], gpu_mem(p.pid))
            peak[1] = max(peak[1], ram(p.pid))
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
        "model": Path(model).stem, "ngl": args.ngl, "threads": args.threads, "weights_MiB": round(size),
        "prompt_tok_s": round(result["prompt"]["avg_ts"], 1), "prompt_std": round(result["prompt"]["stddev_ts"], 1),
        "gen_tok_s": round(result["gen"]["avg_ts"], 1), "gen_std": round(result["gen"]["stddev_ts"], 1),
        "peak_vram_MiB": peak[0], "peak_ram_MiB": peak[1],
    })  # fmt: skip
    print(rows[-1], flush=True)
with open(args.out, "w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys())
    w.writeheader()
    w.writerows(rows)
