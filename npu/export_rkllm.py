"""把 Hugging Face 模型转成 RK3588 NPU 用的 .rkllm。在 rkllm 环境里运行（Python 3.10，rkllm-toolkit 2.0.0）。

用法：python npu/export_rkllm.py 模型目录 校准.json 输出.rkllm 量化类型 [量化算法] [--hybrid 比例]
量化类型：w8a8、w4a8、w4a16。w = 权重位数，a = 激活值（层与层之间传的数）位数。
量化算法：normal（默认）或 grq（官方说明：专门优化 4 bit 权重，慢很多）。
--hybrid 0.25：对量化最敏感的约 25% 的块改用 W8A8，其余用指定的类型。
注意：显存不够时，工具只打一行 "Calculating quantization sensitivity failed" 就退回不混合，仍然返回成功。
      所以混合精度要配 --calib-batch 4，转完看一眼文件是不是变大了。
"""

import argparse
import sys
import time

import torch
from rkllm.api import RKLLM

# rkllm-toolkit 2.0.0 是按 torch 2.6 写的，GRQ 会给 LinearLR 传 verbose（只控制打印），新版 torch 已经删掉这个参数。
_linear_init = torch.optim.lr_scheduler.LinearLR.__init__
torch.optim.lr_scheduler.LinearLR.__init__ = lambda self, *a, verbose=None, **k: _linear_init(self, *a, **k)

parser = argparse.ArgumentParser()
parser.add_argument("model")
parser.add_argument("dataset")
parser.add_argument("out")
parser.add_argument("dtype")
parser.add_argument("algorithm", nargs="?", default="normal")
parser.add_argument("--hybrid", type=float, default=0)
parser.add_argument("--calib-batch", type=int, default=None)  # 校准样本分批，省显存
parser.add_argument("--device", default="cpu")  # cuda 快很多，6 GB 显存要配 --float16
parser.add_argument("--float16", action="store_true")
args = parser.parse_args()


def check(ret, step):
    if ret != 0:
        sys.exit(f"{step}失败，返回 {ret}")


start = time.time()
llm = RKLLM()
check(llm.load_huggingface(model=args.model, device=args.device, dtype="float16" if args.float16 else "float32"), "加载")
check(
    llm.build(
        do_quantization=True,
        optimization_level=1,  # 1 = 优先保精度
        quantized_dtype=args.dtype,
        quantized_algorithm=args.algorithm,
        target_platform="rk3588",
        num_npu_core=3,
        dataset=args.dataset,
        hybrid_rate=args.hybrid,
        calib_batch_size=args.calib_batch,
    ),
    "量化",
)
check(llm.export_rkllm(args.out), "导出")
print(f"完成 {args.out}，用时 {time.time() - start:.0f} 秒")
