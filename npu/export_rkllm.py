"""把 Hugging Face 模型转成 RK3588 NPU 用的 .rkllm。在 rkllm 环境里运行（Python 3.10，rkllm-toolkit 2.0.0）。

用法：python npu/export_rkllm.py 模型目录 校准.json 输出.rkllm 量化类型 [量化算法] [--hybrid 比例]
量化类型：w8a8、w4a8、w4a16。w = 权重位数，a = 激活值（层与层之间传的数）位数。
量化算法：normal（默认）或 grq（官方说明：专门优化 4 bit 权重，慢很多）。
--hybrid 0.2：约 20% 的权重块用另一种精度，其余用指定的类型。
"""

import argparse
import sys
import time

from rkllm.api import RKLLM

parser = argparse.ArgumentParser()
parser.add_argument("model")
parser.add_argument("dataset")
parser.add_argument("out")
parser.add_argument("dtype")
parser.add_argument("algorithm", nargs="?", default="normal")
parser.add_argument("--hybrid", type=float, default=0)
parser.add_argument("--device", default="cpu")
args = parser.parse_args()


def check(ret, step):
    if ret != 0:
        sys.exit(f"{step}失败，返回 {ret}")


start = time.time()
llm = RKLLM()
check(llm.load_huggingface(model=args.model, device=args.device, dtype="float32"), "加载")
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
    ),
    "量化",
)
check(llm.export_rkllm(args.out), "导出")
print(f"完成 {args.out}，用时 {time.time() - start:.0f} 秒")
