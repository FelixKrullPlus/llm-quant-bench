"""模拟实验：同为 8 bit，NPU 的 W8A8 为什么比 GGUF 的 Q8_0 损失大？是不是因为激活值的一个 scale 管的数太多？

伪量化：权重和每个矩阵的输入（激活值）压成 INT8 后立刻还原，再用 FP16 推理。只在电脑上模拟，不等于 RKLLM 在板子上的内部做法。
W8A8 的激活值规则来自黑盒测试：在 rkllm-toolkit 2.0.0 的电脑仿真里，给一层喂大小不同的向量，从输出反推。
结果是每个 token 的整个向量共用一个 scale，等于它自己的最大绝对值 / 127，推理时现算。完全不给校准文本，转出来的文件也一样。
用法：python act_quant_sim.py 模型目录        （需要 data/tokens/ 里的两份 token 文件，约 1 分钟）

猜想（实验前写下，比 FP16 高多少）：每个 token 一个 scale 2%～3%，每 32 个数一个 scale 0.1%～0.3%。
"""

import csv
import sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM

N_CTX = 512
TEXTS = {"course": (116, 6.940), "wikitext2": (100, 10.092)}  # 文本：(段数, 已知的 FP16 困惑度)
# (权重几个数共用一个 scale, 激活值几个数共用一个 scale)：None 不量化，0 是一整行或一个 token 的整个向量
CONFIGS = {"FP16": (None, None), "只量化权重": (0, None), "只量化激活值": (None, 0), "W8A8": (0, 0), "激活值改成每 32 个": (0, 32), "Q8_0": (32, 32)}


def fake_quant(x, group):
    """8 bit 对称量化再还原，沿最后一维分组。group=0 表示最后一维整个共用一个 scale。"""
    y = x.float().unflatten(-1, (-1, group or x.shape[-1]))
    scale = (y.abs().amax(-1, keepdim=True) / 127).clamp_min(1e-9)  # 全零的组，避免除以 0
    return ((y / scale).round().clamp(-127, 127) * scale).flatten(-2).to(x.dtype)


def test_fake_quant():
    torch.manual_seed(0)
    x = torch.randn(3, 256)
    x[1] *= 100  # 一个 token 的数大 100 倍
    x[2] = 0
    x[0, 5] = 60  # 离群值
    whole, grouped = fake_quant(x, 0), fake_quant(x, 32)
    for r in range(2):  # 每个 token 用自己的最大值定格子，别的 token 不受影响
        step = x[r].abs().max() / 127
        assert (whole[r] - x[r]).abs().max() <= step / 2 * 1.001 and torch.equal(fake_quant(x[r : r + 1], 0)[0], whole[r])
    assert (whole[2] == 0).all() and (grouped[2] == 0).all()
    err_whole, err_grouped = ((q[0, 32:] - x[0, 32:]).abs().mean() for q in (whole, grouped))
    assert err_grouped < err_whole / 10  # 分组后，离群值只影响自己那一组（前 32 个）
    print("检查通过：格子大小、token 之间互不影响、离群值只影响自己那一组、全零")


@torch.no_grad()
def chunk_losses(model, text):
    """每段的平均罚分（负对数似然），算法和 group_quant_sim.py 一致。"""
    n = TEXTS[text][0]
    ids = np.fromfile(f"data/tokens/{text}.bin", dtype=np.int32)[: n * N_CTX]
    keep = torch.arange(N_CTX // 2, N_CTX - 1).cuda()
    losses = []
    for x in torch.from_numpy(ids.astype(np.int64)).view(n, N_CTX).cuda():
        logits = model(x[None], use_cache=False, logits_to_keep=keep).logits[0].float()
        losses.append(torch.nn.functional.cross_entropy(logits, x[N_CTX // 2 + 1 :]).item())
    return np.array(losses)


test_fake_quant()
model = AutoModelForCausalLM.from_pretrained(sys.argv[1], dtype=torch.float16).cuda().eval()
model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight.detach().clone())  # 和词向量分开，量化输出层时不误改词向量
layers = [m for m in model.modules() if isinstance(m, torch.nn.Linear)]
assert len(layers) == 197  # 28 层 × 7，加输出层
original = [m.weight.detach().cpu().clone() for m in layers]
act_group = None
for m in layers:
    m.register_forward_pre_hook(lambda _, args: None if act_group is None else (fake_quant(args[0], act_group), *args[1:]))

rows, base = [], {}
for name, (weight_group, act_group) in CONFIGS.items():
    for m, w in zip(layers, original):  # 每次都从原始权重开始
        m.weight.data.copy_(w if weight_group is None else torch.cat([fake_quant(p.cuda(), weight_group) for p in w.split(20000)]))
    for text, (_, known) in TEXTS.items():
        ppl = float(np.exp(chunk_losses(model, text).mean()))
        if name == "FP16":
            base[text] = ppl
            assert abs(ppl / known - 1) <= 0.005, f"{text} 基准 {ppl:.4f} 和已知的 {known} 相差超过 0.5%"
        shown = ["none" if g is None else "whole" if g == 0 else f"g{g}" for g in (weight_group, act_group)]
        rows.append([text, *shown, f"{ppl:.4f}", f"{(ppl / base[text] - 1) * 100:.2f}"])
        print(name, *rows[-1], flush=True)

with open("results/act_quant_sim.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["text", "weight_group", "activation_group", "ppl", "increase_pct"])
    w.writerows(rows)
