"""模拟实验：4 bit 权重损失大，是不是因为一个 scale 管的权重太多？

伪量化：权重量化后立刻还原成 FP16 再推理，激活值始终是 FP16。只在电脑上模拟，不等于 RKLLM 的内部做法。
用法：python group_quant_sim.py 模型目录        （需要 data/tokens/ 里的两份 token 文件）

猜想（实验前写下，比 FP16 高多少）：4 bit 逐通道 60%，4 bit 每 32 个一组 10%，8 bit 逐通道 2%。
"""

import csv
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

N_CTX = 512
TEXTS = {"course": (116, 6.940), "wikitext2": (100, 10.092)}  # 文本：(段数, 已知的 FP16 困惑度)
NAMES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
CONFIGS = [(b, g, "max") for b in (4, 8) for g in (0, 128, 32)] + [(4, g, "search") for g in (0, 128, 32)]


def fake_quant(w, bits, group, method):
    """对称量化再还原。w 是 [输出, 输入]；group=0 表示逐通道（一整行一个 scale）。"""
    qmax = 2 ** (bits - 1) - 1  # 4 bit 是 7，8 bit 是 127
    x = w.float().reshape(w.shape[0], -1, group or w.shape[1])  # [行, 组, 组内权重]，不会跨行
    peak = x.abs().amax(-1, keepdim=True)
    best, best_err = None, None
    # 搜索法：在最大值的 0.3～1.0 倍里取 20 个候选，每组各自选均方误差最小的
    for ratio in [1.0] if method == "max" else torch.linspace(0.3, 1.0, 20).tolist():
        scale = peak * ratio / qmax
        scale = torch.where(scale > 0, scale, torch.ones_like(scale))  # 全零的组，避免除以 0
        y = (x / scale).round().clamp(-qmax, qmax) * scale
        err = (y - x).square().mean(-1, keepdim=True)
        if best is None:
            best, best_err = y, err
        else:
            best = torch.where(err < best_err, y, best)
            best_err = torch.minimum(err, best_err)
    return best.reshape(w.shape)


def test_fake_quant():
    torch.manual_seed(0)
    w = torch.randn(6, 256) * torch.logspace(-3, 1, 256)  # 各列大小悬殊
    w[2] = 0  # 整行全零
    for bits in (4, 8):
        qmax = 2 ** (bits - 1) - 1
        for group in (0, 128, 32):
            size = group or 256
            by_max, by_search = (fake_quant(w, bits, group, m) for m in ("max", "search"))
            assert by_max.isfinite().all() and (by_max[2] == 0).all()
            for r in range(6):
                for c in range(0, 256, size):  # 逐组核对，顺便确认分组方向没有弄反
                    a, m, s = (t[r, c : c + size] for t in (w, by_max, by_search))
                    assert max(len(m.unique()), len(s.unique())) <= 2 * qmax + 1
                    assert (m - a).abs().max() <= a.abs().max() / qmax / 2 * 1.0001 + 1e-9
                    assert (s - a).square().mean() <= (m - a).square().mean() * 1.0001
    print("检查 2 通过：取值个数、误差范围、分组方向、全零组")


@torch.no_grad()
def chunk_losses(model, text):
    """每段的平均罚分（负对数似然），算法和 make_tokens.py --check 一致。"""
    n = TEXTS[text][0]
    ids = np.fromfile(f"data/tokens/{text}.bin", dtype=np.int32)[: n * N_CTX]
    chunks = torch.from_numpy(ids.astype(np.int64)).view(n, N_CTX)
    keep = torch.arange(N_CTX // 2, N_CTX - 1).cuda()  # 只取后半段的 255 个位置，省显存
    losses = []
    for x in chunks.cuda():
        logits = model(x[None], use_cache=False, logits_to_keep=keep).logits[0].float()
        assert len(logits) == 255
        losses.append(torch.nn.functional.cross_entropy(logits, x[N_CTX // 2 + 1 :]).item())
    return np.array(losses)


test_fake_quant()
model = AutoModelForCausalLM.from_pretrained(sys.argv[1], dtype=torch.float16).cuda().eval()
layers = {n: m for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and n.endswith(NAMES)}
assert len(layers) == 196
original = {n: p.detach().cpu().clone() for n, p in model.named_parameters()}  # 原始权重存在内存里
targets = {f"{n}.weight" for n in layers}
assert model.lm_head.weight is model.model.embed_tokens.weight  # 共用一份，不能误改

rows, base = [], {}
Path("results/raw").mkdir(parents=True, exist_ok=True)
for bits, group, method in [(16, 0, "none")] + CONFIGS:
    gran = "none" if bits == 16 else f"g{group}" if group else "per_channel"
    if bits != 16:
        for n, m in layers.items():  # 每次都从原始权重开始，不在上一个配置上叠加
            m.weight.data.copy_(fake_quant(original[f"{n}.weight"].cuda(), bits, group, method))
        changed = {n for n, p in model.named_parameters() if not torch.equal(p.cpu(), original[n])}
        assert changed == targets, "改动的矩阵不是预期的 196 个"  # 也就说明词向量、bias、归一化层没变
    for text, (_, known) in TEXTS.items():
        losses = chunk_losses(model, text)
        np.savetxt(f"results/raw/group_quant_{text}_w{bits}_{gran}_{method}.txt", losses, fmt="%.6f")
        ppl = float(np.exp(losses.mean()))
        if bits == 16:
            base[text] = ppl
            assert abs(ppl / known - 1) <= 0.005, f"{text} 基准 {ppl:.4f} 和已知的 {known} 相差超过 0.5%"
        rows.append([text, bits, gran, method, f"{ppl:.4f}", f"{(ppl / base[text] - 1) * 100:.2f}"])
        print(*rows[-1], flush=True)

with open("results/group_quant_sim.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["text", "bits", "granularity", "scale_method", "ppl", "increase_pct"])
    w.writerows(rows)
print(f"四项检查全部通过，显存峰值 {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")
