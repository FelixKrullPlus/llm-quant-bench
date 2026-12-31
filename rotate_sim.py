"""模拟实验：不分组，只靠转换前“旋转”权重，能不能降低 4 bit 逐通道的损失？

思路来自 QuaRot：给权重乘正交矩阵把大数值摊匀，相邻的层互相抵消，量化前输出不变。激活值始终是 FP16。
用法：python rotate_sim.py 模型目录
标准（实验前定好），主配置 = rotate_scale + 4 bit 逐通道 + 最大值法，看比 FP16 高多少：
两份文本都 <= 10% 达标；都 <= 36%（之前约 72%，至少减半）值得上工具包试；否则停。
"""

import csv
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM

N_CTX = 512
TEXTS = {"course": (116, 6.940), "wikitext2": (100, 10.092)}  # 文本：(段数, 已知的 FP16 困惑度)
NAMES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def fake_quant(w, method):
    """4 bit 逐通道对称量化再还原，和 group_quant_sim.py 的逐通道一致。"""
    x = w.float()
    peak = x.abs().amax(1, keepdim=True)
    best = best_err = None
    for ratio in [1.0] if method == "max" else torch.linspace(0.3, 1.0, 20).tolist():
        scale = peak * ratio / 7
        scale = torch.where(scale > 0, scale, torch.ones_like(scale))
        y = (x / scale).round().clamp(-7, 7) * scale
        err = (y - x).square().mean(1, keepdim=True)
        if best is None:
            best, best_err = y, err
        else:
            best, best_err = torch.where(err < best_err, y, best), torch.minimum(err, best_err)
    return best


@torch.no_grad()
def chunk_losses(model, text):
    """每段的平均罚分，算法和 make_tokens.py --check 一致。"""
    n = TEXTS[text][0]
    ids = np.fromfile(f"data/tokens/{text}.bin", dtype=np.int32)[: n * N_CTX]
    keep = torch.arange(N_CTX // 2, N_CTX - 1).cuda()
    losses = []
    for x in torch.from_numpy(ids.astype(np.int64)).view(n, N_CTX).cuda():
        logits = model(x[None], use_cache=False, logits_to_keep=keep).logits[0].float()
        losses.append(torch.nn.functional.cross_entropy(logits, x[N_CTX // 2 + 1 :]).item())
    return np.array(losses)


def random_rotation(n, gen):
    q, r = torch.linalg.qr(torch.randn(n, n, dtype=torch.float64, generator=gen))
    return (q * r.diagonal().sign()).float()


def transform(raw, cfg, kind, seed=0):
    """返回变换后的整套权重（内存里，FP16）。kind：fold 只合并归一化；rotate 加旋转；rotate_scale 再加缩放。"""
    w, done = {}, {}  # 内存只有 16 GB：每次只把一层展开成 float32，处理完就转回 FP16

    def load(prefix):
        w.update({k: raw.get_tensor(k).half().float() for k in raw.keys() if k.startswith(prefix)})

    def finish():
        for k in list(w):
            done[k] = w.pop(k).half()

    gen = torch.Generator().manual_seed(seed)
    Q = random_rotation(cfg.hidden_size, gen)
    d = cfg.hidden_size // cfg.num_attention_heads
    kv, rep = cfg.num_key_value_heads, cfg.num_attention_heads // cfg.num_key_value_heads

    def fold(norm, users):  # 归一化层的逐元素系数会挡住旋转，先合并进后面的矩阵
        for u in users:
            w[u] *= w[norm]
        w[norm] = torch.ones_like(w[norm])

    # 词向量和 lm_head 原来共用一份，但要乘的东西不同，必须拆成两份
    load("model.embed_tokens.")
    if kind != "fold":
        w["model.embed_tokens.weight"] = w["model.embed_tokens.weight"] @ Q
    finish()
    load("model.norm.")
    w["lm_head.weight"] = raw.get_tensor("model.embed_tokens.weight").half().float()
    fold("model.norm.weight", ["lm_head.weight"])
    if kind != "fold":
        w["lm_head.weight"] = w["lm_head.weight"] @ Q
    finish()
    for i in range(cfg.num_hidden_layers):
        load(f"model.layers.{i}.")
        a, m = f"model.layers.{i}.self_attn.", f"model.layers.{i}.mlp."
        fold(f"model.layers.{i}.input_layernorm.weight", [a + f"{x}_proj.weight" for x in "qkv"])
        fold(f"model.layers.{i}.post_attention_layernorm.weight", [m + "gate_proj.weight", m + "up_proj.weight"])
        if kind == "fold":
            finish()
            continue
        for n in [a + f"{x}_proj.weight" for x in "qkv"] + [m + "gate_proj.weight", m + "up_proj.weight"]:
            w[n] = w[n] @ Q  # 读主干的矩阵：输入方向旋转
        for n in (a + "o_proj.weight", m + "down_proj.weight"):
            w[n] = Q.T @ w[n]  # 写回主干的矩阵：输出方向旋转
        # V 和 O 之间每个头内部也能旋转；共用同一组 K/V 的头必须用同一个旋转
        for h in range(kv):
            R = random_rotation(d, gen)
            s = slice(h * d, (h + 1) * d)
            w[a + "v_proj.weight"][s] = R.T @ w[a + "v_proj.weight"][s]
            w[a + "v_proj.bias"][s] = R.T @ w[a + "v_proj.bias"][s]
            for j in range(h * rep, (h + 1) * rep):
                t = slice(j * d, (j + 1) * d)
                w[a + "o_proj.weight"][:, t] = w[a + "o_proj.weight"][:, t] @ R
        if kind == "rotate_scale":
            # down 的输入在激活函数之后，不能旋转，只能逐列缩放：down 各列拉到一样大，up 的对应行乘回来
            s = w[m + "down_proj.weight"].square().mean(0).sqrt()
            s = (s / s.log().mean().exp()).clamp(0.05, 20)
            w[m + "down_proj.weight"] /= s
            w[m + "up_proj.weight"] *= s[:, None]
        finish()
    return done


model = AutoModelForCausalLM.from_pretrained(sys.argv[1], dtype=torch.float16).eval()
raw = safe_open(f"{sys.argv[1]}/model.safetensors", "pt")  # 用到哪个读哪个；原始权重始终不变
model.config.tie_word_embeddings = False
model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight.detach().clone())
model.cuda()
params = dict(model.named_parameters())
targets = [n for n in params if n.endswith(tuple(f"{x}.weight" for x in NAMES))]
assert len(targets) == 196 and set(params) == set(raw.keys()) | {"lm_head.weight"}

ALL, DOWN = "all", "down_proj"
PLAN = [  # (变换, 随机种子, [(scale 方法, 量化哪些矩阵)])
    ("fold", 0, [("max", ALL)]),
    ("rotate", 0, [("max", ALL), ("search", ALL)]),
    ("rotate_scale", 0, [("max", ALL), ("search", ALL), ("max", "only_down"), ("max", "except_down")]),
    ("rotate_scale", 1, [("max", ALL)]),  # 换一个随机旋转，看结论稳不稳
]
rows = []
Path("results/raw").mkdir(parents=True, exist_ok=True)
for kind, seed, quants in PLAN:
    state = None  # 先释放上一套
    state = transform(raw, model.config, kind, seed)
    assert all(v.isfinite().all() for v in state.values())
    for method, scope in [("none", "none")] + quants:
        quantized = 0
        for n, p in params.items():  # 每次都从变换后的原始权重开始
            v = state[n].cuda()
            use = n in targets and scope != "none" and (scope == ALL or (DOWN in n) == (scope == "only_down"))
            quantized += use
            p.data.copy_(fake_quant(v, method) if use else v)
        assert quantized == {"none": 0, ALL: 196, "only_down": 28, "except_down": 168}[scope]
        for text, (_, known) in TEXTS.items():
            losses = chunk_losses(model, text)
            np.savetxt(f"results/raw/rotate_{text}_{kind}_s{seed}_{method}_{scope}.txt", losses, fmt="%.6f")
            ppl = float(np.exp(losses.mean()))
            rows.append([text, kind, seed, method, scope, f"{ppl:.4f}", f"{(ppl / known - 1) * 100:.2f}"])
            print(*rows[-1], flush=True)
            if scope == "none":
                assert abs(ppl / known - 1) <= 0.005, "变换后不等价，停下查原因"

with open("results/rotate_sim.csv", "w", newline="") as f:
    out = csv.writer(f, lineterminator="\n")
    out.writerow(["text", "transform", "seed", "scale_method", "quantized", "ppl", "increase_pct"])
    out.writerows(rows)
print(f"完成，显存峰值 {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")
