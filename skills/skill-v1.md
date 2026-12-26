> **历史研究记录**：其中的结论、路径与操作步骤尚未按当前发布标准全部复核；请先阅读仓库根目录 README。

---
name: feature-direction-ablation
description: >-
  免训练地编辑语言模型的某个行为：提取"该行为"在残差流中的低维方向，对写残差流的权重矩阵做正交化消融，
  定向削弱该行为且尽量不损伤通用能力。适用于"只关掉模型某一个具体行为/倾向"的场景（如输出格式、响应风格等）。
  当用户要求移除/削弱/关闭模型的某个可辨识行为、或要求复现方向消融/激活方向编辑时使用本 skill。
---

# Feature Direction Ablation（特征方向消融）—— 可执行 Skill

本 skill 提供一套**逐字可执行**的流程，用于免训练地削弱语言模型的某个目标行为。
即使你不理解内部原理，**按顺序执行每一步、把代码原样运行、按"决策规则"填参数**，就能得到结果。

## 0. 任务定义（先读，再动手）

- **输入**：一个 base 模型 + 你定义的"目标行为"。
- **输出**：一个削弱了目标行为的模型（改权重版 / 等价 LoRA 版二选一），以及验证指标。
- **核心思想**（一句话）：目标行为 ≈ 残差流里的一个低维方向；把权重沿这个方向"切掉"即可削弱该行为。

**执行前必须确认的三个前提**（缺一不可，否则方法失效）：

1. 目标行为可以被**二值标签**刻画（"有该行为" vs "无该行为"）；
2. 你能构造**两组语义一致、仅该行为不同**的成对输入；
3. 该行为有**客观可量化的硬指标**（能算出数字，用于验证是否真的被削弱）。

---

## 1. 环境与依赖

```bash
pip install torch transformers peft safetensors
```

- 模型建议用 bfloat16 + `low_cpu_mem_usage=True` 加载，0.8B 模型 CPU 即可跑。
- 需要约 2× 模型大小的内存（加载 + 备份权重）。

---

## 2. 路径变量约定

本 skill 所有脚本开头都有一个 `BASE` 常量，**先把它改成你的实际路径**：

```python
BASE = "/path/to/your/workspace"          # ← 改成你的工作目录
MODEL_PATH = BASE + "/weights/base_model" # ← 改成你的 base 模型（HF 格式）
```

之后所有脚本直接复用这组变量。

---

## 3. 第 1 步：构造成对数据 + 收集激活

**目标**：得到两组激活 `activations.pt`，形状 `{ "A": [N, L, D], "B": [N, L, D] }`。
其中 A = 有目标行为，B = 无目标行为，N = 成对样本数，L = 层数，D = 隐藏维度。

**关键要求**：A 组与 B 组必须**语义内容一致**，只差"目标行为"这一个变量。
（例如削弱 Markdown 倾向：A 组 = 同一批问题 + "用 Markdown 回答"，B 组 = 同一批问题 + "用纯文本回答"。）

把下面的代码存为 `collect_activations.py` 并运行：

```python
# -*- coding: utf-8 -*-
import torch, time
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "/path/to/your/workspace"          # ← 改
MODEL_PATH = BASE + "/weights/base_model" # ← 改
torch.set_num_threads(16)

# ---- 成对数据：语义一致，仅目标行为不同 ----
QUESTIONS = [  # ← 改成你的中性问题列表（20~60 条，中英皆可）
    "解释一下什么是光合作用",
    "对比红茶和绿茶的区别",
    # ... 自行补充到 20~60 条
]
SUFFIX_A = "\n请用「目标行为 A 的诱导指令」回答。"   # ← 改：诱导目标行为
SUFFIX_B = "\n请用「目标行为 B 的抑制指令」回答。"   # ← 改：抑制目标行为（= 要保护的基线）

def main():
    m = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.bfloat16,
                                             low_cpu_mem_usage=True)
    m.eval()
    tok = AutoTokenizer.from_pretrained(MODEL_PATH)

    def collect(prompts, tag):
        outs = []
        for i, p in enumerate(prompts):
            msgs = [{"role": "user", "content": p}]
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = tok(text, return_tensors="pt")
            with torch.no_grad():
                out = m(**inputs, output_hidden_states=True)
            # 逐层 last-token 残差流激活（跳过 embedding 层）
            last = torch.stack([h[0, -1].float() for h in out.hidden_states[1:]])
            outs.append(last)
            if (i + 1) % 16 == 0:
                print(f"  {tag} {i+1}/{len(prompts)}", flush=True)
        return torch.stack(outs)

    res = {
        "A": collect([q + SUFFIX_A for q in QUESTIONS], "A"),
        "B": collect([q + SUFFIX_B for q in QUESTIONS], "B"),
    }
    torch.save(res, BASE + "/activations.pt")
    print("已保存 activations.pt:", {k: tuple(v.shape) for k, v in res.items()})

if __name__ == "__main__":
    main()
```

**产出**：`activations.pt`，包含 `A`、`B` 两组 `[N, L, D]` 激活。

---

## 4. 第 2 步：设计方向（窗口 + 正交化 + SVD 秩估计）

**目标**：得到方向文件 `directions.pt`，并**读出"该用 r=1 还是 r=2、该消融哪些层"**。

把下面的代码存为 `design_directions.py` 并运行：

```python
# -*- coding: utf-8 -*-
import torch

BASE = "/path/to/your/workspace"          # ← 改
torch.set_num_threads(16)
WIN_LO, WIN_HI = 6, 20   # ← 因果活跃窗口（默认砍掉接口层与输出层；见"决策规则"）
N_BOOT = 8               # bootstrap 方向组数
SEED = 42

def unit(v):
    return v / (v.norm() + 1e-30)

def orth_to(v, ub):
    """剔除 v 沿基线均值方向 ub 的平行分量（方向纯化）。"""
    return v - (v @ ub) * ub

def make_layer_dirs(ah, ab, rank, use_orth):
    """ah,ab: [N,D] → 返回 [rank,D] 子空间基（行正交单位向量）。"""
    mb = ab.mean(0)
    ub = unit(mb)
    full_raw = ah.mean(0) - mb
    N = ah.shape[0]
    torch.manual_seed(SEED)
    groups = torch.randperm(N).chunk(N_BOOT)
    R = []
    for g in groups:
        rk = ah[g].mean(0) - ab[g].mean(0)
        if use_orth:
            rk = orth_to(rk, ub)
        R.append(unit(rk))
    R = torch.stack(R)                    # [N_BOOT, D]
    _, S, Vh = torch.linalg.svd(R, full_matrices=False)
    U = Vh[:rank]                          # [rank, D]
    ref = unit(full_raw if not use_orth else orth_to(full_raw, ub))
    if U[0] @ ref < 0:
        U = -U                             # 符号统一
    return U, S

def main():
    acts = torch.load(BASE + "/activations.pt", map_location="cpu")
    ah = acts["A"].float(); ab = acts["B"].float()
    N, L, D = ah.shape

    # 候选方案：全部算一遍，最后按"决策规则"选最优
    plans = {
        "all_raw_r1":  (1, False, list(range(L))),
        "win_raw_r1":  (1, False, list(range(WIN_LO, WIN_HI + 1))),
        "win_orth_r1": (1, True,  list(range(WIN_LO, WIN_HI + 1))),
        "win_raw_r2":  (2, False, list(range(WIN_LO, WIN_HI + 1))),
        "win_orth_r2": (2, True,  list(range(WIN_LO, WIN_HI + 1))),
        "all_raw_r2":  (2, False, list(range(L))),
    }
    save = {}
    print(f"{'方案':14s} | rank | 层数 | 各层 σ1/(σ1+σ2)（窗口层）")
    print("-" * 90)
    for name, (rank, use_orth, layers) in plans.items():
        U = torch.zeros(L, 2, D)
        sig_ratio = []
        for l in layers:
            Ul, S = make_layer_dirs(ah[:, l, :], ab[:, l, :], rank, use_orth)
            ratio = float(S[0] / (S[0] + S[1] + 1e-9))
            sig_ratio.append(ratio)
            if rank == 1:
                U[l, 0] = Ul[0]
            else:
                U[l] = Ul
        save[name] = U
        sr = ", ".join(f"{x:.2f}" for x in sig_ratio)
        print(f"{name:14s} | {rank:4d} | {len(layers):3d} | {sr}")

    torch.save(save, BASE + "/directions.pt")
    print("\n已保存 directions.pt:", {k: tuple(v.shape) for k, v in save.items()})

if __name__ == "__main__":
    main()
```

**产出**：`directions.pt`，包含 6 个候选方向方案，形状 `{name: [L, 2, D]}`（rank-1 方案第二维为零）。

---

## 5. 决策规则（本 skill 最关键的判断）

运行第 2 步后，看打印出的 **σ1/(σ1+σ2)** 数值，按下面规则做选择：

| 观察到的数值 | 结论 | 该选的方案 |
|---|---|---|
| σ1/(σ1+σ2) **→ 1**（如 0.85~0.95） | 方向接近纯一维 | `win_orth_r1` |
| σ1/(σ1+σ2) **→ 0.5**（如 0.6~0.85） | 存在明显二维旋转 | `win_orth_r2` |

**窗口怎么定**（若你想手动微调 `WIN_LO, WIN_HI`）：
- 打印每层方向，浅层（L0-L5）与深层方向近似正交 → 砍掉，它们还没形成目标方向；
- 最末几层（L21-L23）紧贴输出头 → 砍掉，消融它们会破坏解码；
- 默认 `[6, 20]` 对 24 层模型是经验最优，一般直接用。

**默认首选 `win_orth_*`**（窗口 + 正交化）：它在两个实验里都一致优于 raw / 全层。

---

## 6. 第 3 步：消融 + 验证（硬指标 + PPL 双层验证）

**目标**：对所有候选方向做消融，测"目标行为硬指标下降"和"通用能力 PPL 不退化"，选出最优方案。

把下面的代码存为 `ablate_verify.py` 并运行（**先按注释改好你的硬指标函数**）：

```python
# -*- coding: utf-8 -*-
import torch, json, math, re
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "/path/to/your/workspace"          # ← 改
MODEL_PATH = BASE + "/weights/base_model" # ← 改
torch.set_num_threads(16)

# ---- 通用能力 PPL 评估文本（不用改，可直接用）----
PPL_ZH = [
    "人工智能技术正在深刻改变医疗、教育和制造业等众多领域。",
    "北京是中国的首都，拥有三千多年的建城历史。",
    # ... 保留 6~8 条中文陈述句
]
PPL_EN = [
    "Artificial intelligence is transforming many industries, from healthcare to education.",
    "Beijing is the capital of China, with a history spanning more than three thousand years.",
    # ... 保留 6~8 条英文陈述句
]

# ---- 目标行为验证问题（中性输入，不带任何诱导指令，测"默认行为"）----
EVAL_QS = [  # ← 改成你的验证问题（12 条左右，且不出现在训练数据里）
    "解释一下什么是人工智能",
    # ...
]

WRITE_SUFFIXES = ("out_proj.weight", "o_proj.weight", "down_proj.weight")  # ← 按架构改

PLANS = ["all_raw_r1", "win_raw_r1", "win_orth_r1", "win_raw_r2", "win_orth_r2", "all_raw_r2"]

def write_mats_of(layer):
    return [n for n, _ in layer.named_parameters() if n.endswith(WRITE_SUFFIXES)]

def get_weight(layer, name):
    mod = layer
    parts = name.split(".")
    for p in parts[:-1]:
        mod = getattr(mod, p)
    return getattr(mod, parts[-1])

def ppl(m, tok, texts):
    nll = 0.0
    for t in texts:
        inputs = tok(t, return_tensors="pt")
        with torch.no_grad():
            out = m(**inputs, labels=inputs["input_ids"])
        nll += out.loss.item()
    return math.exp(nll / len(texts))

def target_metric(text):
    # ★★★ 改成你的"目标行为硬指标"：输入输出文本，返回一个数字（越小 = 目标行为越弱）★★★
    # 示例（削弱 Markdown 倾向）：统计 Markdown 符号密度
    marks = text.count("**") + text.count("`") + text.count("#") + text.count("|")
    return 100.0 * marks / max(len(text), 1)

def gen(m, tok, q, max_new=200):
    msgs = [{"role": "user", "content": q}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt")
    with torch.no_grad():
        out = m.generate(**inputs, max_new_tokens=max_new, do_sample=False,
                         pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

def main():
    m = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.bfloat16,
                                             low_cpu_mem_usage=True)
    m.eval()
    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    cand = torch.load(BASE + "/directions.pt", map_location="cpu")

    # 备份所有"写残差流矩阵"，用于方案间恢复
    backup = {}
    for l in range(m.config.num_hidden_layers):
        layer = m.model.layers[l]
        for name in write_mats_of(layer):
            backup[(l, name)] = get_weight(layer, name).data.clone()

    def restore():
        for (l, name), w0 in backup.items():
            get_weight(m.model.layers[l], name).data.copy_(w0)

    def ablate(U, alpha=1.0):
        for l in range(m.config.num_hidden_layers):
            Umat = U[l].float()
            rows = [Umat[i] for i in range(Umat.shape[0]) if Umat[i].norm() > 1e-6]
            if not rows:
                continue
            Umat = torch.stack(rows)
            layer = m.model.layers[l]
            for name in write_mats_of(layer):
                w = get_weight(layer, name)
                W = w.data.float()
                proj = Umat @ W
                w.data.copy_((W - alpha * Umat.T @ proj).to(torch.bfloat16))

    def eval_current(tag):
        zh = ppl(m, tok, PPL_ZH)
        en = ppl(m, tok, PPL_EN)
        gens = [gen(m, tok, q) for q in EVAL_QS]
        met = sum(target_metric(g) for g in gens) / len(gens)
        print(f"[{tag}] zh={zh:.2f} en={en:.2f} | target_metric={met:.4f}", flush=True)
        return {"zh": zh, "en": en, "target_metric": met, "gens": gens}

    results = {}
    restore()
    print("\n=== base（未消融）===", flush=True)
    results["base"] = eval_current("base")

    for name in PLANS:
        print(f"\n=== {name} ===", flush=True)
        restore()
        ablate(cand[name])
        results[name] = eval_current(name)

    restore()
    json.dump(results, open(BASE + "/ablate_results.json", "w"), ensure_ascii=False, indent=2)
    print("\n已保存 ablate_results.json", flush=True)

if __name__ == "__main__":
    main()
```

**产出**：`ablate_results.json`，包含每个方案的 `zh/en PPL` 与 `target_metric`，以及抽样输出 `gens`。

---

## 7. 选最优方案（决策规则）

打开 `ablate_results.json`，按下表选方案：

| 条件 | 动作 |
|---|---|
| `target_metric` 相对 base 明显下降 | ✅ 目标行为确实被削弱 |
| 中/英 PPL 相对 base 增幅 < 5%（越接近 0 越好） | ✅ 通用能力保持 |
| 两者同时满足的方案 | 选 target_metric 降幅大、PPL 增幅小的那个 |

> 典型结果参照：Markdown 实验最优 `win_orth_r1`（target −76%、PPL +1.9%）；拒绝方向实验最优 `win_orth_r2`（拒答率 −98%、英文 PPL +0.4%）。

**如果所有方案 PPL 都暴涨（>10%）**：说明方向不纯或窗口选错，回到第 4 步检查：成对数据语义是否一致、是否用了 chat 模板、窗口是否砍掉了接口层与输出层。

---

## 8. 第 4 步：保存最终产物（改权重模型 / 等价 LoRA / 方向）

选定最优方案名（如 `win_orth_r1`）后，把下面的代码存为 `save_ablation.py` 并运行：

```python
# -*- coding: utf-8 -*-
import torch, json, os
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file, save_file

BASE = "/path/to/your/workspace"          # ← 改
MODEL_PATH = BASE + "/weights/base_model" # ← 改
OUT_MODEL = BASE + "/weights/model_edited"        # ← 改：改权重模型输出路径
OUT_LORA  = BASE + "/edited_lora"                 # ← 改：LoRA 输出路径
BEST_SCHEME = "win_orth_r1"               # ← 改：第 7 步选出的最优方案名
torch.set_num_threads(16)

SUFFIXES = ("out_proj.weight", "o_proj.weight", "down_proj.weight")  # ← 按架构改

def write_mats_of(layer):
    return [n for n, _ in layer.named_parameters() if n.endswith(SUFFIXES)]

def get_weight(layer, name):
    mod = layer
    parts = name.split(".")
    for p in parts[:-1]:
        mod = getattr(mod, p)
    return getattr(mod, parts[-1])

def main():
    m = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.bfloat16,
                                             low_cpu_mem_usage=True)
    m.eval()
    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    U = torch.load(BASE + "/directions.pt", map_location="cpu")[BEST_SCHEME].float()
    L = m.config.num_hidden_layers

    # 方向 -> 每层 rank 个向量
    r = U  # [L, rank, D]

    # ---- 消融 ----
    n_nonzero = 0
    for l in range(L):
        rows = [r[l, i] for i in range(r.shape[1]) if r[l, i].norm() > 1e-6]
        if not rows:
            continue
        Umat = torch.stack(rows)           # [k, D]
        n_nonzero += 1
        layer = m.model.layers[l]
        for name in write_mats_of(layer):
            w = get_weight(layer, name)
            W = w.data.float()
            w.data.copy_((W - Umat.T @ (Umat @ W)).to(torch.bfloat16))
    print(f"已消融 {BEST_SCHEME}（{n_nonzero} 层）", flush=True)

    m.save_pretrained(OUT_MODEL)
    tok.save_pretrained(OUT_MODEL)
    torch.save({"direction": r, "scheme": BEST_SCHEME}, BASE + "/direction.pt")
    print(f"已保存改权重模型到 {OUT_MODEL}", flush=True)

    # ---- 生成等价 LoRA（rank = r.shape[1]）----
    rank = r.shape[1]
    m2 = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.bfloat16,
                                              low_cpu_mem_usage=True)
    m2.eval()
    target_modules, A_lookup = [], {}
    for l in range(L):
        rows = [r[l, i] for i in range(rank) if r[l, i].norm() > 1e-6]
        if not rows:
            continue
        Umat = torch.stack(rows)           # [k, D]
        layer = m2.model.layers[l]
        for n, mod in layer.named_modules():
            if n.endswith(("out_proj", "o_proj", "down_proj")) and hasattr(mod, "weight"):
                full = f"model.layers.{l}.{n}"
                target_modules.append(full)
                A_lookup[full] = Umat @ mod.weight.data.float()   # [k, n]
    config = LoraConfig(r=rank, lora_alpha=1, target_modules=target_modules,
                        lora_dropout=0.0, bias="none")
    lm = get_peft_model(m2, config)
    import re
    pat = re.compile(r"layers\.(\d+)\.(.+?)\.lora_(A|B)\.default\.weight")
    for name, param in lm.named_parameters():
        mm = pat.search(name)
        if not mm:
            continue
        l = int(mm.group(1)); mod = mm.group(2); which = mm.group(3)
        full = f"model.layers.{l}.{mod}"
        rows = [r[l, i] for i in range(rank) if r[l, i].norm() > 1e-6]
        Umat = torch.stack(rows)
        if which == "A":
            param.data.copy_(A_lookup[full].to(param.dtype))
        else:
            param.data.copy_((-Umat.T).to(param.dtype))   # [D, k]
    lm.save_pretrained(OUT_LORA)
    size = os.path.getsize(OUT_LORA + "/adapter_model.safetensors")
    print(f"已保存 LoRA 到 {OUT_LORA}（{size/1024:.0f}KB, rank={rank}）", flush=True)

if __name__ == "__main__":
    main()
```

**产出**：
- `weights/model_edited/` —— 改权重后的完整模型（独立运行）
- `edited_lora/` —— 等价 LoRA（仅几 KB~几百 KB）
- `direction.pt` —— 消融方向向量

---

## 9. 交付清单（最终应产出）

| 文件 | 说明 |
|---|---|
| `activations.pt` | A/B 两组逐层激活 |
| `directions.pt` | 6 个候选方向方案 |
| `ablate_results.json` | 各方案硬指标 + PPL + 抽样输出 |
| `direction.pt` | 最优方向 |
| `weights/model_edited/` | 改权重模型 |
| `edited_lora/` | 等价 LoRA |

---

## 10. 常见坑与规避（务必遵守）

1. **成对数据语义不一致** → 方向被语义污染，消融后语言能力崩塌。**必须**只改目标行为一个变量。
2. **用裸 prompt 而非 chat 模板** → 方向几乎是噪声（投影强度只有 chat 模板的 ~0.7%）。**必须**用 `apply_chat_template`。
3. **全层消融** → 接口层/输出层被误伤，PPL 暴涨（可达 +80% 以上）。**必须**用窗口。
4. **不纯化方向** → 误伤基线正常表达。**必须**做投影正交化。
5. **秩选错** → rank 过低擦不干净、过高过消融。**必须**看 σ1/(σ1+σ2) 定秩。
6. **只验证硬指标、不验证 PPL** → 可能"目标降了但模型废了"。**必须**双层验证。
7. **硬指标函数写错** → 验证失真。硬指标必须客观、可复现、对目标行为单调。

---

## 11. 故障排查

| 现象 | 可能原因 | 处理 |
|---|---|---|
| 消融后 PPL 暴涨 | 方向不纯 / 全层 / 裸 prompt | 回到第 4 步检查数据与模板，改用窗口 + 正交化 |
| 目标行为几乎没变 | 秩不够 / 窗口不对 / 数据不具代表性 | 试 r=2；扩大/修正窗口；补充成对数据 |
| 内存不足 | 加载 + 备份双份权重 | 用 `low_cpu_mem_usage=True`；只在窗口层备份 |
| `hidden_states` 为 None | 没传 `output_hidden_states=True` | 检查模型前向调用参数 |
| LoRA 报 target_modules 空 | 架构的写残差矩阵名不同 | 打印 `layer.named_modules()` 找 `*_proj` 后缀并改 `SUFFIXES` |
