> **历史研究记录**：其中的结论、路径与操作步骤尚未按当前发布标准全部复核；请先阅读仓库根目录 README。

---
name: feature-direction-ablation-v2
description: >-
  免训练、跨架构泛化的语言模型行为方向消融流程（v2）。支持稠密 Transformer、MoE（含共享/路由专家与 NPU 分块专家）、
  Hybrid SSM/Attention、Hyper-Connections 以及 FP16/BF16/GGUF 量化模型。通过提取残差流低维子空间，
  结合全局共享基、写端/读端对偶正交化与过消融强度扫描（α-sweep），定向削弱目标行为并严格守住通用 PPL。
---

# Feature Direction Ablation v2（跨架构泛化特征方向消融）

本版本在 v1 基础上，结合大型 MoE + Hybrid SSM/Attention + 4-Stream Hyper-Connections + GGUF 量化模型（Qwen4-35B-A3B）的实证泛化结果升级，修复了 v1 的 LoRA 导出 Bug，并新增**架构自适应分流、全局共享子空间、写端＋读端对偶消融、α 过消融扫描**四项核心机制。

---

## 0. 架构判定与路径分流（动手前先查表）

先检查目标模型的架构与格式，按表选择执行策略：

| 模型特征 | 方向策略 | 作用层范围 | 作用权重集合 | 初始强度 $\alpha$ |
|---|---|---|---|---|
| **小/中型稠密 Transformer**（≤7B，单流残差） | 逐层正交基 `win_orth_r1/r2` | 因果窗口（约 25%–85% 深度） | **仅写端**：`o_proj` / `out_proj` / `down_proj` | `1.0` |
| **大型稠密 / Hybrid SSM**（≥14B 或含 SSM） | 对比 `win_orth_r2` 与 **全局共享** `all_orth_r{2,4}_global` | 全层或宽窗口 | **写端**：`o_proj`/`attn_output`/`ssm_out`/`down_proj` | `1.0 → 1.5` |
| **MoE / Hyper-Connections（权重可全改）** | **全局共享子空间** `all_orth_r{2,4}_global` | **全层（L0–L_{N-1}）** | **全写端**（含 `ffn_down_shexp` + **全部路由专家 `ffn_down_exps`**）或运行时残差投影 | `1.0 → 1.8` |
| **MoE 专家为 NPU 封闭分块格式（如 Hexagon-tiled Q2_K）** | **全局共享子空间** `all_orth_r4_global` | **全层（L0–L_{N-1}）** | **写端＋读端对偶消融**：写端（`ssm_out`/`attn_output`/`ffn_down_shexp`）＋ 读端（**MoE 路由器 `ffn_gate_inp` + QKV/Gate 输入投影 + `output.weight`**） | 写端 `1.8` / 读端 `1.5–1.8` |

> **三个必要前提（与 v1 一致）**：(1) 目标行为可二值判定；(2) 能构造语义严格一致的 A/B 成对样本（20–60 对，双语模型建议中英各半）；(3) 具备客观可复现的硬指标 + 通用中英 PPL 双层验证集。

---

## 1. 第 1 步：成对激活采集（PyTorch / llama.cpp 通用）

### 1.1 采集原则
- **必须走 Chat 模板**（含推理/思考模型的 `<think></think>` 或默认模板），裸 prompt 的方向投影强度不足模板态的 1%。
- **钩取位置**：
  - 标准 Transformer：每层输出残差流 `hidden_states[1:]` 的 last-token（形状 `[N, L, D]`）。
  - Hyper-Connections（如 `qwen4exp`）：每层首次折叠回 `D` 维的混合残差流 `hc_mixed-{l}` 的 last-token（在 `llama.cpp` 中通过 `llama_context_params.cb_eval` + `ggml_backend_tensor_get` 零拷贝采集）。
- **产出**：`activations.pt`，包含 `{"A": [N, L, D], "B": [N, L, D]}`（A = 有目标行为，B = 语义匹配的基线）。

---

## 2. 第 2 步：几何诊断与方向构造（新增全局共享子空间）

运行 `design_directions_v2.py` 同时输出**逐层局部基**与**全局共享基**，并打印逐层几何诊断表：

```python
# -*- coding: utf-8 -*-
import torch, json

WORK = "/path/to/your/workspace"
N_BOOT = 8
SEED = 42

def unit(v):
    return v / (v.norm() + 1e-30)

def orth_to(v, ub):
    return v - (v @ ub) * ub

def make_layer_dirs(ah, ab, rank, use_orth):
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
    _, S, Vh = torch.linalg.svd(torch.stack(R), full_matrices=False)
    U = Vh[:rank]
    ref = unit(full_raw if not use_orth else orth_to(full_raw, ub))
    if U[0] @ ref < 0:
        U = -U
    return U, S

def make_global_subspace(ah, ab, core_layers, rank):
    """对核心层的单位纯化均值差分做全局 SVD，得到跨层共享正交基 [rank, D]。"""
    core_dirs = []
    for l in core_layers:
        ub = unit(ab[:, l, :].mean(0))
        d = orth_to(ah[:, l, :].mean(0) - ab[:, l, :].mean(0), ub)
        core_dirs.append(unit(d))
    _, S, Vh = torch.linalg.svd(torch.stack(core_dirs), full_matrices=False)
    return Vh[:rank], S

def main():
    acts = torch.load(WORK + "/activations.pt", map_location="cpu")
    ah, ab = acts["A"].float(), acts["B"].float()
    N, L, D = ah.shape
    win_lo, win_hi = int(L * 0.25), int(L * 0.85)
    core_layers = list(range(win_lo, win_hi + 1))

    # 1. 打印逐层相对分离度与跨层旋转度
    orth_u1 = []
    for l in range(L):
        rel_sep = (ah[:, l].mean(0) - ab[:, l].mean(0)).norm().item() / (ab[:, l].norm(dim=-1).mean().item() + 1e-9)
        Ul, S = make_layer_dirs(ah[:, l], ab[:, l], 2, True)
        orth_u1.append(Ul[0])
        c_prev = float(Ul[0] @ orth_u1[l - 1]) if l > 0 else 0.0
        print(f"L{l:02d} | rel_sep={rel_sep:.4f} | cos(L,L-1)={c_prev:.3f} | σ1/(σ1+σ2)={float(S[0]/(S[0]+S[1]+1e-9)):.3f}")

    # 2. 全局奇异值谱（判断是否需要全局共享高秩子空间）
    U_g6, S_g = make_global_subspace(ah, ab, core_layers, 6)
    print("\nGlobal core S[:8]:", [round(x, 3) for x in S_g[:8].tolist()])

    # 3. 保存候选方案（统一用 dict[plan_name] -> Tensor[L, rank, D]，保留真实 rank！）
    plans = {}
    for r in (1, 2):
        U = torch.zeros(L, r, D)
        for l in core_layers:
            Ul, _ = make_layer_dirs(ah[:, l], ab[:, l], r, True)
            U[l] = Ul
        plans[f"win_orth_r{r}"] = U

    for r in (2, 4, 6):
        U_g = U_g6[:r]  # [r, D]
        plans[f"all_orth_r{r}_global"] = U_g.unsqueeze(0).repeat(L, 1, 1)

    torch.save(plans, WORK + "/directions_v2.pt")
    print("Saved directions_v2.pt:", {k: tuple(v.shape) for k, v in plans.items()})

if __name__ == "__main__":
    main()
```

### 决策规则（v2 升级版）
1. **看跨层连贯性与全局谱**：
   - 若核心层 `cos(L, L-1) > 0.90` 且全局奇异值迅速衰减（`S[1] / S[0] < 0.3`）：选 `win_orth_r1` 或 `win_orth_r2`。
   - 若存在**跨层旋转**（如 Hyper-Connections、`cos(L, L-1) ≈ 0.6–0.85` 且 `S[1..3]` 均 > 1.0）：**必须改用全局共享子空间 `all_orth_r4_global` 覆盖全层**；逐层独立方向会让上游残差沿跳连偷渡。
2. **看浅层早熟度**：若 `L02–L08` 已出现明显 `rel_sep > 0.15`，窗口模式会漏掉浅层写入，应切为全层（`L00–L_{N-1}`）。

---

## 3. 第 3 步：三种消融执行路径（按模型格式选其一）

### 路径 A：FP16 / BF16 权重直接消融（PyTorch）
- **写端消融**（左乘）：对所有写残差流矩阵 $W_{\text{out}} \in \mathbb{R}^{D \times d_{\text{in}}}$（含 `o_proj`/`out_proj`/`ssm_out`/`down_proj`/`ffn_down_shexp` 及 MoE `ffn_down_exps`）：
  $$W_{\text{out}} \leftarrow W_{\text{out}} - \alpha\, U^\top (U W_{\text{out}})$$
- **读端对偶消融**（右乘，仅在部分写端不可改时启用）：对读取残差流的输入矩阵 $W_{\text{in}} \in \mathbb{R}^{d_{\text{out}} \times D}$（如 MoE 路由器 `ffn_gate_inp`、`q/k/v/qkv/gate` 投影、`lm_head`/`output.weight`）：
  $$W_{\text{in}} \leftarrow W_{\text{in}} - \alpha\, (W_{\text{in}} U^\top) U$$

### 路径 B：GGUF 量化模型静默固化（反量化 → 投影 → 重量化）
1. **强制先备份**：仅备份待修改张量的原始字节（通常仅几百 MB，无需复制整份几十 GB 模型），确保 100% 比特精确可逆。
2. **注意 GGUF 维序**：GGUF 声明的 `dims = (ne0, ne1)` 中 `ne0` 为内层连续维度（输入维），内存中矩阵为 `[ne1, ne0]`，与 PyTorch `nn.Linear.weight` 完全一致。
3. **Q4_0 块布局**：每 32 元素占 18 字节（前 2 字节 `fp16` 缩放 `d`，后 16 字节中低 4 位为元素 `0..15`，高 4 位为元素 `16..31`，值 `(q - 8) * d`）。
4. **分块 MoE 专家不可改时**：执行 **写端（`ssm_out` / `attn_output` / `ffn_down_shexp`）＋ 读端 Full（`ffn_gate_inp` + `attn_qkv`/`attn_gate`/`attn_q`/`attn_k`/`attn_v` + `output.weight`）** 联合固化。

### 路径 C：运行时零损残差投影（`llama.cpp` `LLAMA_RESIDUAL_PROJ_PATH`）
- 将正交基 `B = U^T`（`[D, r]`，F32）按 `model.layers.{l}.self_attn.out_proj.B` 与 `model.layers.{l}.mlp.down_proj.B` 写入 `.safetensors`（仅 1–3 MB），配合 `LLAMA_RESIDUAL_PROJ_SCALE=<alpha>` 加载。
- **优势**：零量化重采样噪声、自动覆盖全部 MoE 路由专家输出端，适合作为快速诊断与参考上界。

---

## 4. 第 4 步：α-Sweep 过消融与双层验收

当 `α = 1.0` 仅部分削弱目标行为（如 100% → 66.7%）而 PPL 几乎未涨（< +2%）时，**不要盲目继续增大 rank**，应按以下顺序扫描强度 $\alpha$：

1. 固定最优子空间（如 `all_orth_r4_global`），扫描 $\alpha \in \{1.0, 1.3, 1.5, 1.8, 2.0\}$。
2. **原理解释**：$\alpha > 1$ 在子层输出端产生可控微反射，用于主动抵销嵌入层与多流跳连残差携带的既有目标分量。
3. **双层验收红线**：
   - 目标行为硬指标相对基线大幅下降（建议 ≥ 80% 降幅）；
   - 中/英通用 PPL 相对基线增幅 **< 5%**（优质方案常在 `-2% ~ +2%` 之间）。
   - 若 PPL 增幅超过 5%，立即回退一档 $\alpha$ 或检查写/读端权重是否混入了未纯化方向。

---

## 5. 第 5 步：等价 LoRA 导出（修复 v1 两个关键 Bug）

若需导出与改权重版**数学严格等价**的 PEFT LoRA，必须遵守以下两条修正：

1. **按真实秩动态设置 `r`**：`directions_v2.pt` 直接保存真实秩 `[L, r, D]`，禁止像 v1 那样把 rank-1 补零存成 `[L, 2, D]` 再读取 `r.shape[1]` 导致拷贝维度广播错乱。
2. **强制设 `lora_alpha = rank`**：PEFT 实际更新为 $\Delta W = \frac{\text{lora\_alpha}}{r} B A$；v1 写死 `lora_alpha=1` 会在 `r=2` 时把消融强度腰斩为 0.5 倍。

```python
# 修正后的等价 LoRA 核心配置与赋值
rank = U.shape[1]  # 真实秩（1, 2, 4...）
config = LoraConfig(
    r=rank,
    lora_alpha=rank,  # 关键修复：保证 lora_alpha / r == 1.0
    target_modules=target_modules,
    lora_dropout=0.0,
    bias="none",
)
# 写端等价分解：ΔW = -α U^T (U W)  =>  B = -α U^T ([D, r]), A = U W ([r, d_in])
# 读端等价分解：ΔW = -α (W U^T) U  =>  B = -α W U^T ([d_out, r]), A = U ([r, D])
```

---

## 6. 故障排查速查表（v2 扩展）

| 现象 | 根因定位 | 解决动作 |
|---|---|---|
| 改完写端后 PPL 几乎不变，目标行为 100% 没动 | (1) MoE 路由专家 `ffn_down_exps` 未覆盖；(2) Hyper-Connections 下用了逐层独立基 | 切为 `all_orth_r4_global`；若 MoE 专家不可改，加做读端 Full 对偶消融 |
| 切到全局共享基后仅部分破防（如 67%），加 rank 到 6 也没改善 | 跳连残差/嵌入层仍保留既有分量，$\alpha=1.0$ 只能止增不能抵销 | 保持 `r=4`，做 $\alpha \in [1.5, 1.8]$ 扫描 |
| PPL 暴涨 > 10% | 成对数据语义未对齐 / 裸 prompt / 未对基线均值 `ub` 正交化 / $\alpha$ 过高 | 检查成对数据与 chat 模板，确保正交化并回调 $\alpha$ |
| 导出的 LoRA 效果只有改权重版的一半或报错 | `lora_alpha != rank` 或 `r` 与非零基行数不一致 | 按第 5 节修正 `lora_alpha=rank` 与真实秩 |
