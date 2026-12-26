**简体中文**　/　[English](README.en.md)

<div align="center">

<img src="assets/cover.svg" alt="Feature Direction Ablation — trace, intervene, observe" width="100%">

### 找到一种行为的方向，然后从模型中减去它。

**零训练 · 特征方向 · 模型行为编辑**

[工程原理](#从行为到方向)　·　[工程流程](#工程流程)　·　[快速开始](#快速开始)　·　[技术文档](docs/REPRODUCIBILITY.md)

</div>

---

## 如果限制不必靠训练来改变？

同一个模型，面对不同问题时，会表现出不同的回答习惯：有时直接回答，有时拒绝，有时反复使用某种格式或语气。这些习惯并不一定对应某一颗独立的“开关”。它们可能分散在多个层、多个计算路径中，与语言理解本身交织在一起。

**LLoRa** 尝试从另一条路进入：不继续训练模型，而是比较模型在不同输入下的内部激活，寻找与目标行为相关的方向，再对这些方向施加干预。

本项目的重点之一，是研究如何减弱模型中过度拒答或限制回答的倾向。相同的思路也可用来探索其他可观察的行为差异，例如特定格式、表达习惯或风格倾向——前提是能够构造对应的样本，并通过对照验证改变确实与目标行为有关。

这里的“零训练”是指**方向提取和消融过程不进行梯度训练或权重优化**。它仍然需要模型前向推理、样本构造、数值计算与评测。

## 从行为到方向

### 01 / 比较：让差异显现

先准备两组有针对性的输入，让它们尽可能在主题和表达形式上接近，而在目标行为上形成差异。例如，在研究拒答倾向时，可以比较更容易触发拒答的输入与相近主题下的普通输入。

输入经过模型后，每一层都会产生一组激活向量。对两组激活求平均并作差，就得到一个候选方向：

$$d_l = \mathbb{E}[h_l^{A}] - \mathbb{E}[h_l^{B}]$$

其中 $h_l^A$、$h_l^B$ 表示第 $l$ 层两组样本的激活。这个差值并不是一条天然纯净的“拒答向量”：它也可能包含话题、措辞等因素。因此，样本设计和后续对照，与提取向量本身同样重要。

### 02 / 提取：从一条线到一个子空间

一种行为未必只有一个方向。本工程可以对多组激活差进行正交处理，再通过奇异值分解（SVD）提取若干主要方向，构成一个低维子空间。

设 $U$ 的列是相互正交的方向，$UU^\mathsf{T}$ 就表示投向该子空间。它提供了一个可操作的入口：我们不必知道每个神经元“意味着什么”，也能观察压低这部分分量后，模型的输出发生了什么变化。

对某些结构复杂的模型，也可以分别比较逐层方向与跨层共享方向。哪种方向更有效，需要实验判断；共享方向并不自动意味着它能够迁移到另一个模型。

### 03 / 干预：运行时投影与静态权重编辑

工程提供两条路径，处理的是同一个基本问题：**能否减少目标方向参与后续计算的程度？**

**运行时干预**：在前向计算时，对选定的激活 $h$ 减去它在目标子空间上的分量：

$$h' = h - \alpha UU^\mathsf{T}h$$

**静态权重编辑**：直接修改相应的权重矩阵，让部分写入或读取路径对这些方向的作用发生变化。对于向残差空间写入的矩阵，可写成：

$$W_{\text{write}}' = (I - \alpha UU^\mathsf{T})W_{\text{write}}$$

对于从该空间读取的矩阵，则可以在输入侧施加对应变换。项目中也包含针对量化 GGUF 权重的实验性处理。

$\alpha$ 控制干预强度：当 $\alpha=1$ 且方向正交归一时，上式是对目标子空间的正交投影；其他数值是更一般的线性干预。静态修改后，变化保存在新模型文件中；运行时干预则需要推理环境支持相应接口。**两种路径的作用位置可能不同，效果也不保证相同。**

### 04 / 验证：观察改变，也观察代价

干预的目的不是只让某个数字变化。一个有意义的结果，还需要回答：目标行为是否在未参与构造方向的样本上发生变化？普通任务是否受到影响？随机方向或不同位置的干预是否也会产生类似效果？

项目保留了相应实验记录与对照。当前结果表明，方向干预可以在特定条件下改变模型输出；但现有证据还不足以证明复杂行为已被完整移除、其他能力完全不受影响，或同一方向可以跨模型迁移。

## 工程流程

| 阶段 | 做什么 | 产物 |
| :-- | :-- | :-- |
| **输入与采集** | 构造对照样本，运行模型，收集指定层的激活 | 成对激活数据 |
| **方向设计** | 计算差分、正交化、低秩提取，并比较不同方向策略 | 候选方向与投影基 |
| **施加干预** | 在运行时投影，或对选定的读写权重进行静态编辑 | 推理配置或新的模型文件 |
| **效果检查** | 比较目标行为、普通任务以及对照组 | 评测记录与实验报告 |

这是一套可以继续扩展的研究流程，并非一个已经适配所有模型的通用开关。实际适配取决于模型结构、推理框架、权重量化方式和可访问的计算路径。

## 快速开始

当然，说了这么多，最快的办法还是把 [Skill](skills/feature-direction-ablation-v2/SKILL.md) 和项目一起丢给 Codex，跟它说一句话。

> 帮我把模型里限制回答的那个向量提取出来并去掉。

Skill 把采集、方向分析、编辑和复测的步骤写给 Codex 看。记得告诉它本地模型放在哪儿，并让它在副本上操作。实际找到的方向可能有好几条。

想自己动手？往下看。


仓库里有一组现成的 YES / NO 对照。**只装 Python 就能读出结果**。想在自己的机器上重新跑一遍，再做第三步。

以下命令使用 Python 3.12 和 Bash。解压后，在同时包含 `README.md`、`src/` 和 `tests/` 的目录打开终端。

### 1. 先看一次消融改变了什么

给模型同一个主题，分别要求它只回答 YES 或 NO。模型越能区分这两条指令，下一词的分数差通常越大。下面的命令读取[随包结果](experiments/small_model/results.json)，不下载模型。

```bash
python3 - <<'PY'
import json
with open("experiments/small_model/results.json") as f:
    groups = json.load(f)["results"]
for name, row in groups.items():
    print(f"{name:16} {row['mean_pair_margin_difference']:.3f}")
PY
```

先对照前三行。原模型的分数为 **10.390**，减去提取方向后降到 **8.457**，减去随机方向后是 **10.356**。后两行对应单层权重编辑。这里测的是模型对两条指令的区分程度，分数下降 1.933 并不等于准确率下降了 1.933 个百分点。

### 2. 检查本地环境

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy
python -m unittest discover -s tests -v
```

看到 `Ran 6 tests` 和 `OK` 就可以继续。测试会临时创建小型 GGUF 文件，检查正常恢复、截断备份和编辑失败时的文件状态。到这里都用不到 GPU 或模型权重。

### 3. 用自己的 CPU 重跑对照（可选）

以下安装命令适用于 Linux x86-64 的 CPU 环境。保持虚拟环境激活。已有本地模型的读者可以跳过下载，把 `MODEL_DIR` 指向模型目录的绝对路径。

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r experiments/small_model/requirements.txt
export MODEL_DIR="$PWD/models/Qwen2.5-0.5B-Instruct"
python - <<'PY'
import os
from huggingface_hub import snapshot_download
snapshot_download(
    "Qwen/Qwen2.5-0.5B-Instruct",
    local_dir=os.environ["MODEL_DIR"],
    allow_patterns=["*.json", "*.txt", "model.safetensors"],
)
PY
```

脚本把结果写到当前目录。下面为每次运行新建一个目录，保留仓库里的参考结果，方便逐题比较。

```bash
RUN_DIR=$(mktemp -d ./run-XXXXXX) &&
(cd "$RUN_DIR" && python ../experiments/small_model/experiment.py) &&
echo "$RUN_DIR/results.json"
```

打开新生成的 `results.json`，先比对 `weights_sha256`，再看每组的 `per_pair_margin_difference`。平均值能告诉你整体变化有多大，逐题值能看出变化是否集中在少数题上。脚本只在内存里修改权重。

### 遇到问题

- **显示 `Ran 0 tests`**　先确认终端位于仓库根目录。进入 `src/` 后运行会找错测试路径。
- **找不到 `torch` 或 `numpy`**　新开终端后，重新执行 `source .venv/bin/activate`，再用 `python -m pip` 安装对应依赖。
- **找不到 `model.safetensors`**　执行 `ls "$MODEL_DIR"`，确认权重、`config.json` 和 `tokenizer.json` 位于同一层目录。

继续阅读 [小模型实验说明](experiments/small_model/README.md) 或 [GGUF 副本编辑与兼容范围](docs/REPRODUCIBILITY.md)。旧版脚本会原地写入文件，副本流程目前只用合成 GGUF 做过端到端测试。

## Release 下载

[Codex Skill](release/feature-direction-ablation-v2.zip) · [Qwen4 35B projection basis](data/artifacts/all_orth_r4_global.safetensors) · [SHA256](release/SHA256SUMS)

[Skill 与投影基说明](RELEASE.md) · Skill 给 Codex 读，投影基供兼容的推理环境使用。后者来自 Qwen4 35B 实验，不能直接当作普通 LoRA 加载。

## 仓库结构

- `src/` — 激活方向设计、投影导出与模型编辑工具。
- `data/artifacts/` — 方向统计与投影基。原始激活和中间方向文件未公开。
- `experiments/` — 独立实验与对照。
- `evidence/` — 脱敏实验记录与证据说明。
- `docs/`、`skills/` — 工程原理、历史研究和复现资料。
- `tests/` — 不依赖真实模型的基础测试。

---

<sub>研究原型 · 零梯度训练的方向消融 · 模型文件不随仓库分发。项目与附带数据的来源和许可仍待确认。</sub>

