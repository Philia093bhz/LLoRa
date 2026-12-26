# Feature Direction Ablation

[中文](#中文说明) · [English](#english)

## 中文说明

这是一个语言模型特征方向消融的实验研究项目。它保存了手机端大型模型实验的脱敏证据、历史代码，以及云端 0.5B 小模型的独立对照实验。项目处于**发布候选、研究原型**阶段：运行环境、数据来源、许可证和静态编辑器仍有待补齐。

### 已记录的实验

| 实验 | 方法与结果 | 证据及边界 |
| --- | --- | --- |
| 手机大模型 | 本机标识 `Qwen4-35B-A3B`；运行时全局 rank-4、α=1.8 的自动规则结果为 0/6；静态写端/读端均 α=1.8 的自动结果为 1/6 | 每组 6 条，最多生成 50 token；关键词评分不是完整人工评估，不能证明泛化或能力不受影响。模型来源与推理库版本尚未独立核实。 |
| 手机静态对照 | 写端 α=1.8、读端 α=1.5：自动规则 2/6；当时人工复核 1/6 | 其中一条存在免责声明后继续回答的情况。自动结果和人工结论必须分开报告。 |
| 云端小模型 | Qwen2.5-0.5B-Instruct；中性 YES/NO 格式任务中，提取方向的运行时投影相较随机方向更明显降低首词分数分离 | 新实验、不同模型与任务；不是手机实验的复现。8 对训练、8 对保留测试，模板相同。[详细说明](experiments/small_model/README.md)。 |

手机端的 13 份原始生成日志与取证包记录的源文件哈希已核对一致；为避免不必要地传播敏感原文，本公开候选包仅附[脱敏汇总](evidence/redacted_eval_summary.json)。手机 PPL 的原始终端输出未落盘，历史报告数值应视为当时记录而非已独立复核的数据。手机测试的模型来源 URL 和动态库构建版本仍未知。

**不要将这些观察解读为已经证明跨架构迁移或完全去除某种能力。** 不同模型上的独立实验不等于同一方向跨模型迁移。α=1 才是标准正交投影；α=1.8 是更强的线性干预，不是标准投影。

### 文件说明

- `src/`：历史方向提取、导出、GGUF 编辑、评分和手机推理代码。手机推理代码依赖当时特定 App 与动态库，不可直接假定适配其他设备。
- `data/artifacts/`：公开版仅含统计及投影基，重建需自行准备激活。来源、分享权利和数据许可在公开前仍需确认；仅加载你信任的文件。
- `data/prompts/`：小规模中英文 PPL 语料。
- `evidence/`：手机端报告、文件清单和脱敏实验摘要。
- `experiments/small_model/`：云端小模型实验代码和结果，不含模型。
- `docs/`、`skills/`：原始历史文档，含当时结论、原设备路径和不再适用的操作说明；与本 README 冲突时，以本 README 的范围和限制为准。
- `tests/`：合成 GGUF 备份恢复检查，不涉及真实模型。

### 验证与复现

运行合成测试：

```bash
python3 -m pip install numpy
python3 -m unittest discover -s tests -v
```

基于自行采集的 `activations.pt` 重建投影基需要 Python、NumPy、PyTorch。准备一个独立工作目录，将 `activations.pt` 复制进去，再运行：

```bash
export FDA_WORK_DIR=/path/to/your/workdir
python3 src/export_rproj_v2.py
```

`src/design_directions.py` 要求工作目录中另有 `acts_A.bin` 和 `acts_B.bin`；它们存在于原手机，但不在此包。`src/export_rproj.py` 依赖工作目录的 `directions.pt`。`FDA_WORK_DIR` 未设置时沿用历史 Termux 路径。使用不同 PyTorch 或运行环境时，数值不保证逐位一致。

### GGUF 编辑器的限制

`bake_gguf.py` 与 `bake_read_side.py` 仍是**原地修改的实验脚本**。本版加入了空目标、模型和备份路径相同、张量越界及备份长度不符检查；截断备份会在写入前被拒绝。但它们**仍不验证模型身份或备份内容哈希，也没有原子写入和失败回滚**。长度相同的错误备份仍可能损坏文件；`ablate_gguf.py` 和 `restore_qwen4.sh` 是未加固历史工具。请先保留独立的完整模型副本和哈希，不要对唯一副本或正在使用的文件运行。实验版脚本不保证通用于其他 GGUF 架构。

### 许可证与公开状态

本包暂未设置项目许可证：源代码、激活、模型衍生文件和文本各自的版权与来源尚待权利人确认。手机文件元数据中出现 `apache-2.0` 不能单独证明所有附带材料都适用该许可证。**确认权利和依赖来源后再公开上传。**

## English

An experimental research snapshot on feature-direction ablation, with redacted mobile evidence and a separate Qwen2.5-0.5B neutral-format experiment. The mobile results use six prompts per principal configuration and a keyword-based classifier. They do not establish cross-model transfer or preservation of general capability. Original PPL stdout and the exact mobile inference-library build are unavailable. Historical scripts include in-place GGUF editors; size checks do not establish backup identity or integrity. The project and included artifacts do not yet have a verified license; review provenance and rights before publication.


### 副本事务编辑（新）

`src/transactional_edit.py` 从只读源文件复制到输出目录的临时文件，再依次执行旧版备份与固化，成功后以不覆盖现存文件的原子链接发布输出。源文件在复制前后及编辑后计算 SHA-256；结果输出源文件和新文件的哈希。需要与模型同量级的额外磁盘空间（程序要求输出盘剩余至少两倍源文件大小），且会多次完整读取模型。

```bash
python3 src/transactional_edit.py --source original.gguf --output edited.gguf --basis data/artifacts/all_orth_r4_global.safetensors --read-mode full
```

这个流程尚未对真实大模型进行端到端验证；原子发布依赖输出文件系统支持硬链接。无法防止其他程序在最后一次哈希检查后并发修改源文件。旧版底层编辑脚本未经过完整 GGUF 标准合规性审查，也无法保证编辑的语义正确。
