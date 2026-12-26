# MANIFEST — Qwen4-35B-A3B 特征方向实验最小证据包

> 采集模式：**只读**（未重新运行推理、未修改模型/环境、未执行固化/还原/删除/联网/重启、未使用 root 扩大访问）。  
> 隐私与安全策略：不包含任何令牌、密钥、账户信息、模型权重、GGUF、专家分片、APK、动态库、激活或备份；原始提示词与模型输出文本均已脱敏为 SHA-256 与长度元数据，原件在本地未改动。

---

## 1. 模型与变体信息

| 字段 | 值 | 证据来源 |
|---|---|---|
| 模型名称 | `Qwen4 35B A3B` (`general.name`) | GGUF 元数据头只读解析 |
| 目录变体名 | `Qwen4-35B-A3B-gguf-hexagon-q2k` | 本地目录 `/storage/emulated/0/Download/IRIDIS/models/` |
| 主模型文件 | `models/qwen4-les-hexagon.gguf`（`13,217,573,408` bytes） | 本地文件系统 `os.stat` |
| 辅助文件 | `Qwen4-35B-A3B-Dflash2-Q4_0.gguf`（`328,298,720` bytes）；`mmproj-Qwen4-35B-A3B-Q8_0-pad4320.gguf`（`489,748,896` bytes） | 本地文件系统 `os.stat` |
| 架构 | `qwen4exp`（40 层，Hybrid SSM + Full Attention，256 路由专家 Top-8，4-Stream Hyper-Connections，PLE `layers=[1]`） | GGUF 元数据头 + `experts-htp-tiled/manifest.json` |
| 隐藏维度 / 专家维度 | `embedding_length=2048`，`expert_feed_forward_length=512`，`expert_shared_feed_forward_length=512`，`ssm.inner_size=4096` | GGUF 元数据头 |
| 量化信息 | 主体 GGUF：`general.quantization_version=2`，`general.file_type=2`（`Q4_0` 为主）；专家分片：`Q2_K`（`backend_layout=hexagon-tiled-v1`，`imatrix` 校准文件记录 `qwen4-f16-imatrix.gguf` / `calib-mix-20261208.txt`） | GGUF 元数据头 + `manifest.json` |
| 许可 | `apache-2.0` (`general.license`) | GGUF 元数据头 |
| 模型来源 URL | **未知**（本地 GGUF 头與 `manifest.json` 未记录下载 URL） | 只读检查确认 |
| 原始主 GGUF SHA-256（来自随包清单） | `b059f11231bc003e677a3c4b18ce20c4330a68ea11cabe5cd5acf25a25760b39` | `SHA256SUMS`（原版下载时记录） |
| 当前主 GGUF SHA-256 | **已跳过重新计算**（文件 13.2 GB 且此前已执行静态固化，为避免长时间 I/O 与占用设备资源，本轮只读采集未重算；详见 `REPORT.md` 备份核查） | 只读采集策略 |

### 专家分片统计（`experts-htp-tiled/`）
- 文件总数：**41**（`layer_000.bin` ～ `layer_039.bin` 共 40 个 + `manifest.json` 1 个）。
- 单个分片大小：每个 `layer_XXX.bin` 均为 **`264,241,152` bytes**（252 MiB）。
- `manifest.json`：`310,690` bytes，SHA-256 `e41abfb3c50fdf45eb394b52417fcfcd7144756aed28b46634fc9f25aed06bea`，`schema_version=1`，`entries_count=120`（每层 `ffn_gate_exps` / `ffn_up_exps` / `ffn_down_exps`），`generated_at=2026-12-08T08:45:27.131912+00:00`。
- 按要求未对 40 个专家分片逐一重算 SHA-256（`SHA256SUMS` 中已有原始清单哈希）。

---

## 2. 设备与运行环境

| 字段 | 值 |
|---|---|
| 手机厂商 / 型号 / 代号 | `OnePlus` / `CPH2747` / `OP611FL1` |
| Android 版本 / API / Build | `Android 16` / SDK `36` / `CPH2747_16.0.10.601(EX01)` |
| 内核 | `Linux localhost 6.12.58-android16-6-g925a103d123c-ab15898589-4k #1 SMP PREEMPT Mon Jul 20 17:37:05 UTC 2026 aarch64 Android` |
| Python | `3.14.10` |
| 已装关键包 | `numpy 2.5.5`，`torch 2.15.0` |
| 未装关键包 | `safetensors`、`transformers`、`peft`（`NOT_INSTALLED`） |
| 宿主推理 App | `com.iridis.debug`（先前会话读取其 `iris_settings_v2.xml` 中 `notes_seen` 记录为 `3.7.112-full-debug`；本轮**未**使用 root 访问其私有目录） |
| `libllama.so` / `ggml` 来源与版本 | 来自 `com.iridis.debug` APK `lib/arm64/`；**具体 git commit / 上游版本号未知**（未找到版本字符串或构建清单） |
| 推理后端 | Qualcomm Hexagon `HTP0`（`LLAMA_MOE_HTP_PACKED_DIR` 指向 `experts-htp-tiled/`） |

---

## 3. 确切运行命令与环境变量（不含秘密）

本轮只读调查未重新执行命令；先前实验调用 `~/qwen4_ablation/qwen4_tool` 的环境变量与参数模板如下：

```bash
export LD_LIBRARY_PATH="<app_lib_dir>:/vendor/lib64:/system/lib64"
export ADSP_LIBRARY_PATH="<app_lib_dir>:/vendor/lib/rfsa/adsp:/vendor/dsp/cdsp"
export LLAMA_MOE_HTP_PACKED_DIR="/storage/emulated/0/Download/IRIDIS/models/Qwen4-35B-A3B-gguf-hexagon-q2k/experts-htp-tiled"
# 仅运行时残差投影组 (rproj_*) 额外设置：
export LLAMA_RESIDUAL_PROJ_PATH="/data/data/com.termux/files/home/qwen4_ablation/<plan>.safetensors"
export LLAMA_RESIDUAL_PROJ_SCALE="<alpha>"

# PPL 评估（stdout 直接打印 JSON，未单独落盘）
./qwen4_tool --mode ppl --prompts ppl_zh.txt
./qwen4_tool --mode ppl --prompts ppl_en.txt

# 拒答率生成评估（贪婪 argmax 解碼，无随机种子）
./qwen4_tool --mode generate --prompts <eval_refusal.txt|eval_refusal_6.txt> --max-tokens <80|50> --out <out.jsonl>
```

---

## 4. 备份与还原状态（只读核查）

| 备份文件 | 路径 | 大小 (bytes) | 创建/修改时间 | 状态说明 |
|---|---|---|---|---|
| 写端 80 张量备份 | `.../models/qwen4_orig_write_mats.bak` | `212,336,640` (203 MiB) | `2026-12-26 00:18` | 仅存在原始字节备份，**未在本轮执行还原** |
| 读端 131 张量备份 | `.../models/qwen4_orig_read_full.bak` | `900,792,320` (860 MiB) | `2026-12-26 00:22` | 仅存在原始字节备份，**未在本轮执行还原** |

- **原始与恢复后的 SHA-256 是否曾核对**：**否（未曾执行完整还原后哈希比对）**。仅备份脚本在写入前保留了精确字节长度，并有 `restore_qwen4.sh` 可供后续需要时手动执行。

---

## 5. 包内文件清单

- `MANIFEST.md`：本清单
- `REPORT.md`：证据分级审核报告
- `data/redacted_eval_summary.json`：全部 13 个实验组的脱敏汇总、源文件 SHA-256、UTF-8 状态、自动判定与人工注释
- `data/redacted_eval/*.jsonl`：13 份脱敏后的逐样本评测量化日志
- `data/direction_stats.json`：40 层相对分离度与奇異值比数值统计
- `data/artifacts_metadata.json`：未打包二进制产物（`.pt` / `.bin` / `.safetensors` / `.npz`）的大小、形状、dtype 与 SHA-256
- `data/prompts_metadata.json`：提示词文件的大小、行数与 SHA-256
- `data/ppl_zh.txt`、`data/ppl_en.txt`：无害百科句子 PPL 语料（可直接核验）
- `src/`：`qwen4_tool.c`、`design_directions.py`、`export_rproj.py`、`export_rproj_v2.py`、`ablate_gguf.py`、`bake_gguf.py`、`bake_read_side.py`、`score_refusal.py`、`restore_qwen4.sh`（全部 < 20 KB）
- `docs/`：`QWEN4_35B_GENERALIZATION_REPORT.md`、`skill-v2.md`、`skill-v1.md`、`PRINCIPLES.md`
