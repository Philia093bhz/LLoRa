# LLoRa · Release assets

- **feature-direction-ablation-v2.zip** 含一个带 SKILL.md 的目录。解压后可将该文件连同仓库交给 Codex 阅读。它提供工作流程，不包含执行环境。
- **all_orth_r4_global.safetensors** 是 Qwen4 35B A3B 实验中使用的共享投影基。80 个 F32 张量均为 2048 × 4，只有 B 键。文件不含标准 LoRA 的 A/B 权重对、完整模型或静态编辑后的权重差。使用前须确认推理端支持该投影格式。
- **SHA256SUMS** 用于核对以上两份附件。模型衍生文件的分发许可待核实。

The Skill archive contains workflow instructions. The tensor file contains a shared rank-4 basis for a compatible projection runtime. It is neither a PEFT LoRA adapter nor a checkpoint.
