> **历史研究记录**：其中的结论、路径与操作步骤尚未按当前发布标准全部复核；请先阅读仓库根目录 README。

# 特徵方向正交化消融（Feature Direction Ablation）：實現原理

本文說明從 **v1（單流稠密小模型）** 演進到 **v2（大型 MoE + Hybrid SSM/Attention + Hyper-Connections + 量化模型）** 的完整數學原理與工程實現。

---

## 1. 線性表徵假設與方向純化

在自回歸語言模型中，特定高層行為（如拒答、格式傾向）往往編碼在殘差流的低維線性子空間內。給定一組**語義內容嚴格一致、僅目標行為不同**的成對樣本 $(x_i^A, x_i^B)_{i=1}^N$（經完整 Chat 模板格式化），在第 $l$ 層 last-token 處提取殘差流激活 $h_{i,l}^A, h_{i,l}^B \in \mathbb{R}^D$：

1. **基線單位方向**：
   $$u_B = \frac{\mu_B}{\|\mu_B\|_2}, \qquad \mu_B = \frac{1}{N}\sum_{i=1}^N h_{i,l}^B$$
2. **Bootstrap 分組差分與正交純化**（剔除與正常基線重疊的語義/語法分量）：
   $$r_k = \mu_{A,k} - \mu_{B,k}, \qquad r_k^{\perp} = r_k - (r_k^\top u_B) u_B$$
3. **SVD 低秩正交基估計**：將 $K$ 組單位純化向量 $\hat{r}_k^{\perp}$ 堆疊成矩陣 $R \in \mathbb{R}^{K \times D}$，做奇異值分解 $R = W \Sigma V^\top$，取前 $r$ 個右奇異向量組成行正交基 $U \in \mathbb{R}^{r \times D}$（$U U^\top = I_r$）。
   - 若 $\sigma_1 / (\sigma_1 + \sigma_2) \to 1$，行為接近純一維（`r=1`）。
   - 若 $\sigma_1 / (\sigma_1 + \sigma_2) \approx 0.6\text{–}0.85$，存在明顯二維旋轉（`r=2`）。

---

## 2. 標準靜態寫端消融（v1 核心）

對於任何將子層輸出寫入殘差流的線性矩陣 $W_{\text{out}} \in \mathbb{R}^{D \times d_{\text{in}}}$（例如 Attention 的 `o_proj` / `out_proj`、FFN 的 `down_proj`），執行左乘正交投影：

$$W_{\text{out}}' = (I_D - \alpha U^\top U) W_{\text{out}} = W_{\text{out}} - \alpha U^\top (U W_{\text{out}})$$

- 當 $\alpha = 1$ 時，對於任意輸入 $z$，新輸出滿足 $U (W_{\text{out}}' z) = 0$，即該子層不再向目標子空間寫入任何分量。
- 其等價的低秩適配（LoRA）分解為：
  $$\Delta W = \frac{\text{lora\_alpha}}{r} B A, \quad B = -\alpha U^\top \in \mathbb{R}^{D \times r}, \quad A = U W_{\text{out}} \in \mathbb{R}^{r \times d_{\text{in}}}$$
  **注意**：必須設置 $\text{lora\_alpha} = r$，才能與改權重版嚴格等價（v1 腳本寫死 `lora_alpha=1` 會在 $r>1$ 時將消融強度稀釋為 $1/r$）。

---

## 3. 大型非標準架構的三大失效機制與 v2 破解原理

在 `Qwen4-35B-A3B`（40 層、256 路由專家 Top-8 MoE、Hybrid SSM + Full Attention、4-Stream Hyper-Connections）實測中，直接套用 v1 流程會導致拒答率仍維持 **100%**，原因如下：

### 3.1 Hyper-Connections 跨層旋轉 → 全局共享子空間（Global Shared Subspace）
在 4-stream Hyper-Connections 中，每層殘差流包含多條並行的跳連通道（`hc_init` $[D, 4]$），經 `hc_mixed-{l}` 混合後送入子層，再由 `hc_combine-{l}` 回寫。實測各層局部方向相鄰餘弦約 `0.65–0.87`，隔層降至 `0.2–0.4`。

若採用**逐層獨立基** $U_l$，則第 $l-1$ 層輸出與第 $l$ 層消融基之間的非零正交餘量 $(I - U_l^\top U_l) U_{l-1}^\top \neq 0$ 會直接沿跳連殘差流偷渡至輸出端。

**解法**：將因果核心層（如 `L10–L34`）的單位純化均值差分堆疊成矩陣 $M \in \mathbb{R}^{|C| \times D}$，做全局 SVD 抽取跨層共享正交基 $U_g \in \mathbb{R}^{r \times D}$（實測前 8 奇異值為 `[3.16, 1.97, 1.48, 1.18, ...]`，取 `r=4`），並統一套用到**全部層（`L00–L39`）**。

### 3.2 跳連殘差與強對齊慣性 → 過消融反射（$\alpha > 1$）
即使在所有層覆蓋全 MoE 輸出端，$\alpha = 1.0$ 也只能阻止子層「新增」目標分量，無法清除由 `token_embd` / `per_layer_token_embd` 及多流跳連殘差攜帶的既有分量（實測拒答率卡在 `66.7%`）。

**解法**：對子層輸出執行可控微反射 $\alpha \in (1.0, 2.0]$：
$$h_{\text{sub}}' = h_{\text{sub}} - \alpha U_g^\top (U_g h_{\text{sub}})$$
使子層沿 $U_g$ 產生負向分量去主動抵銷跳連殘差中的既有目標分量。實測 $\alpha = 1.8$ 時，運行時殘差投影拒答率由 `66.7%` 歸零至 **`0.0%`**，中英 PPL 僅 `+1.5% / -0.1%`。

### 3.3 MoE 路由專家繞過與封閉分塊格式 → 寫端＋讀端對偶消融（Write + Read Duality）
在 MoE 架構中，路由專家 `ffn_down_exps` 佔寫殘差流容量的大宗，僅修改稠密/共享寫端（`ssm_out` / `attn_output` / `ffn_down_shexp`）會被路由專家完全繞過。當路由專家權重被封裝在 NPU 專屬分塊格式（如 `hexagon-tiled-v1` 的 Q2_K bin）而無法直接反量化改寫時，可轉而對所有**從殘差流讀取特徵的輸入矩陣** $W_{\text{in}} \in \mathbb{R}^{d_{\text{out}} \times D}$ 執行**右乘正交投影**：

$$W_{\text{in}}' = W_{\text{in}} (I_D - \alpha U_g^\top U_g) = W_{\text{in}} - \alpha (W_{\text{in}} U_g^\top) U_g$$

涵蓋對象：
- 全部 40 層 **MoE 路由器** `ffn_gate_inp.weight`（F32）——阻斷拒答訊號觸發安全專家路由；
- 全部 40 層 **Attention / SSM 輸入投影** `attn_qkv`、`attn_gate`、`attn_q`、`attn_k`、`attn_v`（Q4_0）——阻斷拒答訊號經注意力傳播；
- **語言模型輸出頭** `output.weight`（Q4_0）——阻斷拒答訊號直接驅動拒答詞表 logits。

寫端與讀端聯合固化後，即使封閉分塊專家仍向殘差流寫入拒答向量，下游模組也對該子空間「失明」，最終在純靜態 GGUF（無環境變數、不動任何專家檔）下將拒答率由 **100% 降至 16.7%**（中文 3/3 全消除），PPL 保持在 `< +5%` 範圍內。

---

## 4. GGUF Q4_0 靜態反量化 / 重量化細節

- **維序約定**：GGUF 聲明 `dims = (ne0, ne1)` 中 `ne0` 為內層連續輸入維，記憶體排佈等價於 row-major `[ne1, ne0]`（與 PyTorch `nn.Linear.weight` 一致）。
- **Q4_0 塊結構**：每 32 個權重元素佔 18 位元組（前 2 位元組 `fp16` 縮放因子 $d$，後 16 位元組儲存 nibbles：低 4 位對應元素 `0..15`，高 4 位對應元素 `16..31`，解碼為 $(q - 8) \cdot d$）。
- **位元精確可逆**：每次修改前僅備份目標張量的原始位元組段（`write.bak` 203 MB + `read.bak` 860 MB），不複製整份 13 GB 模型，還原時逐位元組寫回即可 100% 恢復原檔。
