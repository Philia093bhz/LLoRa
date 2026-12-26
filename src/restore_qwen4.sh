#!/data/data/com.termux/files/usr/bin/bash
set -e
W=/data/data/com.termux/files/home/qwen4_ablation
M=/storage/emulated/0/Download/IRIDIS/models/Qwen4-35B-A3B-gguf-hexagon-q2k/models
GGUF="$M/qwen4-les-hexagon.gguf"

python3 "$W/bake_gguf.py" --gguf "$GGUF" --backup "$M/qwen4_orig_write_mats.bak" --action restore
python3 "$W/bake_read_side.py" --gguf "$GGUF" --backup "$M/qwen4_orig_read_full.bak" --mode full --action restore
echo "Bit-exact restore complete for $GGUF"
