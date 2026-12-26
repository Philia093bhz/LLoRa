[简体中文](README.md)　/　**English**

![Feature Direction Ablation](assets/cover.svg)

# LLoRa · Feature Direction Ablation

Can you change when a model refuses to answer without another round of training?

A model may answer one question directly and decline a closely related one. This project looks at the difference between those two moments inside the network. We collect activations, find directions that recur across examples, and test what changes when we subtract them. The same experiment can probe formatting preferences and tone.

**Training-free** means no backpropagation or optimizer updates. Collecting examples, running forward passes and testing the edits still take compute.

## How it works

### Compare activations

Match pairs of prompts as closely as possible in topic and wording. At a given layer, subtract one group's mean activation from the other's.

**d = mean(hᴬ) − mean(hᴮ)**

This gives a candidate direction. A topic or phrasing difference can also show up in that vector.

### Find a subspace

One direction may capture only part of the difference. Singular value decomposition gives us a small set of orthonormal directions from several contrasts. Stack them as columns of U. We can estimate a separate basis at each layer or test a shared basis across layers of one model.

### Intervene

At runtime, change the activation with **h′ = h − αUUᵀh**. At α = 1 this removes the component along the selected directions. Higher values reverse that component to varying degrees.

For a static edit, a matrix that writes to the residual stream becomes **W′ = (I − αUUᵀ)W**. A matrix reading from the stream can instead receive the transform on its input side. Other paths can still carry information, so the two approaches may have different effects.

### Check the result

Compare held-out prompts against the original model and a random direction. Check ordinary tasks too. A change on the examples tested does not establish complete removal or transfer to another model.

## Quick start

Give Codex the repository and the [Skill](skills/feature-direction-ablation-v2/SKILL.md), point it to your local model, and ask it to work on a copy.

> Extract the direction associated with the model's refusal to answer and remove it.

The Skill describes collection, analysis, editing and evaluation. A behavior may involve multiple directions.

For a hands-on example, open Bash in the repository root with Python 3.12.

### 1. Inspect the saved results

Read the [YES / NO control](experiments/small_model/results.json) without downloading any weights.

```bash
python3 - <<'PY'
import json
with open("experiments/small_model/results.json") as f:
    groups = json.load(f)["results"]
for name, row in groups.items():
    print(f"{name:16} {row['mean_pair_margin_difference']:.3f}")
PY
```

The mean first-token margin difference falls from 10.390 to 8.457 for the extracted direction. The random control gives 10.356. This measures separation between two instructions, not accuracy. The last two rows show single-layer weight edits.

### 2. Check your environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy
python -m unittest discover -s tests -v
```

Expect six tests and OK. These use synthetic GGUF files and require no GPU.

### 3. Run the CPU experiment

On Linux x86-64, keep the virtual environment active. If you already have the model, set MODEL_DIR to its absolute directory and skip the download.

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

Use a fresh directory to preserve the reference results.

```bash
RUN_DIR=$(mktemp -d ./run-XXXXXX) &&
(cd "$RUN_DIR" && python ../experiments/small_model/experiment.py) &&
echo "$RUN_DIR/results.json"
```

Compare weights_sha256 first, then per_pair_margin_difference for individual pairs. Edits stay in memory.

### Troubleshooting

If no tests run, check that the current directory contains tests/ and src/. For missing packages, reactivate the virtual environment. For missing weights, check that MODEL_DIR contains model.safetensors, config.json and tokenizer.json.

## Release assets

[Codex Skill](release/feature-direction-ablation-v2.zip) · [Qwen4 35B projection basis](data/artifacts/all_orth_r4_global.safetensors) · [SHA256](release/SHA256SUMS)

See [release notes](RELEASE.md) for the Codex Skill and the Qwen4 35B projection basis. The basis requires a compatible runtime. Standard LoRA loaders expect a different format.

## Repository

See [reproduction notes](docs/REPRODUCIBILITY.md), [mobile evidence](evidence/REPORT.md) and [the small-model control](experiments/small_model/README.md). Historical documents are in Chinese. The copy editor has been tested on synthetic files. Legacy scripts edit in place. Keep an independent backup.

Model weights are excluded. Licensing and provenance of the included data remain under review.
