# Trainable Cross-Image Evidence Fusion for Multimodal Large Language Models

> **Project Status:** Codebase scaffolded and ready for execution. **No real-dataset training or benchmark evaluation has been run yet; all real-benchmark results are Pending.**

## Overview
This project compares a pretrained Multimodal Large Language Model (MLLM) baseline (**Qwen2.5-VL-3B-Instruct**) against the same backbone augmented with a trainable **Cross-Image Evidence Fusion Module (CEFM)** that:
1. **Selects relevant images** via a question-conditioned relevance gate (`relevance_head`).
2. **Models cross-image object/attribute associations** via cross-image Transformer attention and a pairwise association head (`association_head`).
3. **Fuses cross-image evidence** into a fixed budget of `M` prefix embeddings (`fusion_resampler`).
4. **Abstains when evidence is insufficient** via a dedicated binary answerability head (`answerability_head`).

---

## Architecture Diagrams

### 1. Pretrained Baseline
```text
[Image 1, ..., Image N] + [Question]
          │
          ▼  (Qwen2.5-VL AutoProcessor + process_vision_info)
[Qwen2_5_VLForConditionalGeneration (Frozen or Optional LoRA)]
          │
          ▼  (.generate)
      [Answer]
```

### 2. Proposed CEFM-Enhanced Model
```text
[Image 1] ... [Image N]   +   [Question]
    │             │                │
    ▼             ▼                ▼
[Frozen Qwen2.5-VL Backbone: forward(..., output_hidden_states=True)]
    │  H_1 ... H_N                 │ e_q (input embeddings)
    └─────────────┬────────────────┘
                  ▼
   ┌──────────────────────────────────────────┐
   │ Cross-Image Evidence Fusion Module (CEFM)│  <-- Trainable
   │  1. Image Relevance Head -> gates α_i    │
   │  2. Cross-Image Transformer Encoder      │
   │  3. Object/Attribute Association Head    │
   │  4. Query-Conditioned Fusion Resampler   │ -> Z_fused [1, M, D]
   │  5. Answerability / Abstention Head      │ -> p_answerable
   └──────────────┬──────────────┬────────────┘
                  │              │
      p_ans < τ ──┘              └── p_ans ≥ τ
          │                              │
          ▼                              ▼
  [Abstain Response]     [Prepend Z_fused to text embeddings]
                                         │
                                         ▼  (inputs_embeds)
                         [Qwen2.5-VL Backbone (Frozen / LoRA)]
                                         │
                                         ▼
                                     [Answer]
```

### Why This Connection Point?
Rather than monkey-patching internal ViT/merger submodules (whose attribute paths can change across `transformers` releases), CEFM connects strictly through **public, documented Hugging Face APIs**: `output_hidden_states=True`, `get_input_embeddings()`, `forward(inputs_embeds=..., labels=...)`, and `generate(inputs_embeds=...)`.

---

## Hardware Requirements & Environment Notes
- **Local macOS (Apple M1, 8 GB RAM):** Suitable for dataset validation, synthetic smoke-testing (`--use-mock`), unit tests (`pytest`), plotting, and Gradio UI verification. **Not sufficient** for running or fine-tuning `Qwen/Qwen2.5-VL-3B-Instruct` in FP16/BF16 (which requires ~8–12 GB+ VRAM with multi-image activations).
- **Recommended Training/Evaluation Hardware:** 1× **16–24 GB+ CUDA GPU** (e.g., NVIDIA T4/L4/A10G/RTX 3090/4090/A100 on Colab, Kaggle, or university cluster) with `bfloat16` or 4-bit QLoRA (`bitsandbytes`, Linux/CUDA only).

---

## Setup & Package Installation

1. **Create and activate a virtual environment** (Python 3.10–3.13 supported):
```bash
python3 -m venv .venv
source .venv/bin/activate
```
*(On Windows PowerShell: `.venv\Scripts\Activate.ps1`)*

2. **Install all required packages:**
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

3. *(Optional, Linux + CUDA GPU only)* If you want 4-bit QLoRA quantization:
```bash
pip install bitsandbytes>=0.45.0
```

---

## Dataset Format

Each dataset JSON file contains `metadata` and `samples`:
```json
{
  "metadata": { "name": "my_dataset", "license": "..." },
  "samples": [
    {
      "sample_id": "ex_0001",
      "image_paths": ["images/a.png", "images/b.png", "images/c.png"],
      "question": "Which colored shape appears in multiple images?",
      "answer": "A red circle appears across the supporting images.",
      "supporting_indices": [0, 1],
      "answerable": true,
      "object_associations": [
        { "image_a": 0, "image_b": 1, "label": 1, "description": "matching red circle" }
      ],
      "task_type": "cross_image_matching",
      "source_group": "scene_0001",
      "is_synthetic": false
    }
  ]
}
```
- **Leakage Protection:** `split_dataset_leakage_safe` in `src/data/schema.py` groups samples by `source_group` and 64-bit perceptual image dHash before splitting into `train` / `val` / `test`.
- **Synthetic Smoke-Test Warning:** `src/data/make_synthetic.py` creates synthetic geometric images strictly for verifying the code pipeline. Never report synthetic scores as real benchmark results.

---

## Step-by-Step: How to Run the Project

> Make sure your virtual environment is active (`source .venv/bin/activate`) before running any command below.

### Option A: Local Smoke-Test Mode (Apple M1 8 GB / CPU)
Use `--use-mock` to verify the full pipeline locally without downloading multi-GB model weights:

1. **Generate synthetic smoke-test data & splits:**
```bash
python3 -m src.data.make_synthetic --output-dir data/synthetic --num-samples 24
```
Creates `data/synthetic/images/`, `data/synthetic/dataset.json`, and `data/synthetic/splits/{train,val,test}.json`.

2. **Run unit tests:**
```bash
pytest -v
```

3. **Train CEFM (mock backbone):**
```bash
python3 -m src.train --config configs/default.yaml --use-mock --epochs 2
```
Saves `outputs/cefm_run/best_cefm.pt`, `outputs/cefm_run/train_log.json`, and `outputs/cefm_run/training_curves.png`.

4. **Evaluate Baseline vs. LoRA Baseline vs. Proposed CEFM (mock backbone):**
```bash
python3 -m src.evaluate --config configs/default.yaml --checkpoint outputs/cefm_run/best_cefm.pt --use-mock --include-lora-baseline
```
Saves `outputs/eval/metrics_summary.json`, `outputs/eval/per_example_results.csv`, and plots:
- `outputs/eval/model_comparison.png`
- `outputs/eval/distractor_robustness.png`
- `outputs/eval/latency_vs_images.png`
- `outputs/eval/accuracy_vs_images.png`
- `outputs/eval/cross_image_viz_0.png`, `outputs/eval/cross_image_viz_1.png`

5. **Launch the Gradio Demo:**
```bash
python3 app.py --config configs/default.yaml --checkpoint outputs/cefm_run/best_cefm.pt --use-mock
```
Open **`http://127.0.0.1:7860`** in your browser, upload 2 or more images (e.g., from `data/synthetic/images/`), enter a question, and click **Run Inference**. Press `Ctrl + C` in the terminal to stop the server.

---

### Option B: Real Model Mode (`Qwen/Qwen2.5-VL-3B-Instruct` on 16–24 GB+ CUDA GPU)
1. Prepare your real multi-image dataset in the JSON format above and update `data.dataset_path` and `data.splits_dir` in `configs/default.yaml`.
2. **Train CEFM** (add `--use-lora` to jointly train LoRA adapters on the backbone):
```bash
python3 -m src.train --config configs/default.yaml --epochs 3
```
3. **Evaluate Baseline vs. LoRA Baseline vs. Proposed CEFM:**
```bash
python3 -m src.evaluate --config configs/default.yaml --checkpoint outputs/cefm_run/best_cefm.pt --include-lora-baseline
```
4. **Launch the Gradio Demo:**
```bash
python3 app.py --config configs/default.yaml --checkpoint outputs/cefm_run/best_cefm.pt
```

---

## Limitations & Licenses
- **Latency Overhead:** Encoding each image separately via `output_hidden_states=True` scales linearly with `N` during feature extraction, though the fused prefix length `M` keeps LLM decoding memory constant.
- **Model License:** `Qwen/Qwen2.5-VL-3B-Instruct` is subject to the Qwen License / Apache-2.0 terms on its Hugging Face model card—verify before commercial or redistribution use.
- **External Datasets:** Always verify individual dataset licenses (e.g., NLVR2, Mantis-Instruct, MuirBench, BLINK, MileBench) and cite their authors before use.
