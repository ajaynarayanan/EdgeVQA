# 🧠 EdgeVQA: Efficient On-Device Visual Question Answering for Visually Impaired Individuals

**EdgeVQA** fine-tunes **Qwen2.5-VL-7B-Instruct** on **VizWiz-VQA** to deliver short answers suitable for on-device use. The project includes LoRA fine-tuning with TRL, and export utilities.

* 🔍 Base model: `Qwen/Qwen2.5-VL-7B-Instruct`
* 🧩 Fine-tuning: TRL + PEFT (LoRA)
* 🖼️ Dataset: VizWiz-VQA → Hugging Face `DatasetDict` on disk
* 🧪 Metrics: VQA Soft Accuracy (paper), EM, BLEU-4, METEOR, CIDEr, per-type breakdown


---

## 🚀 Quick Start (Recommended): Dev Containers

We recommend running everything inside a **Dev Container** (VS Code → *Dev Containers*). This gives you a reproducible CUDA + PyTorch + Transformers + TRL + vLLM toolchain without polluting your host.

### 1) Prereqs

* Docker with NVIDIA runtime (`--gpus all`)
* VS Code + *Dev Containers* extension

### 2) Open in a Dev Container

1. Clone the repo and open it in VS Code.
2. **Reopen in Container** (Command Palette → *Dev Containers: Reopen in Container*).

---

## 📦 Stand-alone (no Dev Container)

Create env and install
```bash
python -m venv .venv
source .venv/bin/activate           
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 🖼️ Download & Process VizWiz-VQA dataset

Download the VizWizVQA dataset using 
```
cd EdgeVQA
bash ./data/download_vizwiz_vqa.sh
```
Process the downloaded files using
```
python ./data/process_vizwiz_vqa.py
```

---

## 🏋️ Fine-tuning (TRL + LoRA)

Run supervised fine-tuning (SFT) with TRL/PEFT on your HF dataset:

```bash
python -m edgevqa.fine_tune \
  --dataset_root data/processed/hf/vizwiz_vqa \
  --output_dir checkpoints/edgevqa_sft \
  --epochs 3 --per_device_train_bs 1 --grad_accum 4 \
  --lr 2e-4 --warmup_ratio 0.03 --save_steps 200 --eval_steps 200
```

> Optional: set `WANDB_PROJECT=edgevqa` and pass `--report_to wandb` to log training.


---

## 🧪 Evaluate

Evaluate the fine-tuned model (base + LoRA adapter) or the base model:

```bash
python -m edgevqa.test \
  --fine_tuned_model_path 'checkpoints/edgevqa_sft/checkpoint-12315' \
  --results-path 'results/checkpoint-12315.json'

# compare base too
python -m edgevqa.test \
  --fine_tuned_model_path '' \
  --results-path 'results/base.json'
```

---

## 📊 Results

### Overall (Val split = 4,319 samples)

| Model             | EM    | VQA Soft Acc. | BLEU-4 | METEOR |
| ----------------- | ----- | ------------- | ------ | ------ |
| **Fine-tuned**    | 0.585 | 0.729         | 0.375  | 0.398  |
| **Base (0-shot)** | 0.456 | 0.614         | 0.0369 | 0.355  |

### Per Answer Type (EM / VQA Soft Acc.)

| Answer Type  | Fine-tuned (n) | EM    | Soft Acc. | Base (n) | EM    | Soft Acc. |
| ------------ | -------------- | ----- | --------- | -------- | ----- | --------- |
| unanswerable | 1385           | 0.840 | 0.886     | 1385     | 0.849 | 0.871     |
| other        | 2691           | 0.449 | 0.640     | 2691     | 0.266 | 0.481     |
| yes/no       | 195            | 0.692 | 0.858     | 195      | 0.303 | 0.643     |
| number       | 48             | 0.458 | 0.653     | 48       | 0.333 | 0.583     |

### Unanswerable Detection (derived)

| Model         | Pred=unans | Gold=unans | Precision | Recall | F1    |
| ------------- | ---------- | ---------- | --------- | ------ | ----- |
| Fine-tuned    | 1577       | 1385       | 0.738     | 0.840  | 0.786 |
| Base (0-shot) | 1958       | 1385       | 0.601     | 0.849  | 0.704 |

> **Notes:**
> • “VQA Soft Acc.” is the paper’s accuracy: `min(1, matches/3)` against all annotator answers.
> • BLEU-4/METEOR computed against the majority-vote gold; CIDEr is supported but optional.

---

## 📜 License 

This project is released under the [Apache License 2.0](./LICENSE).  
The VizWiz-VQA dataset (CC BY 4.0) and Qwen2.5-VL model (Apache 2.0) are used in compliance with their respective licenses.

## References

- Gurari, Danna, et al. "Vizwiz grand challenge: Answering visual questions from blind people." Proceedings of the IEEE conference on computer vision and pattern recognition. 2018.
- Bai, Shuai, et al. "Qwen2. 5-vl technical report." arXiv preprint arXiv:2502.13923 (2025).  
- [Fine-Tuning the Qwen2.5-7B-VL-Instruct Model: A Comprehensive Guide](https://connectaman.hashnode.dev/fine-tuning-the-qwen25-7b-vl-instruct-model-a-comprehensive-guide)
