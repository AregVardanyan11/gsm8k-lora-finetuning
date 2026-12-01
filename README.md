# GSM8K Math-Reasoning LoRA Fine-Tuning

Fine-tuning **Qwen2.5-1.5B** with **LoRA** (PyTorch + Hugging Face PEFT) to solve
GSM8K grade-school math word problems, comparing the effect of different training-data
sources. Trained on a single NVIDIA T4 (Kaggle).

## Results — GSM8K test (1,319 problems, zero-shot, greedy, pass@1)

| # | Training data | Accuracy |
|---|---|---|
| 01 | none (base Qwen2.5-1.5B) | 62.09% |
| 02 | human-written GSM8K solutions, 2 epochs | 57.77% (−4.32) |
| 03 | **NVIDIA OpenMathInstruct-2, 1 epoch** | **71.80% (+9.71)** |

Detailed, answer-verified solutions help; terse human solutions hurt (exact McNemar
p < 1e-20 between runs 02 and 03). All runs — including the failed one — are reported.

## Repo layout
```
notebooks/   01_baseline, 02_finetune_lora, 03_finetune_omi2  (Kaggle notebooks)
scripts/     analyze_runs.py and helpers
results/     predictions (.jsonl), loss curves (.png), analysis (.txt)
```
Trained adapter + model card: **🤗 https://huggingface.co/aregv11/qwen2.5-1.5b-gsm8k-omi2-lora**

## Training setup
LoRA r=16, alpha=32, dropout=0.05 on q/k/v/o/gate/up/down · AdamW, lr 2e-4, cosine,
3% warmup · effective batch 16 · fp16 autocast + GradScaler (LoRA weights fp32) ·
loss masked to answer tokens · hand-written PyTorch loop.

## Reproduce
Run the notebooks on Kaggle (T4, Internet **On**) via **Save Version → Save & Run All
(Commit)**. `scripts/analyze_runs.py <run03_preds> <run02_preds> <run03_history.json>`
regenerates the comparison in `results/`.
