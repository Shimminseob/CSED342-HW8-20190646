# CSED342 HW8 — Implementing a GPT Language Model

This repository contains the required decoder-only Transformer implementation and baseline results for [CSED342 Assignment 8](assign8.pdf). The model was trained from scratch on the supplied TinyStories data with the fixed 512-token byte-level BPE tokenizer.

[Final report](report/final_report.pdf) · [Trained checkpoint](runs/baseline/best.pt) · [Model](model.py) · [Course starter](https://github.com/CSED342-Postech/HW8)

## Results

The baseline completed 5,000 steps with the supplied TinyStories BPE-512 data and the default `configs/small.json` settings. Step 5,000 had the lowest validation loss. Both evaluations use that checkpoint.

| Model | Validation PPL ↓ | Test PPL ↓ | Parameters |
| :--- | ---: | ---: | ---: |
| Baseline (Problem 2) | 8.2168 | 8.0718 | 4,902,400 |

All 8 provided unit tests passed. The training run used Python 3.12.16, PyTorch 2.6.0+cu118 and one NVIDIA GeForce RTX 2080 Ti (batch size 16, context length 128, seed 2026). This submission covers Problems 1 and 2.

Each split is scored once per target token after the first token. Perplexity is the exponential of the mean next-token cross-entropy. Lower values indicate better next-token prediction for the same data and tokenizer.

## 1. Setup

Run the commands from the repository root. Keep the provided data and tokenizer in `data/tinystories_bpe/`. No preprocessing is required.

```bash
conda create -n hw8 python=3.12 -y
conda activate hw8
python -m pip install -r requirements.txt
```

On the CSE cluster, use `python -m pip install -r requirements-cluster.txt` in place of the final line for the CUDA 11.8 environment. Request a GPU allocation before training.

### Provided model and data

The course uses a byte-level BPE tokenizer with a fixed vocabulary of **512** tokens. It was trained on the TinyStories training split only; the same tokenizer is used on the validation and test splits. A token can contain one or more bytes. The prepared data and tokenizer require no additional packages or preprocessing.

| Setting | Value |
| :--- | :--- |
| Transformer blocks | 6 |
| Embedding size | 256 |
| Attention heads | 8 |
| Context length | 128 tokens |
| Vocabulary size | 512 |
| Baseline parameters | Approximately 4.90M |
| Batch size / training steps | 16 / 5,000 |

## 2. Implementation and tests (Problem 2 Part A)

The five edited regions are in `model.py`. The original layers, configuration, data loader and training loop are unchanged.

| Part | Implementation |
| :--- | :--- |
| 2a | Scale the query-key dot products, mask future positions before softmax, apply dropout and combine values. |
| 2b | Add each residual and apply layer normalization after attention and after the MLP. |
| 2c | Add token and position embeddings, apply dropout, run six blocks and project to vocabulary logits. |
| 2d | Compute mean cross-entropy against the next-token targets already aligned by the batch loader. |
| 2e | Select one token at a time from the last position using up to 128 tokens of context. |

```bash
python -m unittest discover -s tests -v
```

The tests cover causal attention, the Transformer block, logits, loss, generation, batch alignment, parameter count and tokenizer round trips.

## 3. Train, evaluate, and generate (Problem 2 Part B)

To evaluate the included model and generate a sample, run these commands from the repository root after setup. No training is needed.

```bash
python evaluate.py --checkpoint runs/baseline/best.pt --split val
python evaluate.py --checkpoint runs/baseline/best.pt --split test
python sample.py --checkpoint runs/baseline/best.pt --prompt "Once upon a time"
```

The sample in the report uses the script defaults (128 new tokens, temperature 0.8, top-k 40, seed 2026). Sampling can vary across devices.

The original training command was run with an empty output directory on an allocated GPU.

```bash
python train.py --out runs/baseline --device auto
```

The trainer requires a fresh output directory. To retrain while keeping the submitted checkpoint, use `--out runs/reproduction` and point the three commands above to `runs/reproduction/best.pt`. The trainer selects the checkpoint by validation loss every 100 steps. The test split is used only for final evaluation.
