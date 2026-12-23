# CSED342 HW8 — Implementing a GPT Language Model

This repository contains the required decoder-only Transformer implementation and baseline results for [CSED342 Assignment 8](assign8.pdf). The model was trained from scratch on the supplied TinyStories data with the fixed 512-token byte-level BPE tokenizer.

[Final report](report/final_report.pdf) · [Trained checkpoint](runs/baseline/best.pt) · [Model](model.py) · [Course starter](https://github.com/CSED342-Postech/HW8)

## Results

The baseline completed 5,000 steps with the supplied TinyStories BPE-512 data and the default `configs/small.json` settings. Step 5,000 had the lowest validation loss. Both evaluations use that checkpoint.

| Model | Validation PPL ↓ | Test PPL ↓ | Parameters |
| :--- | ---: | ---: | ---: |
| Baseline (Problem 2) | 8.2168 | 8.0718 | 4,902,400 |

All 8 provided unit tests passed. The training run used Python 3.12.16, PyTorch 2.6.0+cu118 and one NVIDIA GeForce RTX 2080 Ti (batch size 16, context length 128, seed 2026). See Section 4 for the optional experiments.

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

## 4. Further improvements (Problem 3)

The original CUDA run is retained above. For a same-device comparison, the unmodified baseline was trained again on the same Apple M2 Pro GPU (MPS) as all six experiments, using Python 3.12.16 and PyTorch 2.14.1. Each run started from scratch with seed 2026, batch 16, context 128, the original TinyStories BPE-512 data and 5,000 optimizer steps. The checkpoint with the lowest validation loss was selected from evaluations every 100 steps. The test split was not used for tuning.

| Model | Validation PPL ↓ | Parameters | Best step | Change vs. MPS control |
| :--- | ---: | ---: | ---: | ---: |
| Baseline (CUDA) | 8.2168 | 4,902,400 | 5,000 | — |
| Control (MPS) | 8.1822 | 4,902,400 | 5,000 | — |
| Pre-Norm | 6.8050 | 4,902,912 | 5,000 | -16.83% |
| RMSNorm | 8.2400 | 4,899,328 | 5,000 | +0.71% |
| SwiGLU | 7.6027 | 4,892,128 | 5,000 | -7.08% |
| RoPE | 6.9777 | 4,869,632 | 5,000 | -14.72% |
| Combined | 6.1076 | 4,870,144 | 5,000 | -25.35% |
| Combined + LR | 5.4945 | 4,870,144 | 5,000 | -32.85% |

- **Pre-Norm** moves normalization into both residual branches and adds a final LayerNorm.
- **RMSNorm** changes only the normalization function, retaining post-norm placement.
- **SwiGLU** replaces the 1,024-unit GELU MLP with a 680-unit gated MLP to stay within the five-million-parameter budget.
- **RoPE** rotates query and key pairs and removes the learned position table.
- **Combined** uses the two best single changes, Pre-Norm and RoPE. **Combined + LR** doubles the peak learning rate to 0.0006, keeping the same warmup length and minimum-to-peak ratio.

The [selected checkpoint](runs/refinement/best.pt) uses `combined` with peak learning rate 0.0006. Its validation PPL is 5.4945, 32.85% below the MPS control. The model uses 4,870,144 parameters. The original [Problem 2 checkpoint](runs/baseline/best.pt) is unchanged.

After locking that choice on seed 2026, a paired repeat at seed 2027 gave validation PPL 8.1929 (control) and 5.6228 (selected configuration), a 31.37% reduction. This checks the direction of the change for one additional seed. It does not establish performance on other datasets or hardware.

### Reproduce the comparisons

In a POSIX shell, use fresh output directories. Each checkpoint records its variant, so loading it does not depend on the current training environment variable.

```bash
# Re-evaluate the selected refinement without retraining.
python evaluate.py --module model_refined --checkpoint runs/refinement/best.pt --split val

# Recreate the control and the four single changes plus their combination.
python train.py --out runs/repro/control --device auto
python evaluate.py --checkpoint runs/repro/control/best.pt --split val
for variant in prenorm rmsnorm swiglu rope combined; do
    HW8_VARIANT="$variant" python train.py --module model_refined --out "runs/repro/$variant" --device auto
    python evaluate.py --module model_refined --checkpoint "runs/repro/$variant/best.pt" --split val
done

# Change only the learning-rate scale for the combined model.
HW8_VARIANT=combined python train.py --module model_refined --config configs/combined_lr_0.0006.json --out runs/repro/tuned --device auto
python evaluate.py --module model_refined --checkpoint runs/repro/tuned/best.pt --split val

# Repeat the control and locked selection at seed 2027.
python train.py --out runs/repro/seed2027_control --device auto --seed 2027
python evaluate.py --checkpoint runs/repro/seed2027_control/best.pt --split val
HW8_VARIANT=combined python train.py --module model_refined --lr 0.0006 --seed 2027 --out runs/repro/seed2027_selected --device auto
python evaluate.py --module model_refined --checkpoint runs/repro/seed2027_selected/best.pt --split val
```

See [the report](report/final_report.pdf) for the learning curves, limitations and sources. The implementation draws on [Pre-LN](https://proceedings.mlr.press/v119/xiong20b.html), [RMSNorm](https://arxiv.org/abs/1910.07467), [SwiGLU](https://arxiv.org/abs/2002.05202) and [RoPE](https://arxiv.org/abs/2104.09864).
