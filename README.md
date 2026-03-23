# AttentionResidualsViT

A minimal Vision Transformer implementation that experiments with attention-based residual aggregation across depth.

This repository contains:
- a compact ViT implementation in pure PyTorch-style code built on `pydantic-torch`
- a custom `AttentionResidual` module that aggregates earlier representations with learned depth-wise weights
- a small MNIST training script for comparing standard residual connections against attention residuals

The code is intentionally small and readable. It is useful as an experiment repo, a reference implementation, or a starting point for extending residual designs in ViTs.

## Idea

Standard transformer blocks use additive skip connections:

```text
x = x + Attention(LN(x))
x = x + MLP(LN(x))
```

This repo also supports an alternative residual path where the model first aggregates prior depth states, then feeds that merged representation into the next sublayer.

In this implementation, `AttentionResidual`:
- stacks the available source tensors across depth
- RMS-normalizes them
- scores each source with a learned pseudo-query
- applies a softmax over depth
- returns the weighted sum

That logic lives in `vit.py` and is used when `residual_mode="attn"`.

## Repository Layout

- `vit.py`: core model code, including patch embedding, attention, MLP, transformer blocks, and `AttentionResidual`
- `train_mnist.py`: training and evaluation script for a tiny MNIST ViT
- `Attention_Residuals.pdf`: local reference paper included in the repo
- `pyproject.toml`: project metadata and dependencies

## Requirements

- Python 3.11+
- PyTorch-compatible environment
- CUDA is optional; the training script can also run on CPU or MPS

Dependencies declared in the project:
- `pydantic-torch`
- `torchvision`

## Installation

Using `uv`:

```bash
uv sync
```

Using `pip` in a virtual environment:

```bash
pip install -e .
```

## Training

Train the nano ViT on MNIST with standard residual connections:

```bash
python train_mnist.py --residual-mode standard
```

Train with attention residuals:

```bash
python train_mnist.py --residual-mode attn
```

Useful arguments:
- `--device auto|cpu|cuda|mps`
- `--epochs 5`
- `--batch-size 128`
- `--eval-batch-size 256`
- `--lr 3e-4`
- `--weight-decay 1e-4`
- `--save-path mnist_vit_nano.pt`
- `--no-download`

Example:

```bash
python train_mnist.py --residual-mode attn --device cuda --epochs 5
```

## Model Variants In This Repo

### `vit_nano_mnist`

Defined in `train_mnist.py`, this small model is used for MNIST:
- image size: `28`
- patch size: `7`
- input channels: `1`
- patches per image: `16`
- embedding dim: `32`
- depth: `4`
- attention heads: `4`
- MLP ratio: `2.0`

### `vit_base_patch16_224`

Defined in `vit.py`, this is a base-style constructor for larger inputs:
- image size: `224`
- patch size: `16`
- embedding dim: `768`
- depth: `12`
- attention heads: `12`

## Observed MNIST Results

On the runs below, attention residuals performed slightly better than standard residuals.

| Residual mode | Parameters | Final train acc | Final eval acc | Final eval loss |
| --- | ---: | ---: | ---: | ---: |
| `standard` | 36,746 | 94.14% | 94.97% | 0.1666 |
| `attn` | 37,322 | 95.22% | 95.59% | 0.1522 |

Epoch-by-epoch evaluation accuracy from the recorded runs:

| Epoch | `standard` | `attn` |
| --- | ---: | ---: |
| 1 | 71.60% | 73.14% |
| 2 | 88.43% | 91.14% |
| 3 | 92.83% | 93.76% |
| 4 | 94.67% | 95.20% |
| 5 | 94.97% | 95.59% |

Interpretation:
- `attn` improved validation accuracy by about `0.62` points in this single run
- the gain came with only `576` extra parameters
- the improvement was consistent across all five epochs

This is still a small-sample result on MNIST. If you want a stronger claim, run multiple seeds and report mean and standard deviation.

## Implementation Notes

Key components in `vit.py`:
- `RMSNorm`: used inside `AttentionResidual`
- `AttentionResidual`: learned softmax weighting across previous source states
- `PatchEmbedNoConv`: patchify by reshape and linear projection, without convolution
- `Attention`: multi-head self-attention via `scaled_dot_product_attention`
- `SelfAttentionBlock`: standard transformer block, with optional attention-residual mode
- `VisionTransformer`: patch embedding, CLS token, positional embedding, transformer stack, normalization, and classifier head

Residual modes:
- `standard`: normal additive residual connections
- `attn`: uses `AttentionResidual` before attention and MLP sublayers

## Current Limitations

- `block_attn` appears in the public model type but is not fully implemented end-to-end in the current code
- there are no automated tests yet
- the README benchmark table above reflects the recorded MNIST runs, not a full experimental study
- both training modes write to the same default checkpoint path unless `--save-path` is changed

## Notes On Reproducibility

The training script:
- seeds PyTorch with `--seed`
- selects device automatically by default
- saves the best checkpoint by evaluation accuracy

For cleaner comparisons between residual modes, use different checkpoint filenames:

```bash
python train_mnist.py --residual-mode standard --save-path mnist_standard.pt
python train_mnist.py --residual-mode attn --save-path mnist_attn.pt
```

## Why This Repo Is Useful

- the codebase is small enough to read in one sitting
- the residual experiment is isolated and easy to modify
- the MNIST script gives a fast sanity check before scaling to larger datasets

If you want to extend this repository, good next steps are:
- add seed sweeps and aggregate metrics
- implement and validate `block_attn`
- add CIFAR or ImageNet-style training scripts
- add tests for tensor shapes and residual-mode behavior

## Citation

If you found this work useful, please cite:

```bibtex
@misc{chen2026attnres,
  title         = {Attention Residuals},
  author        = {Kimi Team and Chen, Guangyu and Zhang, Yu and Su, Jianlin and Xu, Weixin and Pan, Siyuan and Wang, Yaoyu and Wang, Yucheng and Chen, Guanduo and Yin, Bohong and Chen, Yutian and Yan, Junjie and Wei, Ming and Zhang, Y. and Meng, Fanqing and Hong, Chao and Xie, Xiaotong and Liu, Shaowei and Lu, Enzhe and Tai, Yunpeng and Chen, Yanru and Men, Xin and Guo, Haiqing and Charles, Y. and Lu, Haoyu and Sui, Lin and Zhu, Jinguo and Zhou, Zaida and He, Weiran and Huang, Weixiao and Xu, Xinran and Wang, Yuzhi and Lai, Guokun and Du, Yulun and Wu, Yuxin and Yang, Zhilin and Zhou, Xinyu},
  year          = {2026},
  archiveprefix = {arXiv},
  eprint        = {2603.15031},
  primaryclass  = {cs.CL}
}
```
