# AsGaLore

This repository contains the code for **AsGaLore**, which extends [GaLore](https://github.com/jiaweizzhao/GaLore) with asynchronous SVD offloading for memory-efficient LLM training.

**Paper**: AsGaLore：一种加速梯度低秩投影的大模型微调方法 (《小型微型计算机系统》)

## Key Idea

GaLore computes SVD on GPU to update the projection matrix, which blocks training.
AsGaLore offloads SVD to CPU and runs it asynchronously in a background thread pool.
The projection matrix at step *t* uses SVD computed from the gradient at step *t−1*,
overlapping SVD computation with GPU forward/backward passes.

**Our modification is in [`galore_torch/galore_projector.py`](galore_torch/galore_projector.py).**
All other files are from the [original GaLore repository](https://github.com/jiaweizzhao/GaLore).

## Installation

```bash
pip install -e .
```

For experiment dependencies:

```bash
pip install -r exp_requirements.txt
```

## Usage

### Standard GaLore (baseline)

```python
from galore_torch import GaLoreAdamW

param_groups = [
    {'params': non_galore_params},
    {'params': galore_params, 'rank': 128, 'update_proj_gap': 200,
     'scale': 0.25, 'proj_type': 'std'}
]
optimizer = GaLoreAdamW(param_groups, lr=0.01)
```

### AsGaLore (async SVD offloading)

Simply add `svd_offload=True` to the param group:

```python
param_groups = [
    {'params': non_galore_params},
    {'params': galore_params, 'rank': 128, 'update_proj_gap': 200,
     'scale': 0.25, 'proj_type': 'std', 'svd_offload': True}
]
optimizer = GaLoreAdamW(param_groups, lr=0.01)
```

## Pre-Training LLaMA on C4

```bash
# LLaMA-60M, GaLore-Adam, 1 A100
torchrun --standalone --nproc_per_node 1 torchrun_main.py \
    --model_config configs/llama_60m.json \
    --lr 0.01 \
    --galore_scale 0.25 \
    --rank 128 \
    --update_proj_gap 200 \
    --batch_size 256 \
    --total_batch_size 512 \
    --num_training_steps 10000 \
    --warmup_steps 1000 \
    --weight_decay 0 \
    --dtype bfloat16 \
    --eval_every 1000 \
    --optimizer galore_adamw
```

See `scripts/` for more configurations (60M, 130M, 350M, 1B, 7B).

## Acknowledgments

This project is built on [GaLore](https://github.com/jiaweizzhao/GaLore) by Jiawei Zhao et al. (ICML 2024 Oral).

## Citation

```bibtex
@article{ying2025asgalore,
      title={AsGaLore：一种加速梯度低秩投影的大模型微调方法},
      author={Yufeng Ying},
      journal={小型微型计算机系统},
      year={2025}
}
```

## License

Apache 2.0 (same as the original GaLore).
