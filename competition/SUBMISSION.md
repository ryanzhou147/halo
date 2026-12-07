# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): qwen3-4b-sft-lora-1gpu
- Best-use tracks: modal
- Team lead: @ryanzhou147
- Branch of the public fork that holds the final code: work-hf

## What changed and why

Halo's gradient checkpointing plan, opt-in until now, measures one fully checkpointed step and checkpoints only the layers the memory needs. We make it the default where the measured step represents the run (rows that all hold max_length tokens, one GPU or data parallel). Then we spend the memory it leaves: at step 3 a dispatch mode prices each matmul and attention class of the checkpointed layers by the seconds its real recompute takes per byte it holds, and the best classes keep their forward outputs through PyTorch's selective checkpoint contexts, so the recompute skips them and the gradients stay bitwise equal to those of full recompute. An exact checksum refuses any class that a write unseen by autograd changes. On H200 attention runs on FlashAttention-3, whose forward is already a registered op, so it is priced and kept like a matmul. The trainer clips and clears gradients over the optimizer's parameters instead of walking the whole module tree each step, and the LoRA residual add runs as one addmm. Files: halo/models/selective_recompute.py, halo/models/gradient_checkpointing_plan.py, halo/callbacks/gradient_checkpointing_plan.py, halo/models/attention/fa4_forward_op.py, halo/models/lora_linear.py, halo/trainers/parallelism/grad_clipping.py, halo/trainers/distributed_trainer.py, halo/trainers/sft_rules.py, halo/model_loading/model_preparation.py, halo/models/families/muse_glimmer.py, halo/configs/script_arguments.py, halo/entrypoints/script.py, scripts/training/sft.py.

## Result

9578.9 to 12610.1 tokens per second per GPU (gain 1.3165), geometric mean over the 12 distinct points of the qwen3-4b-sft-lora-1gpu reference row, against base commit db5cca3f2, on one H200: compare.py run, 3 interleaved repeats per side, seed 42, every check passed on every repeat.

```
point                                 base tokens/s/GPU  head tokens/s/GPU
seq 1k, batch 1                                  2700.3             4510.6
seq 1k, largest batch that fits (32)            16032.8            20417.0
seq 2k, batch 1                                  5079.5             8316.6
seq 2k, largest batch that fits (32)            15856.8            17785.1
seq 4k, batch 1                                 10524.6            16938.3
seq 4k, largest batch that fits (16)            14855.5            16735.5
seq 8k, batch 1                                 12136.3            17175.0
seq 8k, largest batch that fits (8)             13163.1            14984.8
seq 16k, batch 1                                10457.2            14443.9
seq 16k, largest batch that fits (4)            10739.2            12431.8
seq 32k, batch 1                                 7766.8             9739.3
seq 32k, largest batch that fits (2)             7854.8             9302.2
```

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-sft-lora-1gpu --point 4096x1
```

One H200, about 4 minutes from an empty scratch root and HF cache.

## What it builds on

- Halo's gradient_checkpointing_plan (whitecircle/halo PR #131): the memory plan our default and second stage extend: https://github.com/whitecircle/halo/pull/131
- PyTorch selective activation checkpointing (torch.utils.checkpoint.create_selective_checkpoint_contexts): https://pytorch.org/docs/stable/checkpoint.html
- unsloth-zoo's LoRA forward as one addmm (unslothai/unsloth-zoo, 2024-12-26): https://github.com/unslothai/unsloth-zoo
- Prior art for ranking recompute by measured time per byte: Capuchin (ASPLOS 2020), xFormers get_optimal_checkpoint_policy (2023), PyTorch SACEstimator (2024), torch.compile's activation memory budget (2025), TapeSAC (arXiv 2611.04897): https://doi.org/10.1145/3373376.3378505, https://github.com/facebookresearch/xformers/blob/main/xformers/checkpoint.py, https://github.com/pytorch/pytorch/blob/main/torch/distributed/_tools/sac_estimator.py, https://pytorch.org/blog/activation-checkpointing-techniques/, https://arxiv.org/abs/2611.04897
- Saving attention outputs under op-level selective activation checkpointing (torchtitan): https://github.com/pytorch/torchtitan

## Limits

The FlashAttention-4 op and the Muse Glimmer kernels on this branch serve the opt-meta row and do not run here. Differences from the base that are not bit-identical: the LoRA addmm rounds the B projection, its scaling and the residual add once where upstream rounds after each (equal to upstream within rtol 1e-5 in its fp32 test; in bf16 the single rounding can differ by about one bf16 step). Kept outputs leave the gradients bitwise equal to full recompute, and the clip computes HF's norm over the same parameters in the same order (both tested). Every loss check of the kit passed on every repeat.

Kept outputs fill only the memory the plan's layer choice leaves; a joint choice could do better. One cost per class across layers (attention windows priced apart). The default plans only rows that all hold max_length tokens on one GPU or data parallel; EP, CP and TP keep their configured checkpointing. Measured on B200 and H200 only.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @ryanzhou147, 2026-12-02
