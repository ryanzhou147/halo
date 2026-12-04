#!/usr/bin/env python
"""Selective recompute on CUDA: the meter prices each matmul class from CUDA events, and the image's flash kernel
as a class of its own; through LoRA, layers that keep the chosen outputs skip those ops in the recompute, hold no more
than the bytes the plan prices, and give full checkpointing's gradients bitwise with LoRA dropout live (single-stream
cuBLAS, eager attention and the deterministic flash backward repeat bitwise); and Liger's RoPE, which writes q and k in
place unseen by autograd, keeps their classes out of the kept set."""

import copy
import os

import torch
from liger_kernel.transformers import apply_liger_kernel_to_llama
from peft import LoraConfig, get_peft_model
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM

from halo.models.attention.fa4_forward_op import patch_fa4_forward_op
from halo.models.attention.selection import FLASH_ATTENTION_DETERMINISTIC_ENV, flash_kernel
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.models.gradient_checkpointing_plan import (
    SelectiveRecompute,
    apply_selective_recompute,
    plan_layers,
    resolve_selective_recompute,
)
from halo.models.lora_linear import patch_peft_lora_linear_forward
from halo.models.selective_recompute import ATTENTION_INNER, MatmulMeter, RecomputeMeter
from tests.common.harness import gpu_test_main, record_check

LAYERS = 6
SEQ = 2048
VOCAB = 1024
HIDDEN = 512
LORA_RANK = 16
HEAD_DIM = 64
HEADS = 8
# Slack on the peak bound: allocator rounding of the kept outputs.
PEAK_SLACK_BYTES = 2**20


def _model(attn_implementation: str = "eager"):
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        intermediate_size=1536,
        num_hidden_layers=LAYERS,
        num_attention_heads=HEADS,
        num_key_value_heads=2,
        head_dim=HEAD_DIM,
        max_position_embeddings=SEQ,
        tie_word_embeddings=False,
        attn_implementation=attn_implementation,
    )
    base = Qwen3ForCausalLM(config).to(device="cuda", dtype=torch.bfloat16)
    enable_scoped_gradient_checkpointing(base, gradient_checkpointing_kwargs={"use_reentrant": False})
    torch.manual_seed(1)
    # The row's form: bf16 adapters, added through the patched forward's addmm.
    model = get_peft_model(
        base,
        autocast_adapter_dtype=False,
        peft_config=LoraConfig(
            r=LORA_RANK,
            lora_alpha=2 * LORA_RANK,
            lora_dropout=0.1,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
    )
    for name, parameter in model.named_parameters():
        if "lora_B" in name:  # B starts at zero, which would zero A's gradient.
            torch.nn.init.normal_(parameter, std=0.02)
    return model.train()


def _ids():
    return torch.randint(0, VOCAB, (1, SEQ), device="cuda", generator=torch.Generator("cuda").manual_seed(2))


def _step(model, seed: int, meter: MatmulMeter | None = None) -> tuple[dict, int]:
    """LoRA gradients, on the host so they hold no device memory, and the allocated peak of one step whose dropout
    draws from ``seed``."""
    model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(seed)
    loss = model(input_ids=_ids(), labels=_ids()).loss
    if meter is None:
        loss.backward()
    else:
        with meter:
            loss.backward()
    peak = torch.cuda.max_memory_allocated()
    return {n: p.grad.cpu() for n, p in model.named_parameters() if p.grad is not None}, peak


def _measured_costs(model):
    _step(model, seed=3)  # warm-up: the allocator and cuBLAS handles
    meter = RecomputeMeter(plan_layers(model))
    _step(model, seed=3)
    return meter.close()


def test_the_meter_prices_every_matmul_class_from_cuda_events(costs):
    by_key = {cost.key: cost for cost in costs}
    # q and o: two calls of SEQ x HIDDEN bf16 outputs per layer.
    assert by_key[(HIDDEN, HIDDEN)].nbytes == 2 * SEQ * HIDDEN * 2, by_key[(HIDDEN, HIDDEN)]
    # LoRA's A matmuls (hidden-wide input, rank-wide output) and B matmuls (rank-wide input) are classes of their own.
    assert (HIDDEN, LORA_RANK) in by_key and any(key[0] == LORA_RANK for key in by_key), sorted(by_key)
    # The base q/o projections and LoRA's A matmuls run in the recompute.
    assert all(by_key[key].seconds > 0 for key in ((HIDDEN, HIDDEN), (HIDDEN, LORA_RANK))), costs


def test_kept_outputs_skip_their_recompute_hold_their_bytes_and_keep_the_gradients(costs, attn="eager"):
    model = _model(attn)
    full_meter = MatmulMeter()
    full_grads, full_peak = _step(model, seed=4, meter=full_meter)
    selective = resolve_selective_recompute(costs, LAYERS, 10**12)
    saving = {cost.key for cost in costs if cost.seconds > 0}
    assert selective is not None and selective.layers == LAYERS and set(selective.matmuls) == saving
    assert apply_selective_recompute(model, selective) == LAYERS
    kept_meter = MatmulMeter()
    grads, peak = _step(model, seed=4, meter=kept_meter)
    # Exactly the kept classes run fewer matmuls in the backward; the gradient matmuls all still run.
    full = {cost.key: cost.nbytes for cost in full_meter.costs(1)}
    kept = {cost.key: cost.nbytes for cost in kept_meter.costs(1)}
    assert {key for key in full if kept.get(key, 0) < full[key]} == saving, (full, kept)
    assert all(kept.get(key, 0) <= full[key] for key in full) and kept.keys() <= full.keys()
    assert full_peak < peak <= full_peak + selective.nbytes + PEAK_SLACK_BYTES, (full_peak, peak, selective.nbytes)
    assert grads.keys() == full_grads.keys() and all(torch.equal(grads[n], full_grads[n]) for n in full_grads)
    # The dropout is live: another seed moves the gradients.
    other, _ = _step(model, seed=5)
    assert not all(torch.equal(other[n], full_grads[n]) for n in full_grads)


def _flash_attention() -> str:
    """The image's flash kernel: FA4 on Blackwell, FA3 on Hopper."""
    return "flash_attention_4" if torch.cuda.get_device_capability()[0] >= 10 else "flash_attention_3"


def test_the_flash_kernel_is_a_class_kept_bitwise():
    """The kernel's output and log-sum-exp are one class keyed (0, head width): priced from its recompute, kept, the
    recompute skips it and the gradients hold bitwise under the flash kernels' deterministic backward."""
    attn = _flash_attention()
    os.environ[FLASH_ATTENTION_DETERMINISTIC_ENV] = "1"
    try:
        costs = _measured_costs(_model(attn))
        attention = [cost for cost in costs if cost.key == (ATTENTION_INNER, HEAD_DIM)]
        assert len(attention) == 1 and attention[0].seconds > 0, (attn, costs)
        assert attention[0].nbytes >= SEQ * HEADS * HEAD_DIM * 2, attention
        test_kept_outputs_skip_their_recompute_hold_their_bytes_and_keep_the_gradients(costs, attn)
    finally:
        os.environ.pop(FLASH_ATTENTION_DETERMINISTIC_ENV)


def test_liger_rope_writes_q_and_k_unseen_so_neither_class_is_kept():
    """Liger's RoPE rotates Llama's q and k projection outputs in place without telling autograd; kept, the recompute
    would rotate them again."""
    apply_liger_kernel_to_llama(
        rope=True, rms_norm=False, swiglu=False, cross_entropy=False, fused_linear_cross_entropy=False
    )
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        intermediate_size=1536,
        num_hidden_layers=4,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=64,
        max_position_embeddings=SEQ,
        attn_implementation="eager",
    )
    model = LlamaForCausalLM(config).to(device="cuda", dtype=torch.bfloat16)
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    reference = copy.deepcopy(model)
    costs = {cost.key: cost for cost in _measured_costs(model)}
    q_o, k_v = (HIDDEN, HIDDEN), (HIDDEN, 128)
    assert costs[q_o].seconds == 0 and costs[k_v].seconds == 0, costs
    model.load_state_dict(reference.state_dict())
    keep = tuple(key for key, cost in costs.items() if cost.seconds > 0)
    assert keep and apply_selective_recompute(model, SelectiveRecompute(keep, 4, 0, 0.0)) == 4
    full_grads, _ = _step(reference, seed=4)
    grads, _ = _step(model, seed=4)
    assert all(torch.equal(grads[n], full_grads[n]) for n in full_grads)
    # Kept anyway, the recompute rotates the kept q a second time and the gradients move.
    apply_selective_recompute(model, SelectiveRecompute((*keep, q_o), 4, 0, 0.0))
    rotated_twice, _ = _step(model, seed=4)
    assert not all(torch.equal(rotated_twice[n], full_grads[n]) for n in full_grads)


@gpu_test_main(exact_world_size=1, prefix="selective_recompute", partial_state=False)
def run(ctx) -> dict:
    patch_peft_lora_linear_forward()
    flash_kernel(_flash_attention())  # imported at load in a run, before the meter routes FA4's forward
    patch_fa4_forward_op()
    checks: dict[str, bool] = {}
    costs = _measured_costs(_model())
    record_check(
        checks, "meter_prices_matmuls", lambda: test_the_meter_prices_every_matmul_class_from_cuda_events(costs)
    )
    record_check(
        checks,
        "kept_outputs",
        lambda: test_kept_outputs_skip_their_recompute_hold_their_bytes_and_keep_the_gradients(costs),
    )
    record_check(checks, "flash_attention_kept", test_the_flash_kernel_is_a_class_kept_bitwise)
    record_check(checks, "liger_rope_unseen_write", test_liger_rope_writes_q_and_k_unseen_so_neither_class_is_kept)
    return {"checks": checks}


if __name__ == "__main__":
    run()
