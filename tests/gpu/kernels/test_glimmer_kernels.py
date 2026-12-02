#!/usr/bin/env python
"""Muse Glimmer's RMS norms and MLP combine on their Triton kernels against an fp64 copy of upstream's modules and
upstream's own forwards, forward and backward, then the tiny model with the kernels on and off through LoRA and both
checkpointing modes, and the kernels' compile count after the load-time warm-up."""

import contextlib
import copy
import os
from unittest import mock

import torch
from peft import LoraConfig, get_peft_model
from transformers.models.muse_glimmer import modeling_muse_glimmer as glimmer

from halo.kernels import fused_glu
from halo.kernels import gated_residual as kernels
from halo.kernels.gated_residual import grouped_rms_norm
from halo.models import kernel_warmups
from halo.models.families import muse_glimmer as family
from halo.models.families.muse_glimmer import apply_muse_glimmer_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.tiny_models import TINY_MUSE_GLIMMER_FAMILY

KNOB = "HALO_GLIMMER_KERNELS"
# A kernel output or gradient holds under this or ``STOCK_ERROR_RATIO`` times what upstream's form loses at the same
# dtype against fp64, whichever is larger.
FLOORS = {torch.float32: 2e-6, torch.bfloat16: 2e-3, torch.float16: 5e-4}
STOCK_ERROR_RATIO = 1.5
# What a wrongly computed norm must miss the same bound by.
CONTROL_MARGIN = 10.0
# The release's hidden and head widths, a width off the 512 tile, one past it, and a small odd one.
WIDTHS = (6656, 128, 300, 1100, 70)
ROW_SHAPES = ((1, 1), (2, 19), (1, 130))
MODEL_FP32_GRAD_TOL = 1e-4
MODEL_FP32_LOSS_TOL = 1e-5
# Head-loss chunk rows: the tiny vocabulary would fit any row in one chunk, where the release splits a 4,096-token row
# into seven checkpointed chunks; a prime count also leaves a short last chunk.
CHUNK_ROWS = 7
_KERNEL_FUNCTIONS = (
    kernels._norm_fwd_kernel,
    kernels._norm_bwd_kernel,
    fused_glu._glu_fwd_kernel,
    fused_glu._glu_bwd_kernel,
)


@contextlib.contextmanager
def knob(value: str):
    previous = os.environ.get(KNOB)
    os.environ[KNOB] = value
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(KNOB)
        else:
            os.environ[KNOB] = previous


def _centered(width: int, dtype: torch.dtype, *, trained: bool = True) -> torch.nn.Module:
    torch.manual_seed(width)
    module = glimmer.MuseGlimmerTextCenteredRMSNorm(width, eps=1e-6).cuda()
    with torch.no_grad():
        module.weight.normal_(std=0.3)
    return module.to(dtype).requires_grad_(trained)


def _weightless(dtype: torch.dtype) -> torch.nn.Module:
    return glimmer.MuseGlimmerRMSNorm(eps=1e-6, with_scale=False).cuda().to(dtype)


def _inputs(width: int, rows: tuple[int, int], dtype: torch.dtype) -> torch.Tensor:
    x = torch.randn(*rows, width, generator=torch.Generator(device="cuda").manual_seed(3), device="cuda") * 4
    x[0, 0] = 0  # A row of zeros, as a padded position's state.
    return x.to(dtype)


def _vjp(module: torch.nn.Module, x: torch.Tensor, mode: str):
    """Output, input gradient and parameter gradients of one norm for a fixed cotangent."""
    module = copy.deepcopy(module)
    module.zero_grad()
    x = x.detach().clone().requires_grad_()
    with knob(mode):
        out = module(x)
    cotangent = torch.randn(out.shape, generator=torch.Generator(device="cuda").manual_seed(1), device="cuda")
    out.backward(cotangent.to(out.dtype))
    grads = {name: p.grad for name, p in module.named_parameters() if p.grad is not None}
    return out.detach(), x.grad, grads


def _worst(candidate, reference) -> float:
    out, dx, grads = candidate
    ref_out, ref_dx, ref_grads = reference
    assert grads.keys() == ref_grads.keys()
    pairs = [(out, ref_out), (dx, ref_dx), *((grads[n], ref_grads[n]) for n in grads)]
    return max(fro_rel_err(tensor, ref) for tensor, ref in pairs if ref.norm() > 0)


def _compare(module: torch.nn.Module, x: torch.Tensor) -> tuple[float, float]:
    reference = _vjp(copy.deepcopy(module).double(), x.double(), "0")
    return _worst(_vjp(module, x, "1"), reference), _worst(_vjp(module, x, "0"), reference)


def test_norms_match_fp64_no_worse_than_upstream(dtype):
    for width in WIDTHS:
        for rows in ROW_SHAPES:
            x = _inputs(width, rows, dtype)
            for name, module in (("centered", _centered(width, dtype)), ("weightless", _weightless(dtype))):
                fused, stock = _compare(module, x)
                bound = max(FLOORS[dtype], STOCK_ERROR_RATIO * stock)
                assert fused <= bound, f"{name} W={width} rows={rows} {dtype}: {fused:.2e} > {bound:.2e}"


def test_the_kernel_runs_for_trained_and_frozen_weights():
    for trained in (True, False):
        module = _centered(300, torch.bfloat16, trained=trained)
        with mock.patch.object(family, "grouped_rms_norm", wraps=grouped_rms_norm) as norm:
            _, _, grads = _vjp(module, _inputs(300, (2, 19), torch.bfloat16), "1")
        assert norm.call_count == 1, f"trained={trained}: the kernel did not run"
        assert bool(grads) == trained
        assert all(g.abs().sum() > 0 for g in grads.values()), "a weight gradient is zero"


def test_norms_the_kernel_cannot_serve_run_upstream():
    x = _inputs(300, (2, 19), torch.bfloat16)
    scaled = glimmer.MuseGlimmerRMSNorm(300, eps=1e-6, with_scale=True).cuda().to(torch.bfloat16)
    for name, module, inputs in (
        ("scaled", scaled, x),
        ("cpu", _centered(300, torch.float32).cpu(), x.float().cpu()),
    ):
        with mock.patch.object(family, "grouped_rms_norm", wraps=grouped_rms_norm) as norm, knob("1"):
            module(inputs)
        assert norm.call_count == 0, f"{name}: the kernel ran"
    with mock.patch.object(family, "grouped_rms_norm", wraps=grouped_rms_norm) as norm, knob("0"):
        _centered(300, torch.bfloat16)(x)
    assert norm.call_count == 0, "the knob off ran the kernel"


def test_negative_controls_fail_the_comparison():
    dtype, x = torch.bfloat16, _inputs(300, (2, 19), torch.bfloat16)
    module = _centered(300, dtype)
    reference = _vjp(copy.deepcopy(module).double(), x.double(), "0")
    fused, stock = _compare(module, x)
    bound = max(FLOORS[dtype], STOCK_ERROR_RATIO * stock)
    assert fused <= bound

    def plain_scale(x, weight, eps, streams):  # w where upstream multiplies by (1 + w)
        return grouped_rms_norm(x, weight - 1, eps, streams)

    with mock.patch.object(family, "grouped_rms_norm", plain_scale):
        wrong = _worst(_vjp(module, x, "1"), reference)
    assert wrong > CONTROL_MARGIN * bound, f"a plain weight scale scored {wrong:.2e} against {bound:.2e}"

    def lost_gradients(ctx, grad_out):
        x, weight, _ = ctx.saved_tensors
        return torch.zeros_like(x), torch.zeros_like(weight), None, None

    with mock.patch.object(kernels._GroupedRMSNorm, "backward", lost_gradients):
        broken = _worst(_vjp(module, x, "1"), reference)
    assert broken > CONTROL_MARGIN * bound, f"a lost backward scored {broken:.2e} against {bound:.2e}"


def test_the_attention_view_keeps_upstream_strides():
    """The q/k norm reads ``[B, H, T, D]`` transposed off ``[B, T, H, D]``: the kernel runs on that storage without a
    copy and returns upstream's strides, forward and backward."""
    storage = _inputs(128, (2, 37 * 4), torch.bfloat16).view(2, 37, 4, 128)
    view = storage.transpose(1, 2)
    module = _weightless(torch.bfloat16)
    fused = _vjp(module, view, "1")
    stock = _vjp(module, view, "0")
    with knob("1"):
        fused_out = module(view)
    with knob("0"):
        stock_out = module(view)
    assert fused_out.stride() == stock_out.stride(), (fused_out.stride(), stock_out.stride())
    assert fro_rel_err(fused[0], stock[0]) < FLOORS[torch.bfloat16]
    assert fro_rel_err(fused[1], stock[1]) < FLOORS[torch.bfloat16]


def test_runs_repeat_bitwise():
    module, x = _centered(6656, torch.bfloat16), _inputs(6656, (2, 130), torch.bfloat16)
    first, second = _vjp(module, x, "1"), _vjp(module, x, "1")
    assert torch.equal(first[0], second[0]) and torch.equal(first[1], second[1])
    assert all(torch.equal(first[2][name], second[2][name]) for name in first[2])


def _compiled_binaries() -> int:
    device = torch.cuda.current_device()
    return sum(len(fn.device_caches[device][0]) for fn in _KERNEL_FUNCTIONS)


def _clear_kernel_caches() -> None:
    for fn in _KERNEL_FUNCTIONS:
        fn.device_caches.clear()


def _tiny_model(dtype: torch.dtype) -> torch.nn.Module:
    torch.manual_seed(0)
    model = TINY_MUSE_GLIMMER_FAMILY.build({}).cuda().to(dtype)
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, glimmer.MuseGlimmerTextCenteredRMSNorm):
                module.weight.normal_(std=0.3)
    return model


def _batch(model) -> dict:
    vocab = model.config.get_text_config().vocab_size
    ids = torch.randint(2, vocab, (2, 48), generator=torch.Generator().manual_seed(1)).cuda()
    mask = torch.ones_like(ids)
    mask[0, -9:] = 0
    return {"input_ids": ids, "labels": ids.masked_fill(mask == 0, -100), "attention_mask": mask}


def _layers(model) -> int:
    return sum(isinstance(m, glimmer.MuseGlimmerTextDecoderLayer) for m in model.modules())


def _norm_calls(model, *, recomputed: bool) -> int:
    """Four centered norms and the q and k norms in every text decoder layer, again in its checkpoint's recompute when
    ``recomputed``, and the embedding's weightless norm once."""
    return 6 * _layers(model) * (2 if recomputed else 1) + 1


def _loss_and_grads(model, batch: dict, mode: str, *, recomputed: bool = False):
    """In mode ``1`` every text norm and MLP combine must have run its kernel (again in each checkpoint's recompute
    when ``recomputed``), and a frozen head the chunked loss, so a silent fallback cannot make the modes agree."""
    model.zero_grad()
    with (
        knob(mode),
        mock.patch.object(family, "grouped_rms_norm", wraps=grouped_rms_norm) as norm,
        mock.patch.object(fused_glu._FusedGLU, "apply", wraps=fused_glu._FusedGLU.apply) as glu,
        mock.patch.object(family, "chunked_token_sum", wraps=family.chunked_token_sum) as head_loss,
        mock.patch.object(family, "logit_chunk_rows", lambda _vocab: CHUNK_ROWS),
    ):
        loss = model(use_cache=False, **batch).loss
        loss.backward()
    if mode == "1":
        expected = _norm_calls(model, recomputed=recomputed)
        assert norm.call_count == expected, f"{norm.call_count} of {expected} norm calls used the kernel"
        mlps = _layers(model) * (2 if recomputed else 1)
        assert glu.call_count == mlps, f"{glu.call_count} of {mlps} MLP combines used the kernel"
        frozen_head = not _base(model).lm_head.weight.requires_grad
        assert head_loss.call_count == int(frozen_head), f"chunked head loss ran {head_loss.call_count} times"
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    return loss.item(), grads


def _assert_modes_agree(model, batch: dict, label: str, *, recomputed: bool = False) -> None:
    stock_loss, stock = _loss_and_grads(model, batch, "0")
    loss, grads = _loss_and_grads(model, batch, "1", recomputed=recomputed)
    assert abs(loss - stock_loss) <= MODEL_FP32_LOSS_TOL * abs(stock_loss), (label, loss, stock_loss)
    assert grads.keys() == stock.keys() and grads
    worst = max(fro_rel_err(grads[n], g) for n, g in stock.items() if g.norm() > 0)
    assert worst < MODEL_FP32_GRAD_TOL, f"{label}: {worst:.2e}"


def test_mlp_matches_fp64_no_worse_than_upstream(model):
    for dtype in FLOORS:
        mlp = copy.deepcopy(next(m for m in model.modules() if isinstance(m, glimmer.MuseGlimmerTextMLP))).to(dtype)
        x = _inputs(mlp.hidden_size, (2, 19), dtype)
        fused, stock = _compare(mlp, x)
        bound = max(FLOORS[dtype], STOCK_ERROR_RATIO * stock)
        assert fused <= bound, f"mlp {dtype}: {fused:.2e} > {bound:.2e}"


def _base(model):
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def test_a_training_forward_scores_the_head_in_chunks_and_eval_keeps_the_logits(model):
    """Through a frozen head the chunked loss builds no logits plane: a training forward returns none, in its
    attribute and its dict entry, an eval forward upstream's; a trained head keeps upstream's forward."""
    frozen = copy.deepcopy(model)
    frozen.lm_head.requires_grad_(False)
    batch = _batch(frozen)
    with knob("1"), mock.patch.object(family, "logit_chunk_rows", lambda _vocab: CHUNK_ROWS):
        trained = frozen(use_cache=False, **batch)
        items = frozen(use_cache=False, num_items_in_batch=7, **batch)
        with torch.no_grad():
            evaluated = frozen(use_cache=False, **batch)
        assert model(use_cache=False, **batch).logits is not None, "a trained head ran the chunked loss"
    with knob("0"), torch.no_grad():
        stock = frozen(use_cache=False, **batch)
        stock_items = frozen(use_cache=False, num_items_in_batch=7, **batch)
    assert trained.logits is None and trained["logits"] is None and trained.loss.requires_grad
    assert abs(items.loss.item() - stock_items.loss.item()) <= MODEL_FP32_LOSS_TOL * abs(stock_items.loss.item())
    assert evaluated.logits is not None and evaluated.logits.shape == stock.logits.shape
    assert fro_rel_err(evaluated.logits, stock.logits) < MODEL_FP32_GRAD_TOL
    assert abs(trained.loss.item() - stock.loss.item()) <= MODEL_FP32_LOSS_TOL * abs(stock.loss.item())


def test_model_matches_upstream(model):
    _assert_modes_agree(model, _batch(model), "full")


def test_lora_with_checkpointing_matches_upstream(model, reentrant):
    pattern = (
        r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
    )
    peft_model = get_peft_model(copy.deepcopy(model), LoraConfig(r=4, lora_alpha=8, target_modules=pattern))
    peft_model.base_model.model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": reentrant}
    )
    peft_model.train()
    _assert_modes_agree(peft_model, _batch(peft_model), f"lora reentrant={reentrant}", recomputed=True)


def test_no_compile_after_the_warm_up_for_any_row_count(model):
    for dtype in (torch.bfloat16, torch.float32):
        typed = copy.deepcopy(model).to(dtype)
        _clear_kernel_caches()
        with knob("1"):
            kernel_warmups.warm_registered_kernels(typed)
        warm = _compiled_binaries()
        assert warm > 0, f"{dtype}: the warm-up compiled nothing"
        _loss_and_grads(typed, _batch(typed), "1")
        assert _compiled_binaries() == warm, f"{dtype}: {_compiled_binaries() - warm} binaries compiled after warm-up"


def test_a_removed_warm_up_is_caught_by_the_count(model):
    """Negative control: with no warm-up the first step compiles, so the count above would fail."""
    _clear_kernel_caches()
    _loss_and_grads(model, _batch(model), "1")
    assert _compiled_binaries() > 0


@gpu_test_main(exact_world_size=1, prefix="glimmer_kernels", partial_state=False)
def run(ctx) -> dict:
    apply_muse_glimmer_patches()
    checks: dict[str, bool] = {}
    for dtype in FLOORS:
        record_check(checks, f"matches_fp64[{dtype}]", lambda: test_norms_match_fp64_no_worse_than_upstream(dtype))
    record_check(checks, "trained_and_frozen", test_the_kernel_runs_for_trained_and_frozen_weights)
    record_check(checks, "unserved_norms", test_norms_the_kernel_cannot_serve_run_upstream)
    record_check(checks, "negative_controls", test_negative_controls_fail_the_comparison)
    record_check(checks, "repeatable", test_runs_repeat_bitwise)
    record_check(checks, "attention_view", test_the_attention_view_keeps_upstream_strides)
    model = _tiny_model(torch.float32)
    record_check(checks, "mlp_matches_fp64", lambda: test_mlp_matches_fp64_no_worse_than_upstream(model))
    record_check(
        checks,
        "chunked_head_loss",
        lambda: test_a_training_forward_scores_the_head_in_chunks_and_eval_keeps_the_logits(model),
    )
    record_check(checks, "model", lambda: test_model_matches_upstream(model))
    for reentrant in (True, False):
        record_check(
            checks,
            f"lora_checkpointing[reentrant={reentrant}]",
            lambda: test_lora_with_checkpointing_matches_upstream(model, reentrant),
        )
    record_check(
        checks, "no_compile_after_warm_up", lambda: test_no_compile_after_the_warm_up_for_any_row_count(model)
    )
    record_check(checks, "no_warm_up_compiles_in_a_step", lambda: test_a_removed_warm_up_is_caught_by_the_count(model))
    return {"checks": checks}


if __name__ == "__main__":
    run()
