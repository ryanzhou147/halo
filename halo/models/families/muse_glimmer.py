"""Muse Glimmer's forwards on Halo's kernels behind ``HALO_GLIMMER_KERNELS``: the ``(1 + w)`` and weightless RMS norms on
the norm of ``gated_residual.py``, the text MLP's ``act(gate) * up`` on the fused GLU kernel, and a frozen head's training
loss in checkpointed token chunks. Upstream's forward is the reference and the fallback."""

from __future__ import annotations

import functools
import logging

import torch
from torch import nn
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.env import env_flag
from halo.kernels.fused_glu import resolve_fused_glu_mul
from halo.kernels.gated_residual import grouped_rms_norm
from halo.kernels.logprobs import (
    LABEL_IGNORE_INDEX,
    chunked_token_sum,
    cross_entropy_sum,
    logit_chunk_rows,
    shift_labels_left,
)
from halo.log import warn_once
from halo.models.forward_capture import capturing_forward_outputs
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.head_transform import resolve_head_transform
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_FORWARD_ATTR = "_halo_glimmer_kernels"
# The reason of a call off CUDA or empty: expected, so never logged.
_EXPECTED_FALLBACK = "off CUDA or empty input"
_warned_fallbacks: set[str] = set()
# The weightless norm's ``(1 + w)`` factor, one zero vector per device, dtype and width.
_zero_weights: dict[tuple, torch.Tensor] = {}
# The fused ``act(gate) * up`` a text MLP resolved for its activation, latched on the module at its first call.
_GLU_ATTR = "_halo_glimmer_glu"
# The head transform a causal LM resolved, latched on the module: its verification builds a meta-device shell.
_HEAD_ATTR = "_halo_glimmer_head_transform"
_CAUSAL_LM_PARAMETERS = (
    "self",
    "input_ids",
    "pixel_values",
    "image_grid_thw",
    "pixel_values_videos",
    "video_grid_thw",
    "attention_mask",
    "position_ids",
    "cache",
    "inputs_embeds",
    "labels",
    "use_cache",
    "logits_to_keep",
    "mm_encoder_outputs",
    "kwargs",
)


def uses_glimmer_kernels() -> bool:
    """Read per call, so a test or an A/B toggles without reinstalling."""
    return env_flag("HALO_GLIMMER_KERNELS", True)


def _unfusable_reason(module: nn.Module, x: torch.Tensor) -> str | None:
    # A DTensor parameter is a subclass of Tensor: a sharded weight runs upstream's forward.
    weight = getattr(module, "weight", None)
    if weight is not None and type(weight) is not nn.Parameter:
        return "a norm weight that is not a plain tensor, as a sharded DTensor is"
    if not x.is_cuda or x.numel() == 0:
        return _EXPECTED_FALLBACK
    if x.dtype not in _SUPPORTED_DTYPES:
        return f"input dtype {x.dtype} (bf16, fp16 or fp32)"
    return None


def _is_fusable(module: nn.Module, x: torch.Tensor) -> bool:
    """The knob is on and ``x`` is a non-empty CUDA bf16, fp16 or fp32 tensor through a norm with a plain weight. Any
    other call by the knob logs its reason once on rank 0. Upstream's norm computes in fp32 under any autocast and returns
    ``x``'s dtype, as the kernel does, and a hook fires around either forward."""
    if not uses_glimmer_kernels():
        return False
    reason = _unfusable_reason(module, x)
    if reason is None:
        return True
    if reason != _EXPECTED_FALLBACK and is_global_main_process():
        warn_once(logger, _warned_fallbacks, reason, "Muse Glimmer's RMS norms run upstream's forward on %s.", reason)
    return False


def _zero_weight(x: torch.Tensor) -> torch.Tensor:
    key = (x.device, x.dtype, x.shape[-1])
    if key not in _zero_weights:
        _zero_weights[key] = torch.zeros(x.shape[-1], device=x.device, dtype=x.dtype)
    return _zero_weights[key]


def _norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Per row of the last dimension. The attention's ``[B, H, T, D]`` view of ``[B, T, H, D]`` storage runs on that
    storage without a copy and comes back as the same view, the strides upstream's elementwise form returns."""
    if x.dim() == 4 and not x.is_contiguous() and x.transpose(1, 2).is_contiguous():
        return _norm(x.transpose(1, 2), weight, eps).transpose(1, 2)
    return grouped_rms_norm(x.reshape(-1, x.shape[-1]), weight, eps, 1).view(x.shape)


def _build_centered_forward(original):
    @functools.wraps(original)
    def forward(self, x):
        if not _is_fusable(self, x):
            return original(self, x)
        return _norm(x, self.weight, self.eps)

    setattr(forward, _FORWARD_ATTR, True)
    return forward


def _build_weightless_forward(original):
    @functools.wraps(original)
    def forward(self, hidden_states):
        # A scaled norm multiplies by ``w``, not ``(1 + w)``: only the weightless norms run on the kernel.
        if self.with_scale or not _is_fusable(self, hidden_states):
            return original(self, hidden_states)
        return _norm(hidden_states, _zero_weight(hidden_states), self.eps)

    setattr(forward, _FORWARD_ATTR, True)
    return forward


def _glu_combine(mlp: nn.Module):
    if _GLU_ATTR not in mlp.__dict__:
        mlp.__dict__[_GLU_ATTR] = resolve_fused_glu_mul(mlp.act_fn)
    return mlp.__dict__[_GLU_ATTR]


def _build_mlp_forward(original):
    @functools.wraps(original)
    def forward(self, x):
        combine = _glu_combine(self)
        if combine is None or not uses_glimmer_kernels() or not x.is_cuda:
            return original(self, x)
        return self.down_proj(combine(self.gate_proj(x), self.up_proj(x)))

    setattr(forward, _FORWARD_ATTR, True)
    return forward


def _chunk_cross_entropy(head: nn.Module, transform, hidden: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return cross_entropy_sum(transform.project(head, hidden), targets)


def _build_causal_lm_forward(original):
    @functools.wraps(original)
    def forward(self, *args, labels=None, **kwargs):
        """A training forward with labels through a frozen head: upstream's forward at one kept position, then its loss
        from the backbone's hidden states in checkpointed chunks, the head transform and fp32 cross-entropy upstream's
        applies per chunk, normalized as its loss function is. Any other forward is upstream's."""
        # A trained head keeps upstream's one-GEMM weight gradient, which chunked bf16 GEMMs would sum differently.
        if (
            args
            or labels is None
            or not self.training
            or not torch.is_grad_enabled()
            or not uses_glimmer_kernels()
            or self.lm_head.weight.requires_grad
        ):
            return original(self, *args, labels=labels, **kwargs)
        num_items_in_batch = kwargs.pop("num_items_in_batch", None)
        kwargs["logits_to_keep"] = 1
        with capturing_forward_outputs(self.model, lambda out: out.last_hidden_state) as captured:
            outputs = original(self, labels=None, **kwargs)
        if len(captured) != 1:
            raise RuntimeError(f"The chunked head loss expects one backbone forward; it ran {len(captured)}.")
        if _HEAD_ATTR not in self.__dict__:
            self.__dict__[_HEAD_ATTR] = resolve_head_transform(self)
        targets = shift_labels_left(labels.to(captured[0].device)).flatten()
        hidden = captured[0].flatten(0, 1)
        score = functools.partial(_chunk_cross_entropy, self.lm_head, self.__dict__[_HEAD_ATTR])
        total = chunked_token_sum(score, hidden, targets, logit_chunk_rows(self.lm_head.out_features))
        count = num_items_in_batch if num_items_in_batch is not None else (targets != LABEL_IGNORE_INDEX).sum()
        # Item writes: an attribute write leaves the dict entry that items(), to_tuple() and AMP rebuilds read.
        outputs["loss"] = total / count
        outputs["logits"] = None
        return outputs

    setattr(forward, _FORWARD_ATTR, True)
    return forward


def apply_muse_glimmer_patches() -> None:
    """Idempotent. Replace the text decoder's centered norm, the weightless norm, the text MLP and the causal LM's
    training loss with the kernel forwards that fall back to upstream's; a moved upstream signature raises."""
    patches = (
        (modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm, ("self", "x"), _build_centered_forward),
        (modeling_muse_glimmer.MuseGlimmerRMSNorm, ("self", "hidden_states"), _build_weightless_forward),
        (modeling_muse_glimmer.MuseGlimmerTextMLP, ("self", "x"), _build_mlp_forward),
        (modeling_muse_glimmer.MuseGlimmerForConditionalGeneration, _CAUSAL_LM_PARAMETERS, _build_causal_lm_forward),
    )
    for norm_cls, parameters, build in patches:
        if getattr(norm_cls.forward, _FORWARD_ATTR, False):
            continue
        verify_upstream_parameters(norm_cls.forward, parameters, "apply_muse_glimmer_patches")
        patch_layer_forward(norm_cls, build(norm_cls.forward))
    register_kernel_warmup(warm_muse_glimmer_kernels)


def _warm_layouts(model: nn.Module) -> set[tuple]:
    """``(device, input dtype, weight dtype, width, eps)`` of each CUDA norm call of ``model``'s text decoder layers: the
    four centered norms and the weightless embedding norm at the hidden width and the q/k norm at the head width, the
    input in the norm weights' dtype, which no quantization touches.

    shortcut: a run whose activations differ from its norm weights' dtype (fp32 masters under FSDP2's bf16
    param_dtype, QLoRA's fp32 norms) compiles its kernel variant in step 1; warm from the run's compute dtype when
    such a run takes this row."""
    layouts = set()
    for layer in model.modules():
        if not isinstance(layer, modeling_muse_glimmer.MuseGlimmerTextDecoderLayer):
            continue
        attention = layer.self_attn
        dtype = layer.input_layernorm.weight.dtype
        if dtype not in _SUPPORTED_DTYPES or not layer.input_layernorm.weight.is_cuda:
            continue
        layouts.add((layer.input_layernorm.weight.device, dtype, dtype, layer.hidden_size, attention.qk_norm.eps))
        for norm in (
            layer.input_layernorm,
            layer.post_attention_layernorm,
            layer.pre_feedforward_layernorm,
            layer.post_feedforward_layernorm,
        ):
            layouts.add((norm.weight.device, dtype, norm.weight.dtype, norm.weight.numel(), norm.eps))
        layouts.add((layer.input_layernorm.weight.device, dtype, dtype, attention.head_dim, attention.qk_norm.eps))
    return layouts


def warm_muse_glimmer_kernels(model: nn.Module) -> None:
    """Compile the norm kernel forward and backward for each layout :func:`_warm_layouts` finds, so no step compiles
    one. Rank-local, no collective; a no-op with the knob off."""
    if not uses_glimmer_kernels() or not torch.cuda.is_available():
        return
    for device, dtype, weight_dtype, width, eps in sorted(_warm_layouts(model), key=str):
        x = torch.zeros(1, width, device=device, dtype=dtype, requires_grad=True)
        weight = torch.zeros(width, device=device, dtype=weight_dtype, requires_grad=True)
        out = grouped_rms_norm(x, weight, eps, 1)
        torch.autograd.grad(out, (x, weight), torch.ones_like(out))
    mlps = {
        (
            layer.input_layernorm.weight.device,
            layer.input_layernorm.weight.dtype,
            layer.mlp.intermediate_size,
        ): layer.mlp
        for layer in model.modules()
        if isinstance(layer, modeling_muse_glimmer.MuseGlimmerTextDecoderLayer)
        and layer.input_layernorm.weight.is_cuda
    }
    for (device, dtype, width), mlp in sorted(mlps.items(), key=lambda item: str(item[0])):
        combine = _glu_combine(mlp)
        if combine is None or dtype not in _SUPPORTED_DTYPES:
            continue
        gate, up = (torch.zeros(1, width, device=device, dtype=dtype, requires_grad=True) for _ in range(2))
        out = combine(gate, up)
        torch.autograd.grad(out, (gate, up), torch.ones_like(out))
