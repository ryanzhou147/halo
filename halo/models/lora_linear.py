"""PEFT's LoRA ``Linear`` forward with the B projection, its scaling and the residual add in one ``addmm``
(``HALO_LORA_ADDMM``): a copy and a GEMM epilogue over the output plane, where upstream runs a GEMM, a scale and an add."""

from __future__ import annotations

import functools

import torch
from peft.tuners.lora.layer import VARIANT_KWARG_KEYS
from peft.tuners.lora.layer import Linear as LoraLinear

from halo.env import env_flag
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import verify_upstream_parameters


def _serves(layer: LoraLinear, kwargs: dict) -> bool:
    """Vanilla adapters in the base layer's dtype, with nothing upstream's other branches handle. Inside a forward
    FSDP2 unshards the weights, TP refuses LoRA, and an FSDP v1 unit around the B projection is left to upstream."""
    if layer.disable_adapters or layer.merged or kwargs.get("adapter_names") is not None:
        return False
    if any(kwargs.get(key) is not None for key in VARIANT_KWARG_KEYS):
        return False
    base_dtype = layer.get_base_layer().weight.dtype
    for adapter in layer.active_adapters:
        if adapter not in layer.lora_A:
            continue
        if type(layer.lora_B[adapter]) is not torch.nn.Linear:  # FSDP v1 wraps it as a unit holding its weight in-call
            return False
        a, b = layer.lora_A[adapter].weight, layer.lora_B[adapter].weight
        if adapter in layer.lora_variant or layer.lora_B[adapter].bias is not None:
            return False
        if not a.dtype == b.dtype == base_dtype:
            return False
    return True


def _addmm_forward(layer: LoraLinear, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
    """Upstream's vanilla branch, the base layer then each adapter's dropout and A projection in its order, so the
    dropout draws the same masks; ``result + B(h) * scaling`` becomes ``addmm(result, h, Bᵀ, alpha=scaling)``."""
    kwargs.pop("adapter_names", None)
    for key in VARIANT_KWARG_KEYS:
        kwargs.pop(key, None)
    result = layer.base_layer(x, *args, **kwargs)
    shape = result.shape
    for adapter in layer.active_adapters:
        if adapter not in layer.lora_A:
            continue
        lora_a = layer.lora_A[adapter]
        h = lora_a(layer.lora_dropout[adapter](layer._cast_input_dtype(x, lora_a.weight.dtype)))
        result = torch.addmm(
            result.reshape(-1, shape[-1]),
            h.reshape(-1, h.shape[-1]),
            layer.lora_B[adapter].weight.t(),
            alpha=layer.scaling[adapter],
        ).view(shape)
    return result


def patch_peft_lora_linear_forward() -> None:
    """Idempotent: route ``peft``'s LoRA ``Linear.forward`` through :func:`_addmm_forward` where it serves the call,
    read per call so the knob can be set after load, else through upstream's forward."""
    upstream = LoraLinear.forward
    if getattr(upstream, "halo_lora_addmm", False):
        return
    verify_upstream_parameters(upstream, ("self", "x", "args", "kwargs"), "patch_peft_lora_linear_forward")

    @functools.wraps(upstream)
    def forward(self, x, *args, **kwargs):
        # A served call has no adapter_names, the one thing upstream's argument check reads.
        if env_flag("HALO_LORA_ADDMM", True) and _serves(self, kwargs):
            return _addmm_forward(self, x, *args, **kwargs)
        return upstream(self, x, *args, **kwargs)

    forward.halo_lora_addmm = True
    patch_layer_forward(LoraLinear, forward)
