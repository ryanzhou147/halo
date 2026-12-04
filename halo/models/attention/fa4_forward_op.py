"""flash-attn-4's forward kernel call as the dispatcher op ``halo::flash_attn_cute_fwd``, so a dispatch mode sees it
as it sees FA3's registered forward: selective recompute prices its output and log-sum-exp, and a checkpoint keeps
them."""

from __future__ import annotations

import functools
import inspect
import logging
import sys
from collections.abc import Callable

import torch

from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

FA4_FORWARD_OP = "halo::flash_attn_cute_fwd"
# The forward arguments the op carries after q, k and v; a call that sets any other one off its default runs FA4's own
# forward (score and mask mods, block sparsity, paged or gathered keys, preallocated outputs, MLA's qv, tuned tiles).
_CARRIED = (
    "cu_seqlens_q",
    "cu_seqlens_k",
    "seqused_q",
    "seqused_k",
    "max_seqlen_q",
    "max_seqlen_k",
    "min_seqlen_k",
    "softmax_scale",
    "causal",
    "softcap",
    "window_size_left",
    "window_size_right",
    "learnable_sink",
    "num_splits",
    "pack_gqa",
)


def _register_forward_op(original: Callable) -> Callable:
    @torch.library.custom_op(FA4_FORWARD_OP, mutates_args=())
    def forward(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens_q: torch.Tensor | None,
        cu_seqlens_k: torch.Tensor | None,
        seqused_q: torch.Tensor | None,
        seqused_k: torch.Tensor | None,
        max_seqlen_q: int | None,
        max_seqlen_k: int | None,
        min_seqlen_k: int | None,
        softmax_scale: float | None,
        causal: bool,
        softcap: float | None,
        window_size_left: int | None,
        window_size_right: int | None,
        learnable_sink: torch.Tensor | None,
        num_splits: int,
        pack_gqa: bool | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        values = (cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k, max_seqlen_q, max_seqlen_k, min_seqlen_k)
        values += (softmax_scale, causal, softcap, window_size_left, window_size_right, learnable_sink)
        carried = dict(zip(_CARRIED, (*values, num_splits, pack_gqa), strict=True))
        # A routed call needs the lse, which FA4 allocates for an input that requires grad or for return_lse alike.
        out, lse, *_ = original(q, k, v, return_lse=True, **carried)
        return out, lse

    return forward


def _routed(original: Callable, op: Callable) -> Callable:
    defaults = {name: parameter.default for name, parameter in inspect.signature(original).parameters.items()}

    # wraps also carries FA4's compile_cache, which FA4 reads off the name its forward is called by.
    @functools.wraps(original)
    def routed(q, k, v, *args, **kwargs):
        requires_grad = any(t is not None and t.requires_grad for t in (q, k, v, kwargs.get("learnable_sink")))
        off_default = [
            name
            for name, value in kwargs.items()
            if name not in _CARRIED
            and name != "return_lse"
            and not (value is defaults[name] or (not isinstance(value, torch.Tensor) and value == defaults[name]))
        ]
        # Grad mode is off inside FlashAttnFunc's forward; elsewhere the op, with no autograd formula, does not run.
        # Compiled, FA4 traces its own fake path, which the op has none of.
        if (
            args
            or off_default
            or q is None
            or k is None
            or torch.is_grad_enabled()
            or torch.compiler.is_compiling()
            or not (requires_grad or kwargs.get("return_lse", False))
        ):
            return original(q, k, v, *args, **kwargs)
        out, lse = op(q, k, v, *(kwargs.get(name, defaults[name]) for name in _CARRIED))
        return out, lse, None, None, None

    routed.halo_forward_op = True
    return routed


def patch_fa4_forward_op() -> bool:
    """Route FA4's training forward calls through :data:`FA4_FORWARD_OP`, once per process; False where the run never
    imported FA4, as importing it here would load a flash package mid-run. The kernel, its arguments and its outputs
    are FA4's own, so losses and gradients do not move."""
    interface = sys.modules.get("flash_attn.cute.interface")
    if interface is None:
        return False
    if getattr(interface._flash_attn_fwd, "halo_forward_op", False):
        return True
    interface._flash_attn_fwd = _routed(interface._flash_attn_fwd, _register_forward_op(interface._flash_attn_fwd))
    if is_global_main_process():
        logger.info(f"FA4's training forward runs as the dispatcher op {FA4_FORWARD_OP}")
    return True
