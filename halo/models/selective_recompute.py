"""Selective recompute: the matmul and attention outputs a checkpointed layer keeps from its forward, so its backward
recompute skips those ops. A matmul class is its operand widths, the attention kernel one class of its own;
:class:`RecomputeMeter` prices each class in one recompute."""

from __future__ import annotations

import functools
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import torch
from torch.utils import _pytree as pytree
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.checkpoint import CheckpointPolicy, create_selective_checkpoint_contexts

from halo.models.attention.fa4_forward_op import FA4_FORWARD_OP
from halo.models.gradient_checkpointing import in_backward_pass

MATMUL_OPS = frozenset({torch.ops.aten.mm.default, torch.ops.aten.addmm.default})
# The attention kernels' forward ops by registered name, as each build registers its own. Kept, the output and its
# log-sum-exp skip the kernel, the costliest op of a long row's recompute, for a few bytes per token.
ATTENTION_OPS = frozenset(
    {
        "flash_attn_3::_flash_attn_forward",
        "flash_attn::_flash_attn_forward",
        "flash_attn::_flash_attn_varlen_forward",
        "aten::_scaled_dot_product_flash_attention",
        "aten::_scaled_dot_product_flash_attention_for_cpu",
        "aten::_scaled_dot_product_efficient_attention",
        "aten::_scaled_dot_product_cudnn_attention",
        FA4_FORWARD_OP,
    }
)
# An unwindowed attention class's first width; a windowed one's is minus its window. No matmul's is 0 or below.
ATTENTION_INNER = 0
# Rows per fingerprint chunk: bounds the int64 products of a step-3 output (a 19,968-wide row is 156 KiB of them).
_FINGERPRINT_ROWS = 1024
# The integer type of each element width, so a checksum weighs elements, not their bytes.
_SAME_WIDTH_INTS = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}

MatmulKey = tuple[int, int]


@dataclass(frozen=True)
class MatmulCost:
    """One priced class in one layer: the seconds its recompute calls take, and the bytes its forward calls' outputs
    hold, which a kept class keeps whether or not the recompute reaches them."""

    key: MatmulKey
    seconds: float
    nbytes: int


def _fingerprint(out: torch.Tensor) -> torch.Tensor:
    """Per-row sums of ``out``'s elements, read as integers of their width and weighted by column, in exact integer
    arithmetic (no autocast, no rounding): a later write that changes one element always changes its row's sum."""
    rows = out.detach().reshape(-1, out.shape[-1]).contiguous().view(_SAME_WIDTH_INTS[out.element_size()])
    weights = torch.arange(1, rows.shape[-1] + 1, device=out.device, dtype=torch.int64)
    return torch.cat([(chunk * weights).sum(-1) for chunk in rows.split(_FINGERPRINT_ROWS)])


def _schema_argument(op: torch._ops.OpOverload, args: Sequence, kwargs: dict, name: str):
    """The call's ``name`` argument by schema position or keyword, its schema default when unset, None for an op
    without one."""
    for index, argument in enumerate(op._schema.arguments):
        if argument.name == name:
            return args[index] if index < len(args) else kwargs.get(name, argument.default_value)
    return None


def op_key(op, args: Sequence, kwargs: dict) -> MatmulKey | None:
    """A priced op's class, or None: a matmul's (inner, output) widths, which with the row count fixed set its
    recompute time per output byte; an attention kernel's (0, value width), or (-window, value width) for a call with a
    left window, so a hybrid's sliding and full layers price apart (FA2, FA3 and FA4 spell no window None or below 0).
    An attention call that draws dropout is never priced: kept, its recompute would skip the draw and shift every later
    dropout's random numbers."""
    if op in MATMUL_OPS:
        a, b = (args[1], args[2]) if op is torch.ops.aten.addmm.default else (args[0], args[1])
        return int(a.shape[-1]), int(b.shape[-1])
    if (
        isinstance(op, torch._ops.OpOverload)
        and op.name() in ATTENTION_OPS
        and not _schema_argument(op, args, kwargs, "dropout_p")
    ):
        window = _schema_argument(op, args, kwargs, "window_size_left")
        return ATTENTION_INNER - max(window or 0, 0), int(args[2].shape[-1])
    return None


class MatmulMeter(TorchDispatchMode):
    """Times each priced op dispatched under it, with CUDA events on a GPU (one sync, in :meth:`costs`), and counts the
    bytes of its tensor outputs. With ``watch`` it times nothing and holds each output and its fingerprint until
    :meth:`take_watched`."""

    def __init__(self, watch: bool = False):
        super().__init__()
        self._calls: list[tuple[MatmulKey, int, float | tuple[torch.cuda.Event, torch.cuda.Event]]] = []
        self._watched: list[tuple[MatmulKey, torch.Tensor, torch.Tensor]] | None = [] if watch else None

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        key = op_key(func, args, kwargs)
        if key is None:
            return func(*args, **kwargs)
        if self._watched is not None:
            # A watched forward is priced by the bytes it holds, never by its time.
            out, timing = func(*args, **kwargs), 0.0
        elif args[0].is_cuda:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            out = func(*args, **kwargs)
            end.record()
            timing = (start, end)
        else:
            began = time.perf_counter()
            out = func(*args, **kwargs)
            timing = time.perf_counter() - began
        tensors = [leaf for leaf in pytree.tree_leaves(out) if isinstance(leaf, torch.Tensor)]
        self._calls.append((key, sum(tensor.nbytes for tensor in tensors), timing))
        if self._watched is not None:
            self._watched.extend(
                (key, tensor, _fingerprint(tensor)) for tensor in tensors if tensor.dim() and tensor.numel()
            )
        return out

    def take_watched(self) -> list[tuple[MatmulKey, torch.Tensor, torch.Tensor]]:
        watched, self._watched = self._watched, []
        return watched

    def costs(self, runs: int) -> tuple[MatmulCost, ...]:
        """Each class's per-layer cost: its totals over the ``runs`` layer runs the meter timed.
        shortcut: one mean for every layer, where a hybrid's layer types run different matmuls; price layer types
        apart when a hybrid row's plan overruns its prediction."""
        if self._calls and torch.cuda.is_available():
            torch.cuda.synchronize()
        seconds: dict[MatmulKey, float] = {}
        nbytes: dict[MatmulKey, int] = {}
        for key, size, timing in self._calls:
            elapsed = timing if isinstance(timing, float) else timing[0].elapsed_time(timing[1]) / 1e3
            seconds[key] = seconds.get(key, 0.0) + elapsed
            nbytes[key] = nbytes.get(key, 0) + size
        return tuple(MatmulCost(key, seconds[key] / runs, nbytes[key] // runs) for key in sorted(seconds))


def wrap_checkpoint_functions(layers: Iterable[torch.nn.Module], around: Callable) -> Callable[[], None]:
    """Run each layer's checkpointed function as ``around(function, *args, **kwargs)``, in the forward and in the
    recompute, until the returned call restores the installed checkpoint functions. ``functools.wraps`` keeps the
    scoped marker and the ``__wrapped__`` chain to the ``partial`` transformers installs."""
    installed = {layer: layer._gradient_checkpointing_func for layer in layers}

    def routed(checkpoint: Callable) -> Callable:
        @functools.wraps(checkpoint)
        def through(function: Callable, *args, **kwargs):
            return checkpoint(functools.partial(around, function), *args, **kwargs)

        return through

    for layer, checkpoint in installed.items():
        layer._gradient_checkpointing_func = routed(checkpoint)

    def restore() -> None:
        for layer, checkpoint in installed.items():
            layer._gradient_checkpointing_func = checkpoint

    return restore


class RecomputeMeter:
    """Meters the priced ops of each forward and backward recompute of ``layers`` until :meth:`close`. Under early stop a
    recompute ends at the layer's last saved tensor, so a matmul past it saves no time if kept. A class whose output a
    write autograd does not see changes before its layer's forward ends (Liger's in-place RoPE on q and k) is priced at
    no time: kept, its recompute would read the changed values. Each forward holds its matmul outputs to its end."""

    def __init__(self, layers: Sequence[torch.nn.Module]):
        self._forward, self._recompute = MatmulMeter(watch=True), MatmulMeter()
        self._forwards = self._recomputes = 0
        self._changed: dict[MatmulKey, torch.Tensor] = {}
        self._restore = wrap_checkpoint_functions(layers, self._metered)

    def close(self) -> tuple[MatmulCost, ...]:
        """Restore the checkpoint functions; each class's cost in one layer, none when nothing recomputed."""
        self._restore()
        if not self._recomputes:
            return ()
        recomputed = {cost.key: cost.seconds for cost in self._recompute.costs(self._recomputes)}
        changed = {key for key, flag in self._changed.items() if bool(flag)}
        return tuple(
            MatmulCost(cost.key, 0.0 if cost.key in changed else recomputed.get(cost.key, 0.0), cost.nbytes)
            for cost in self._forward.costs(self._forwards)
        )

    def _metered(self, function: Callable, *args, **kwargs):
        if in_backward_pass():
            self._recomputes += 1
            with self._recompute:
                return function(*args, **kwargs)
        self._forwards += 1
        with self._forward:
            output = function(*args, **kwargs)
        for key, out, before in self._forward.take_watched():
            self._changed[key] = self._changed.get(key, False) | torch.ne(_fingerprint(out), before).any()
        return output


def build_selective_context_fn(keys: frozenset[MatmulKey]) -> Callable:
    """The checkpoint ``context_fn`` that keeps the outputs of the classes in ``keys`` from the forward."""

    def policy(ctx, op, *args, **kwargs):
        if op_key(op, args, kwargs) in keys:
            return CheckpointPolicy.MUST_SAVE
        return CheckpointPolicy.PREFER_RECOMPUTE

    return functools.partial(create_selective_checkpoint_contexts, policy)


def install_selective_checkpoint(layer: torch.nn.Module, context_fn: Callable | None) -> None:
    """Idempotent: ``layer`` checkpoints through the function installed under it with ``context_fn``, or without one
    for None. ``functools.wraps`` keeps the scoped marker and the ``__wrapped__`` chain to the ``partial`` under it."""
    inner = getattr(layer._gradient_checkpointing_func, "selective_inner", layer._gradient_checkpointing_func)
    if context_fn is None:
        layer._gradient_checkpointing_func = inner
        return

    @functools.wraps(inner)
    def selective(function: Callable, *args, **kwargs):
        return inner(function, *args, context_fn=context_fn, **kwargs)

    selective.selective_inner = inner
    layer._gradient_checkpointing_func = selective
