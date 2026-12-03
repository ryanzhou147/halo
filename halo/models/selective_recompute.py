"""Selective recompute: the matmul outputs a checkpointed layer keeps from its forward, so its backward recompute skips
those matmuls. A matmul class is its operand widths; :class:`RecomputeMeter` prices each class in one recompute."""

from __future__ import annotations

import functools
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.checkpoint import CheckpointPolicy, create_selective_checkpoint_contexts

from halo.models.gradient_checkpointing import in_backward_pass

MATMUL_OPS = frozenset({torch.ops.aten.mm.default, torch.ops.aten.addmm.default})
# Rows per fingerprint chunk: bounds the int64 products of a step-3 output (a 19,968-wide row is 156 KiB of them).
_FINGERPRINT_ROWS = 1024
# The integer type of each element width, so a checksum weighs elements, not their bytes.
_SAME_WIDTH_INTS = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}

MatmulKey = tuple[int, int]


@dataclass(frozen=True)
class MatmulCost:
    """One matmul class in one layer: the seconds its recompute calls take, and the bytes its forward calls' outputs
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


def matmul_key(op, args: Sequence) -> MatmulKey:
    """The (inner, output) widths: with the row count fixed they set a class's recompute time per output byte."""
    a, b = (args[1], args[2]) if op is torch.ops.aten.addmm.default else (args[0], args[1])
    return int(a.shape[-1]), int(b.shape[-1])


class MatmulMeter(TorchDispatchMode):
    """Times each mm/addmm dispatched under it, with CUDA events on a GPU (one sync, in :meth:`costs`). With ``watch``
    it times nothing and instead holds each output and its fingerprint until :meth:`take_watched`."""

    def __init__(self, watch: bool = False):
        super().__init__()
        self._calls: list[tuple[MatmulKey, int, float | tuple[torch.cuda.Event, torch.cuda.Event]]] = []
        self._watched: list[tuple[MatmulKey, torch.Tensor, torch.Tensor]] | None = [] if watch else None

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func not in MATMUL_OPS:
            return func(*args, **kwargs)
        if self._watched is not None:
            # A watched forward is priced by the bytes it holds, never by its time.
            out, timing = func(*args, **kwargs), 0.0
        elif args[-1].is_cuda:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            out = func(*args, **kwargs)
            end.record()
            timing = (start, end)
        else:
            began = time.perf_counter()
            out = func(*args, **kwargs)
            timing = time.perf_counter() - began
        key = matmul_key(func, args)
        self._calls.append((key, out.nbytes, timing))
        if self._watched is not None:
            self._watched.append((key, out, _fingerprint(out)))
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
    """Meters the matmuls of each forward and backward recompute of ``layers`` until :meth:`close`. Under early stop a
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
    """The checkpoint ``context_fn`` that keeps the outputs of the matmul classes in ``keys`` from the forward."""

    def policy(ctx, op, *args, **kwargs):
        if op in MATMUL_OPS and matmul_key(op, args) in keys:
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
