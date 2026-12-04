#!/usr/bin/env python
"""FA4's forward as the dispatcher op ``halo::flash_attn_cute_fwd``, on a stand-in ``flash_attn.cute.interface`` whose
forward has FA4's parameter names and whose autograd Function calls it as FA4's does: eligible training calls dispatch
the op with the caller's requires_grad, every other call runs FA4's own forward, and selective recompute prices the op
and keeps its outputs bitwise."""

import inspect
import sys
import types

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.checkpoint import checkpoint

from halo.models.attention.fa4_forward_op import FA4_FORWARD_OP, patch_fa4_forward_op
from halo.models.selective_recompute import ATTENTION_INNER, RecomputeMeter, build_selective_context_fn, op_key

BATCH, SEQ, HEADS, HEAD_DIM = 2, 16, 2, 8

_OP_DEFAULTS = {
    **dict.fromkeys(("cu_seqlens_q", "cu_seqlens_k", "seqused_q", "seqused_k", "max_seqlen_q", "max_seqlen_k")),
    **dict.fromkeys(("min_seqlen_k", "softmax_scale", "softcap", "window_size_left", "window_size_right")),
    **{"learnable_sink": None, "pack_gqa": None, "causal": True, "num_splits": 1},
}
calls: list[bool] = []
received: list[dict] = []


def _attention(q, k, v, causal):
    scores = torch.einsum("bqhd,bkhd->bhqk", q, k) * HEAD_DIM**-0.5
    if causal:
        scores = scores.masked_fill(torch.ones(SEQ, SEQ, dtype=torch.bool).triu(1), float("-inf"))
    lse = scores.logsumexp(-1)
    return torch.einsum("bhqk,bkhd->bqhd", (scores - lse.unsqueeze(-1)).exp(), v), lse


def _flash_attn_fwd(
    q,
    k,
    v,
    qv=None,
    cu_seqlens_q=None,
    cu_seqlens_k=None,
    seqused_q=None,
    seqused_k=None,
    max_seqlen_q=None,
    max_seqlen_k=None,
    min_seqlen_k=None,
    softmax_scale=None,
    causal=False,
    softcap=None,
    window_size_left=None,
    window_size_right=None,
    learnable_sink=None,
    num_splits=1,
    pack_gqa=None,
    score_mod=None,
    return_lse=False,
    out=None,
):
    """The stand-in forward: records whether an input required grad and the arguments the op carries."""
    arguments = locals()
    requires_grad = any(t is not None and t.requires_grad for t in (q, k, v, learnable_sink))
    calls.append(requires_grad)
    received.append({name: arguments[name] for name in _OP_DEFAULTS})
    result, lse = _attention(q, k, v, causal)
    return result, lse if requires_grad or return_lse else None, None, None, None


class _FlashAttnFunc(torch.autograd.Function):
    """FA4's FlashAttnFunc in miniature: its forward calls the module's forward by name, keyword by keyword."""

    @staticmethod
    def forward(ctx, q, k, v, causal, score_mod):
        out, lse, *_ = sys.modules["flash_attn.cute.interface"]._flash_attn_fwd(
            q, k, v, qv=None, softmax_scale=None, causal=causal, score_mod=score_mod, return_lse=False
        )
        ctx.save_for_backward(q, k, v)
        ctx.causal = causal
        return out

    @staticmethod
    def backward(ctx, grad):
        q, k, v = (t.detach().requires_grad_() for t in ctx.saved_tensors)
        with torch.enable_grad():
            out, _ = _attention(q, k, v, ctx.causal)
        return (*torch.autograd.grad(out, (q, k, v), grad), None, None)


@pytest.fixture(scope="module")
def interface():
    """One stand-in per process: the op registers once."""
    package, cute, module = (
        types.ModuleType(name) for name in ("flash_attn", "flash_attn.cute", "flash_attn.cute.interface")
    )
    module._flash_attn_fwd = _flash_attn_fwd
    package.cute, cute.interface = cute, module
    saved = {name: sys.modules.get(name) for name in ("flash_attn", "flash_attn.cute", "flash_attn.cute.interface")}
    sys.modules.update({"flash_attn": package, "flash_attn.cute": cute, "flash_attn.cute.interface": module})
    assert patch_fa4_forward_op() and patch_fa4_forward_op()
    yield module
    for name, value in saved.items():
        if value is None:
            sys.modules.pop(name)
        else:
            sys.modules[name] = value


class _OpNames(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.names = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.names.append(func.name())
        return func(*args, **(kwargs or {}))


def _qkv(requires_grad=True):
    generator = torch.Generator().manual_seed(0)
    return [
        torch.randn(BATCH, SEQ, HEADS, HEAD_DIM, generator=generator, requires_grad=requires_grad) for _ in range(3)
    ]


def test_a_training_call_dispatches_the_op_with_its_requires_grad_and_every_other_call_runs_fa4s_own(interface):
    assert interface._flash_attn_fwd.halo_forward_op
    assert inspect.signature(interface._flash_attn_fwd) == inspect.signature(_flash_attn_fwd)
    cases = {
        "training": (_qkv(), None, True),
        "no gradient": (_qkv(requires_grad=False), None, False),
        "score mod": (_qkv(), lambda s, *_: s, False),
    }
    for name, (qkv, score_mod, routed) in cases.items():
        calls.clear()
        with _OpNames() as mode:
            out = _FlashAttnFunc.apply(*qkv, True, score_mod)
        assert (FA4_FORWARD_OP in mode.names) is routed, name
        # The forward sees what its caller's inputs say, through the op too.
        assert calls == [qkv[0].requires_grad], name
        assert torch.equal(out, _attention(*qkv, True)[0]), name


def test_every_carried_argument_reaches_fa4_under_its_own_name(interface):
    """A sliding layer's (2047, 0) window, a varlen call's seqlens and the rest, each off its default and distinct,
    come out of the op as they went into the router."""
    values = {
        "cu_seqlens_q": torch.tensor([0, 7, SEQ], dtype=torch.int32),
        "cu_seqlens_k": torch.tensor([0, 9, SEQ], dtype=torch.int32),
        "seqused_q": torch.tensor([5, 6], dtype=torch.int32),
        "seqused_k": torch.tensor([7, 8], dtype=torch.int32),
        "max_seqlen_q": 11,
        "max_seqlen_k": 12,
        "min_seqlen_k": 3,
        "softmax_scale": 0.25,
        "causal": True,
        "softcap": 1.5,
        "window_size_left": 2047,
        "window_size_right": 0,
        "learnable_sink": torch.arange(HEADS, dtype=torch.float32),
        "num_splits": 2,
        "pack_gqa": True,
    }
    assert values.keys() == _OP_DEFAULTS.keys()
    received.clear()
    with torch.no_grad(), _OpNames() as mode:
        interface._flash_attn_fwd(*_qkv(), **values)
    assert FA4_FORWARD_OP in mode.names and len(received) == 1
    for name, value in values.items():
        got = received[0][name]
        assert torch.equal(got, value) if isinstance(value, torch.Tensor) else got == value, (name, got, value)


@pytest.mark.parametrize(("window", "key"), [(None, (0, HEAD_DIM)), (-1, (0, HEAD_DIM)), (2047, (-2047, HEAD_DIM))])
def test_a_windowed_call_prices_apart_from_an_unwindowed_one(interface, window, key):
    """A hybrid's sliding and full layers cost differently per byte, so their kept outputs are chosen apart."""
    op = torch.ops.halo.flash_attn_cute_fwd.default
    kwargs = {**_OP_DEFAULTS, "window_size_left": window}
    assert op_key(op, tuple(_qkv()), kwargs) == key


def _layer(x, weights):
    q, k, v = (torch.einsum("bshd,de->bshe", x, w) for w in weights)
    return _FlashAttnFunc.apply(q, k, v, True, None).square()


def _grads(context_fn, weights, x):
    for w in weights:
        w.grad = None
    out = checkpoint(_layer, x, weights, use_reentrant=False, context_fn=context_fn)
    out.sum().backward()
    return [w.grad.clone() for w in weights]


def test_selective_recompute_prices_the_op_and_keeps_its_outputs_bitwise(interface):
    generator = torch.Generator().manual_seed(1)
    weights = [torch.randn(HEAD_DIM, HEAD_DIM, generator=generator, requires_grad=True) for _ in range(3)]
    x = torch.randn(BATCH, SEQ, HEADS, HEAD_DIM, generator=generator)
    layer = torch.nn.Module()
    layer._gradient_checkpointing_func = lambda fn, *args, **kwargs: checkpoint(fn, *args, use_reentrant=False)
    meter = RecomputeMeter([layer])
    out = layer._gradient_checkpointing_func(_layer, x, weights)
    out.sum().backward()
    costs = {cost.key: cost for cost in meter.close()}
    key = (ATTENTION_INNER, HEAD_DIM)
    assert costs[key].seconds > 0 and costs[key].nbytes == BATCH * SEQ * HEADS * (HEAD_DIM + 1) * 4, costs
    calls.clear()
    full = _grads(torch.utils.checkpoint.noop_context_fn, weights, x)
    full_calls = len(calls)
    calls.clear()
    kept = _grads(build_selective_context_fn(frozenset({key})), weights, x)
    # The forward runs once where full checkpointing runs it twice, the recompute's call served from the kept outputs.
    assert (full_calls, len(calls)) == (2, 1)
    assert all(torch.equal(a, b) for a, b in zip(full, kept, strict=True))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
