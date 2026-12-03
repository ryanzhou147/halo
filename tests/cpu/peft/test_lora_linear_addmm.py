#!/usr/bin/env python
"""``patch_peft_lora_linear_forward``: a vanilla LoRA ``Linear`` adds its adapter through one addmm, with upstream's
output and gradients in fp32 and its dropout masks, and every call the addmm does not serve runs upstream's forward."""

import pytest
import torch
from peft import LoraConfig, get_peft_model
from peft.tuners.lora.layer import Linear as LoraLinear
from torch.utils._python_dispatch import TorchDispatchMode

from halo.models import lora_linear
from halo.models.lora_linear import patch_peft_lora_linear_forward

KNOB = "HALO_LORA_ADDMM"
LOGGED_REASONS = {
    "lora_bias": "a LoRA bias",
    "dora": "a DoraLinearVariant adapter",
    "fp32_adapters_on_bf16": "torch.float32 adapters on a torch.bfloat16 base",
    "wrapped_lora_b": "a B projection wrapped as Sequential",
}
UNSERVED = (
    "knob_off",
    "lora_bias",
    "dora",
    "merged",
    "disabled",
    "fp32_adapters_on_bf16",
    "adapter_names",
    "wrapped_lora_b",
)


class _Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.up = torch.nn.Linear(32, 48)
        self.down = torch.nn.Linear(48, 16, bias=False)

    def forward(self, x):
        return self.down(torch.nn.functional.gelu(self.up(x)))


class _Ops(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.names: list[str] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.names.append(func.overloadpacket.__name__)
        return func(*args, **(kwargs or {}))


@pytest.fixture
def patched():
    upstream = LoraLinear.forward
    patch_peft_lora_linear_forward()
    yield
    LoraLinear.forward = upstream


def _model(dropout: float = 0.1, **lora):
    torch.manual_seed(0)
    model = get_peft_model(
        _Net(), LoraConfig(r=4, lora_alpha=8, lora_dropout=dropout, target_modules=["up", "down"], **lora)
    )
    for name, p in model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(p, std=0.1)
    return model.train()


def _step(model, seed: int = 3):
    model.zero_grad(set_to_none=True)
    x = torch.randn(2, 5, 32, generator=torch.Generator().manual_seed(0), requires_grad=True)
    torch.manual_seed(seed)  # the dropout masks alone
    out = model(x)
    out.square().sum().backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    return out.detach(), x.grad, grads


def test_the_addmm_forward_matches_upstream_with_dropout_live(patched, monkeypatch):
    model = _model()
    monkeypatch.setenv(KNOB, "0")
    out_up, dx_up, grads_up = _step(model)
    monkeypatch.setenv(KNOB, "1")
    served = []
    real = lora_linear._addmm_forward
    monkeypatch.setattr(lora_linear, "_addmm_forward", lambda *a, **k: served.append(1) or real(*a, **k))
    out, dx, grads = _step(model)
    assert len(served) == 2  # both adapters took the addmm with dropout live
    torch.testing.assert_close(out, out_up, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(dx, dx_up, rtol=1e-5, atol=1e-6)
    assert grads.keys() == grads_up.keys() and any("lora_A" in n for n in grads)
    for name in grads:
        torch.testing.assert_close(grads[name], grads_up[name], rtol=1e-5, atol=1e-6)
    # The dropout is live: another seed draws other masks.
    assert not torch.equal(_step(model, seed=4)[0], out)


def test_the_adapter_output_plane_takes_no_scale_or_add(patched, monkeypatch):
    model = _model(dropout=0.0)
    traced = {}
    for knob in ("1", "0"):
        monkeypatch.setenv(KNOB, knob)
        with _Ops() as ops:
            model(torch.randn(10, 32))
        traced[knob] = ops.names
    # A 2-D input with up's bias makes up's base an addmm; each adapter adds one.
    assert traced["1"].count("addmm") == 3 and "mul" not in traced["1"] and "add" not in traced["1"]
    assert traced["0"].count("addmm") == 1 and traced["0"].count("mul") == 2 and traced["0"].count("add") == 2


@pytest.mark.parametrize("case", UNSERVED)
def test_calls_the_addmm_does_not_serve_run_upstream_and_say_why_once(patched, monkeypatch, caplog, case):
    def refuse(*args, **kwargs):
        raise AssertionError(f"{case}: the addmm path took a call it does not serve")

    monkeypatch.setattr(lora_linear, "_addmm_forward", refuse)
    monkeypatch.setattr(lora_linear, "_warned_fallbacks", set())
    monkeypatch.setenv(KNOB, "0" if case == "knob_off" else "1")
    model = _model(lora_bias=case == "lora_bias", use_dora=case == "dora")
    x = torch.randn(2, 5, 32)
    if case == "wrapped_lora_b":
        for name in ("up", "down"):
            layer = getattr(model.base_model.model, name)
            layer.lora_B["default"] = torch.nn.Sequential(layer.lora_B["default"])
    if case == "merged":
        model.merge_adapter()
    if case == "fp32_adapters_on_bf16":
        model.base_model.model.up.base_layer.to(torch.bfloat16)
        model.base_model.model.down.base_layer.to(torch.bfloat16)
        x = x.to(torch.bfloat16)
    with caplog.at_level("WARNING", logger=lora_linear.__name__):
        for _ in range(2):
            if case == "disabled":
                with model.disable_adapter():
                    model(x)
            elif case == "adapter_names":
                # PEFT takes mixed adapter batches in eval mode only.
                model.eval()(x, adapter_names=["default", "default"])
            else:
                model(x)
    # With the knob off or in PEFT's own branches nothing is logged; any other reason once, for both layers and steps.
    logged = [record.getMessage() for record in caplog.records if record.name == lora_linear.__name__]
    reason = LOGGED_REASONS.get(case)
    assert logged == ([f"HALO_LORA_ADDMM falls back to PEFT's LoRA forward: {reason}."] if reason else []), logged


def test_the_patch_is_idempotent_and_keeps_upstream_reachable(patched):
    once = LoraLinear.forward
    patch_peft_lora_linear_forward()
    assert LoraLinear.forward is once and not getattr(once.__wrapped__, "halo_lora_addmm", False)
    # The negative control: the patched forward does serve a vanilla adapter.
    model = _model(dropout=0.0)
    calls = []
    real = lora_linear._addmm_forward
    lora_linear._addmm_forward = lambda *a, **k: calls.append(1) or real(*a, **k)
    try:
        model(torch.randn(1, 3, 32))
    finally:
        lora_linear._addmm_forward = real
    assert len(calls) == 2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
