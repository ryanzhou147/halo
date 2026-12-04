#!/usr/bin/env python
"""The clip and ``zero_grad`` over the optimizer's parameters, where HF walks the whole module tree every step: on a
frozen trunk they clip by HF's own norm and clear the gradients a step leaves, and every other layout keeps HF's."""

from types import SimpleNamespace

import pytest
import torch

from halo.trainers.parallelism.grad_clipping import GradientClippingMixin


class _Accelerator:
    def __init__(self, distributed_type: str):
        self.distributed_type = distributed_type
        self.clipped: list[list[torch.nn.Parameter]] = []

    def clip_grad_norm_(self, parameters, max_norm, norm_type=2):
        parameters = list(parameters)
        self.clipped.append(parameters)
        return torch.nn.utils.clip_grad_norm_(parameters, max_norm, norm_type)


class _HuggingFaceClip:
    """HF's ``_clip_grad_norm``, as the next class in a trainer's MRO."""

    def _clip_grad_norm(self, model):
        return self.accelerator.clip_grad_norm_(model.parameters(), self.args.max_grad_norm)


class _Trainer(GradientClippingMixin, _HuggingFaceClip):
    def __init__(self, model, optimizer, distributed_type: str = "MULTI_GPU"):
        self.accelerator = _Accelerator(distributed_type)
        self.args = SimpleNamespace(max_grad_norm=0.5)
        self.optimizer = optimizer


def _frozen_trunk_with_grads():
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Linear(8, 8), torch.nn.Linear(8, 2))
    for parameter in model[:2].parameters():
        parameter.requires_grad_(False)
    model(torch.randn(4, 8)).square().sum().backward()
    return model


def _optimizer(model, drop: int = 0):
    return torch.optim.SGD([p for p in model.parameters() if p.requires_grad][drop:], lr=0.1)


def test_the_clip_over_the_stepped_parameters_is_hfs_own():
    model, reference = _frozen_trunk_with_grads(), _frozen_trunk_with_grads()
    # Groups in another order than the model's, as decay and no-decay groups are.
    trainer = _Trainer(model, torch.optim.SGD([{"params": [model[2].bias]}, {"params": [model[2].weight]}], lr=0.1))
    norm = trainer._clip_grad_norm(model)
    hf_norm = _HuggingFaceClip._clip_grad_norm(_Trainer(reference, _optimizer(reference)), reference)
    assert torch.equal(norm, hf_norm)
    assert all(
        torch.equal(a.grad, b.grad) for a, b in zip(model[2].parameters(), reference[2].parameters(), strict=True)
    )
    # The clip got the optimizer's list, not a walk of the trunk.
    assert [id(p) for p in trainer.accelerator.clipped[0]] == [id(p) for p in model[2].parameters()]


@pytest.mark.parametrize(
    ("distributed_type", "drop"),
    [("FSDP", 0), ("DEEPSPEED", 0), ("MULTI_GPU", 1)],
    ids=["accelerate_fsdp", "deepspeed", "a_trainable_parameter_off_the_optimizer"],
)
def test_every_other_layout_keeps_hfs_walk(distributed_type, drop):
    model = _frozen_trunk_with_grads()
    trainer = _Trainer(model, _optimizer(model, drop), distributed_type)
    trainer._clip_grad_norm(model)
    assert trainer._stepped_parameters(model) is None
    assert [id(p) for p in trainer.accelerator.clipped[0]] == [id(p) for p in model.parameters()]


def test_zero_grad_clears_the_stepped_gradients_and_hands_any_other_call_to_the_module():
    model = _frozen_trunk_with_grads()
    trainer = _Trainer(model, _optimizer(model))
    trainer._install_stepped_zero_grad(model)
    trainer._install_stepped_zero_grad(model)
    marker = torch.ones_like(model[0].weight)
    model[0].weight.grad = marker  # a frozen parameter no step touches: proof the call walks no further
    model.zero_grad()
    assert all(p.grad is None for p in model[2].parameters()) and model[0].weight.grad is marker
    model[2].weight.grad = torch.ones_like(model[2].weight)
    model.zero_grad(set_to_none=False)
    assert torch.equal(model[0].weight.grad, torch.zeros_like(marker))
    assert torch.equal(model[2].weight.grad, torch.zeros_like(model[2].weight))
    # Another trainer of the same model installs its own; once it is gone, the module's own zero_grad runs.
    other = _Trainer(model, _optimizer(model))
    other._install_stepped_zero_grad(model)
    assert model._halo_stepped_zero_grad() is other
    del other
    model.zero_grad()
    assert model[0].weight.grad is None


def test_a_new_optimizer_is_listed_again():
    model = _frozen_trunk_with_grads()
    trainer = _Trainer(model, _optimizer(model, drop=1))
    assert trainer._stepped_parameters(model) is None
    trainer.optimizer = _optimizer(model)
    assert [id(p) for p in trainer._stepped_parameters(model)] == [id(p) for p in model[2].parameters()]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
