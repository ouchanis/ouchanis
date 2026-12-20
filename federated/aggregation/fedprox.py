"""FedProx — client-side proximal regularization.

FedProx (Li et al., 2020 — https://arxiv.org/abs/1812.06127) is *not* a new
aggregator. The cloud / fog still average state dicts with FedAvg. The change
is on the client: the local objective gains a proximal term that pulls the
local weights ``w`` toward the round's global weights ``w_global``::

    L_local = L_supervised(w) + (mu / 2) * || w - w_global ||^2

This term mitigates "client drift" under non-IID data, where each client would
otherwise overfit to its local distribution and the FedAvg average becomes
dominated by the noisiest local optima.

This module exposes a single helper that any client trainer can call inside
its training loop. It is torch-only because the supervised HFL trainer is
torch-based; importing this module does not import torch eagerly.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Iterable, List

if TYPE_CHECKING:  # pragma: no cover - typing only
    import torch
    from torch import nn


def freeze_reference_params(
    state_dict: Dict[str, "torch.Tensor"],
    device: "torch.device",
) -> List["torch.Tensor"]:
    """Materialise a list of detached, frozen copies of ``state_dict`` tensors.

    The returned tensors share order with ``model.parameters()`` *only if*
    ``state_dict`` was produced by the same model architecture. Callers should
    pass parameters built via :func:`reference_params_for_model` instead when
    they need that guarantee.

    Returns an empty list when ``state_dict`` is ``None`` or empty.
    """
    if not state_dict:
        return []
    import torch

    out: List[torch.Tensor] = []
    for v in state_dict.values():
        t = v.detach().to(device=device, dtype=torch.float32, copy=True)
        t.requires_grad_(False)
        out.append(t)
    return out


def reference_params_for_model(
    model: "nn.Module",
    global_state_dict: Dict[str, Any] | None,
    device: "torch.device",
) -> List["torch.Tensor"]:
    """Build a list of frozen reference tensors aligned with ``model.parameters()``.

    For each named trainable parameter in ``model``, look up the matching key
    in ``global_state_dict``. Parameters absent from the global snapshot are
    skipped (their proximal contribution is zero). This is robust to BN /
    buffer keys present in the state dict but not in ``parameters()``.
    """
    if global_state_dict is None:
        return []
    import torch

    refs: List[torch.Tensor] = []
    for name, p in model.named_parameters():
        if name not in global_state_dict:
            refs.append(torch.zeros_like(p, device=device, requires_grad=False))
            continue
        t = global_state_dict[name].detach().to(
            device=device, dtype=torch.float32, copy=True
        )
        t.requires_grad_(False)
        refs.append(t)
    return refs


def proximal_term(
    params: Iterable["torch.Tensor"],
    reference_params: Iterable["torch.Tensor"],
    mu: float,
) -> "torch.Tensor":
    """Compute ``(mu / 2) * sum_i || p_i - ref_i ||^2`` as a differentiable scalar.

    Both iterables must yield tensors of identical shape, in the same order.
    Use :func:`reference_params_for_model` to build ``reference_params`` so the
    ordering matches ``model.parameters()``.

    Returns a 0-dim tensor on the same device as the model parameters. When
    ``mu <= 0`` or ``reference_params`` is empty, returns a zero tensor with
    ``requires_grad=False`` to keep the surrounding code branch-free.
    """
    import torch

    params = list(params)
    refs = list(reference_params)

    if mu <= 0.0 or not refs:
        if params:
            return torch.zeros((), device=params[0].device, dtype=torch.float32)
        return torch.zeros(())

    if len(params) != len(refs):
        raise ValueError(
            f"proximal_term: param count {len(params)} != reference count {len(refs)}. "
            "Use reference_params_for_model() to align with model.named_parameters()."
        )

    half_mu = float(mu) / 2.0
    total = torch.zeros((), device=params[0].device, dtype=torch.float32)
    for p, ref in zip(params, refs):
        if p.shape != ref.shape:
            raise ValueError(
                f"proximal_term: shape mismatch param {tuple(p.shape)} "
                f"vs reference {tuple(ref.shape)}"
            )
        diff = p - ref
        total = total + diff.pow(2).sum()
    return half_mu * total


def add_proximal_gradient(params, reference_params, mu: float) -> None:
    """Add ``mu * (p - ref)`` into each parameter gradient.

    That vector is the gradient of ``(mu / 2) * ||p - ref||^2``. Adding it
    before the optimizer step is the same penalty the supervised trainer
    adds to its loss. Parameters with no gradient are left alone.
    """
    if mu <= 0.0:
        return
    import torch

    for param, ref in zip(params, reference_params):
        if param.grad is None:
            continue
        delta = param.detach() - ref.to(device=param.device, dtype=param.dtype)
        param.grad.add_(delta, alpha=float(mu))


def attach_proximal_penalty(model, global_state_dict: Dict[str, Any] | None, mu: float) -> bool:
    """Make ``model.train`` add the FedProx gradient before each clip.

    No-op when ``mu <= 0`` or there is no broadcast snapshot. The first
    federated round has no global weights, so the penalty starts on the
    second round, matching the supervised trainer. The cloud still averages
    with FedAvg; this function does not change the aggregator.
    """
    if mu <= 0.0 or not global_state_dict:
        return False
    import torch

    policy = model.policy
    device = next(policy.parameters()).device
    refs = reference_params_for_model(policy, global_state_dict, device)
    original_train = model.train
    original_clip = torch.nn.utils.clip_grad_norm_

    def clip_with_prox(parameters, max_norm, *args, **kwargs):
        live = list(parameters)
        add_proximal_gradient(live, refs, mu)
        return original_clip(live, max_norm, *args, **kwargs)

    def train_with_prox(*args, **kwargs):
        torch.nn.utils.clip_grad_norm_ = clip_with_prox
        try:
            return original_train(*args, **kwargs)
        finally:
            torch.nn.utils.clip_grad_norm_ = original_clip

    model.train = train_with_prox
    return True
