"""Zero-inclusive, asymmetric affine round-to-nearest quantization.

Only selected Linear weights are simulated at low precision. Reconstructed
tensors retain their floating-point storage and dtype; this is not bit packing.
"""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Callable

import torch
from torch import nn


def _integer(name: str, value: int, minimum: int, maximum: int | None = None) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"Invalid {name}: {value}")


def _tensor(weights: torch.Tensor) -> None:
    if weights.layout != torch.strided:
        raise ValueError("Only dense strided tensors are supported")
    if weights.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise TypeError("Weights must have FP16, BF16, FP32 or FP64 dtype")
    if weights.ndim < 1 or weights.numel() == 0 or weights.shape[-1] == 0:
        raise ValueError("Weights must have at least one dimension and be nonempty")


@dataclass(frozen=True)
class GroupQuantization:
    """Codes plus per-group scale/zero point and reconstructed floating values.

    Leading dimensions are independent groups; the last dimension holds weights.
    Scale and zero_point retain a singleton final dimension for broadcasting.
    Codes/zero points are INT32 intermediates, not packed b-bit storage.
    """

    codes: torch.Tensor
    scale: torch.Tensor
    zero_point: torch.Tensor
    reconstructed: torch.Tensor


@torch.no_grad()
def quantize_group(weights: torch.Tensor, bits: int) -> GroupQuantization:
    """Quantize one group, or a batch of groups along the final dimension.

    Uses Q=2**bits-1, a=min(min(w),0), c=max(max(w),0), s=(c-a)/Q,
    z=clip(round(-a/s),0,Q), q=clip(round(w/s)+z,0,Q), w_hat=s*(q-z).
    torch.round is ties-to-even, applied BEFORE adding the integer zero point.
    All-zero groups use scale=1 and z=0, avoiding division by zero exactly.
    Work is FP32 for FP16/BF16/FP32 inputs, FP64 for FP64 inputs.
    Extreme nonfinite/overflow/underflow cases raise rather than alter the rule.
    The source tensor is never modified and no autograd graph is constructed.
    """
    _integer("bits", bits, 2, 8)
    _tensor(weights)
    dtype = torch.float64 if weights.dtype == torch.float64 else torch.float32
    values = weights.to(dtype=dtype)
    if not torch.isfinite(values).all().item():
        raise ValueError("Weights must be finite")
    qmax = 2**bits - 1
    lower = values.amin(dim=-1, keepdim=True).clamp(max=0)
    upper = values.amax(dim=-1, keepdim=True).clamp(min=0)
    span = upper - lower
    scale = torch.where(span == 0, torch.ones_like(span), span / qmax)
    if not (torch.isfinite(scale) & (scale > 0)).all().item():
        raise ValueError("Scale overflow or underflow; use a wider input dtype")
    zero = torch.round(-lower / scale).clamp(0, qmax)
    codes = (torch.round(values / scale) + zero).clamp(0, qmax)
    reconstructed = (scale * (codes - zero)).to(dtype=weights.dtype)
    if not torch.isfinite(reconstructed).all().item():
        raise ValueError("Reconstruction overflow in the original dtype")
    return GroupQuantization(codes.to(torch.int32), scale, zero.to(torch.int32), reconstructed)


@torch.no_grad()
def fake_quantize_rtn(
    weights: torch.Tensor, bits: int, group_size: int = 128, rows_per_chunk: int = 128
) -> torch.Tensor:
    """Return a new reconstructed tensor, preserving source shape/dtype/device.

    Groups run along the final (Linear input-feature) axis and never across rows.
    A final short group uses its actual weights; no padding enters its extrema.
    rows_per_chunk bounds temporary working tensors, not quantization group size.
    The function accepts vectors and higher-dimensional dense weight tensors.
    """
    _integer("bits", bits, 2, 8)
    _integer("group_size", group_size, 1)
    _integer("rows_per_chunk", rows_per_chunk, 1)
    _tensor(weights)
    width = weights.shape[-1]
    rows = weights.reshape(-1, width)
    result = torch.empty(weights.shape, dtype=weights.dtype, device=weights.device)
    target = result.reshape(-1, width)
    full_width = (width // group_size) * group_size
    for start in range(0, rows.shape[0], rows_per_chunk):
        stop = min(start + rows_per_chunk, rows.shape[0])
        if full_width:
            groups = rows[start:stop, :full_width].reshape(stop - start, -1, group_size)
            reconstructed = quantize_group(groups, bits).reconstructed
            target[start:stop, :full_width].copy_(reconstructed.reshape(stop - start, full_width))
        if full_width < width:
            tail = quantize_group(rows[start:stop, full_width:], bits).reconstructed
            target[start:stop, full_width:].copy_(tail)
    return result


@dataclass
class RTNPlan:
    """Preflight selection of unique Linear parameters and exclusions."""

    targets: list[tuple[str, nn.Parameter]]
    skipped: list[dict[str, str]]


def _storage_key(tensor: torch.Tensor) -> tuple[str, int]:
    if tensor.device.type == "meta":
        raise ValueError("Load real parameter storage before selecting RTN targets")
    return str(tensor.device), tensor.untyped_storage().data_ptr()


def plan_rtn(model: nn.Module) -> RTNPlan:
    """Select Linear weights; protect embeddings/output head including aliases.

    Norms and biases are never selected. Shared selected Parameter objects are
    processed once. Distinct selected Parameter objects sharing storage are
    rejected before mutation because arbitrary overlapping views are ambiguous.
    """
    protected: set[tuple[str, int]] = set()
    for name, module in model.named_modules():
        if isinstance(module, nn.Embedding) or name.split(".")[-1] == "lm_head":
            weight = getattr(module, "weight", None)
            if isinstance(weight, nn.Parameter):
                protected.add(_storage_key(weight))
    for getter_name in ("get_input_embeddings", "get_output_embeddings"):
        getter = getattr(model, getter_name, None)
        if callable(getter):
            module = getter()
            weight = getattr(module, "weight", None)
            if isinstance(weight, nn.Parameter):
                protected.add(_storage_key(weight))
    targets: list[tuple[str, nn.Parameter]] = []
    skipped: list[dict[str, str]] = []
    seen: dict[tuple[str, int], nn.Parameter] = {}
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        weight = module.weight
        key = _storage_key(weight)
        label = f"{name}.weight" if name else "weight"
        if key in protected:
            skipped.append({"name": label, "reason": "embedding_or_output_head_shared_storage"})
        elif key in seen:
            if seen[key] is not weight:
                raise ValueError("Distinct Linear Parameter objects share storage; overlapping views unsupported")
            skipped.append({"name": label, "reason": "shared_parameter_already_selected"})
        else:
            _tensor(weight)
            if weight.ndim != 2:
                raise ValueError("Linear weights must be matrices")
            seen[key] = weight
            targets.append((label, weight))
    return RTNPlan(targets, skipped)


@torch.no_grad()
def quantize_model_rtn_(
    model: nn.Module, bits: int, group_size: int = 128, rows_per_chunk: int = 128,
    *, progress: Callable[[int, int, str], None] | None = None,
) -> dict:
    """MUTATE an experimental model instance, keeping FP storage and exclusions.

    Reload a pristine checkpoint before EVERY configuration. This function is not
    a model clone and must not be applied to an instance retained as baseline.
    If an error occurs during conversion, discard this instance and reload.
    It changes Parameter values with copy_, preserving objects and weight ties.
    Optional progress receives (completed, total, parameter_name) after each weight.
    """
    _integer("bits", bits, 2, 8)
    _integer("group_size", group_size, 1)
    _integer("rows_per_chunk", rows_per_chunk, 1)
    plan = plan_rtn(model)
    if not plan.targets:
        raise ValueError("No eligible Linear weights were found")
    count = 0
    for index, (name, weight) in enumerate(plan.targets, start=1):
        reconstructed = fake_quantize_rtn(weight, bits, group_size, rows_per_chunk)
        weight.copy_(reconstructed)
        del reconstructed
        count += weight.numel()
        if progress is not None:
            progress(index, len(plan.targets), name)
    return {
        "bits": bits, "group_size": group_size, "rows_per_chunk": rows_per_chunk,
        "group_axis": "input_features_last_dimension", "zero_included_in_range": True,
        "rounding": "ties_to_even_before_adding_zero_point", "storage": "floating_point_fake_quantization",
        "quantized_parameters": count, "total_unique_parameters": sum(p.numel() for p in model.parameters()),
        "quantized_names": [name for name, _ in plan.targets], "skipped": plan.skipped,
    }
