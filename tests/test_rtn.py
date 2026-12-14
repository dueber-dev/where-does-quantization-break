"""Software validation with controlled toy inputs, never experimental LLM data."""
from copy import deepcopy
import math

import pytest
import torch
from torch import nn

from quantization.rtn import fake_quantize_rtn, plan_rtn, quantize_group, quantize_model_rtn_


def scalar_reference(rows, bits, size):
    """Independent Python scalar oracle, without calling torch quantization ops."""
    result = []
    qmax = 2**bits - 1
    for row in rows:
        output = []
        for start in range(0, len(row), size):
            group = row[start:start + size]
            lo, hi = min(min(group), 0), max(max(group), 0)
            scale = (hi - lo) / qmax if hi != lo else 1
            zero = min(qmax, max(0, round(-lo / scale)))
            output.extend(scale * (min(qmax, max(0, round(w / scale) + zero)) - zero) for w in group)
        result.append(output)
    return result


def test_hand_computed_example_and_linear_output():
    w = torch.tensor([-2., -.4, .4, 1.])
    result = quantize_group(w, 2)
    assert result.codes.tolist() == [0, 2, 2, 3]
    assert result.scale.item() == 1
    assert result.zero_point.item() == 2
    assert result.reconstructed.tolist() == [-2, 0, 0, 1]
    # A specific input direction reveals an output change; averaging errors can hide it.
    x = torch.tensor([0., 1., -1., 0.])
    assert (result.reconstructed @ x).item() == 0
    assert (w @ x).item() == pytest.approx(-.8)


@pytest.mark.parametrize("bits", [2, 3, 4, 6, 8])
def test_zero_and_one_sided_constant_groups(bits):
    for value in [0., 2., -3.5, .125, -.125]:
        w = torch.full((2, 128), value)
        r = quantize_group(w, bits)
        assert torch.isfinite(r.scale).all()
        assert (r.scale > 0).all()
        torch.testing.assert_close(r.reconstructed, w)
        if value == 0:
            assert torch.equal(r.scale, torch.ones_like(r.scale))
            assert not r.codes.any() and not r.zero_point.any()


def test_one_sided_ranges_include_zero():
    r = quantize_group(torch.tensor([[2., 3., 4., 5.], [-5., -4., -3., -2.]]), 2)
    torch.testing.assert_close(r.scale, torch.full((2, 1), 5 / 3))
    assert r.zero_point.tolist() == [[0], [3]]
    assert r.codes[0, -1].item() == 3 and r.codes[1, 0].item() == 0


def test_rounding_ties_happen_before_odd_zero_point():
    r = quantize_group(torch.tensor([-1., .5, 1.5, 2.]), 2)
    assert r.scale.item() == 1 and r.zero_point.item() == 1
    assert r.codes.tolist() == [0, 1, 3, 3]
    assert r.reconstructed.tolist() == [-1, 0, 2, 2]


def test_endpoint_clipping_keeps_codes_in_range():
    # At the positive endpoint round(w/s)+z is 4, which must clip to 3.
    r = quantize_group(torch.tensor([-1., 0., 1.], dtype=torch.float64), 2)
    assert r.zero_point.item() == 2
    assert r.codes.tolist() == [0, 2, 3]
    assert r.reconstructed[-1].item() == pytest.approx(2 / 3)


@pytest.mark.parametrize("bits", [2, 3, 4, 6, 8])
@pytest.mark.parametrize("size", [1, 4, 128, 256])
def test_partial_groups_noncontiguous_and_chunking_match_scalar_oracle(bits, size):
    generator = torch.Generator().manual_seed(203)
    w = torch.randn(131, 3, dtype=torch.float64, generator=generator).T
    assert not w.is_contiguous()
    expected = torch.tensor(scalar_reference(w.tolist(), bits, size), dtype=w.dtype)
    a = fake_quantize_rtn(w, bits, size, rows_per_chunk=1)
    b = fake_quantize_rtn(w, bits, size, rows_per_chunk=3)
    torch.testing.assert_close(a, expected, rtol=1e-12, atol=1e-12)
    assert torch.equal(a, b)


def test_group_boundary_does_not_cross_rows_and_short_tail_is_independent():
    w = torch.tensor([[0., 1., 2., 3., 100.], [-100., -99., -98., -97., 0.]])
    result = fake_quantize_rtn(w, 2, group_size=4)
    assert result[0, -1].item() == 100
    assert result[1, -1].item() == 0
    assert torch.equal(result[0, :4], w[0, :4])
    # Extrema for the first row cannot be contaminated by the other row or tail.
    assert result[0, :4].tolist() == [0, 1, 2, 3]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_shape_dtype_source_immutability_and_no_autograd(dtype):
    w = torch.tensor([[[-2., -.4, .4, 1.]]], dtype=dtype, requires_grad=True)
    original = w.detach().clone()
    result = fake_quantize_rtn(w, 2, 4)
    assert torch.equal(w, original)
    assert result.shape == w.shape and result.dtype == w.dtype and result.device == w.device
    assert result.data_ptr() != w.data_ptr()
    assert not result.requires_grad and torch.isfinite(result).all()
    assert quantize_group(w, 2).scale.dtype == (torch.float64 if dtype == torch.float64 else torch.float32)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_nonfinite_input_is_rejected_without_mutation(value):
    w = torch.tensor([1., value])
    with pytest.raises(ValueError, match="finite"):
        fake_quantize_rtn(w, 4)
    assert w[0].item() == 1


def test_scale_overflow_and_underflow_are_rejected():
    maximum = torch.finfo(torch.float32).max
    with pytest.raises(ValueError, match="Scale"):
        quantize_group(torch.tensor([-maximum, maximum]), 8)
    tiny = torch.nextafter(torch.tensor(0.), torch.tensor(1.))
    with pytest.raises(ValueError, match="Scale"):
        quantize_group(torch.stack([torch.tensor(0.), tiny]), 8)


@pytest.mark.parametrize("bits", [0, 1, 9, 16, -2])
def test_unsupported_bit_width(bits):
    with pytest.raises(ValueError):
        fake_quantize_rtn(torch.ones(4), bits)


@pytest.mark.parametrize("bits", [True, 4., "4"])
def test_noninteger_bit_width(bits):
    with pytest.raises(TypeError):
        quantize_group(torch.ones(4), bits)


@pytest.mark.parametrize("kwargs", [{"group_size":0}, {"group_size":-1}, {"rows_per_chunk":0}, {"group_size":True}])
def test_invalid_group_or_chunk_size(kwargs):
    with pytest.raises((ValueError, TypeError)):
        fake_quantize_rtn(torch.ones(4), 4, **kwargs)


@pytest.mark.parametrize("w", [torch.tensor(1.), torch.empty(2, 0), torch.tensor([1, 2]), torch.tensor([1+2j])])
def test_invalid_tensor(w):
    with pytest.raises((ValueError, TypeError)):
        fake_quantize_rtn(w, 4)


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(4, 4)
        self.proj = nn.Linear(4, 4)
        self.norm = nn.LayerNorm(4)
        self.lm_head = nn.Linear(4, 4, bias=False)
        self.lm_head.weight = self.embedding.weight
        with torch.no_grad():
            self.proj.weight.copy_(torch.tensor([-2., -.4, .4, 1.]).repeat(4, 1))

    def get_input_embeddings(self):
        return self.embedding

    def get_output_embeddings(self):
        return self.lm_head


def test_model_exclusions_ties_and_independent_baseline():
    original = ToyModel()
    baseline = {k:v.clone() for k,v in original.state_dict().items()}
    variant = deepcopy(original)
    info = quantize_model_rtn_(variant, 2, group_size=4)
    assert info['quantized_names'] == ['proj.weight']
    assert info['quantized_parameters'] == 16
    assert variant.lm_head.weight is variant.embedding.weight
    assert variant.proj.weight[0].tolist() == [-2, 0, 0, 1]
    for name, value in variant.state_dict().items():
        if name != 'proj.weight':
            assert torch.equal(value, baseline[name]),name
    for name, value in original.state_dict().items():
        assert torch.equal(value, baseline[name]),name


def test_shared_selected_parameter_is_quantized_once():
    model = nn.Module()
    model.a, model.b = nn.Linear(4, 4), nn.Linear(4, 4)
    model.b.weight = model.a.weight
    info = quantize_model_rtn_(model, 4, 4)
    assert info['quantized_parameters'] == 16
    assert model.a.weight is model.b.weight
    assert any(s['name']=='b.weight' for s in info['skipped'])


def test_output_storage_alias_is_protected_even_with_distinct_parameter():
    model = ToyModel()
    model.alias = nn.Linear(4, 4, bias=False)
    model.alias.weight = nn.Parameter(model.embedding.weight.detach())
    assert [n for n,_ in plan_rtn(model).targets] == ['proj.weight']


def test_ambiguous_selected_storage_is_rejected_before_mutation():
    model = nn.Module()
    model.a, model.b = nn.Linear(4, 4), nn.Linear(4, 4)
    model.b.weight = nn.Parameter(model.a.weight.detach())
    before = model.a.weight.detach().clone()
    with pytest.raises(ValueError, match="share storage"):
        quantize_model_rtn_(model, 4)
    assert torch.equal(model.a.weight, before)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_cuda_cpu_agreement_on_fixed_values(dtype):
    w = torch.tensor([[-2., -.4, .4, 1., 3.], [0., .5, 1., 1.5, -2.]],dtype=dtype)
    expected = fake_quantize_rtn(w, 2, 4)
    gpu_input = w.cuda()
    result = fake_quantize_rtn(gpu_input, 2, 4)
    assert result.device.type == 'cuda' and result.dtype == dtype
    assert torch.equal(result.cpu(), expected)
    assert torch.equal(gpu_input.cpu(), w)
