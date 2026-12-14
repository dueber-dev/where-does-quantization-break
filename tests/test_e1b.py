"""E1b-specific controls, not synthetic experimental task observations."""
import math
import pytest
import torch
from evaluation.e1b import E1bStore,select_unseen_indices,reconstruction_statistics
from quantization.rtn import fake_quantize_rtn
from test_rtn import scalar_reference


@pytest.mark.parametrize('group',[32,64,128])
def test_three_bit_requested_groups_match_scalar_oracle_and_preserve_input(group):
    generator=torch.Generator().manual_seed(20261213)
    w=torch.randn(259,3,generator=generator,dtype=torch.float64).T
    old=w.clone();expected=torch.tensor(scalar_reference(w.tolist(),3,group),dtype=w.dtype)
    for chunk in [1,3]:
        actual=fake_quantize_rtn(w,3,group,chunk)
        torch.testing.assert_close(actual,expected,rtol=1e-12,atol=1e-12)
    assert torch.equal(w,old)


@pytest.mark.parametrize('group',[32,64,128])
def test_requested_group_cuda_fp16_matches_explicit_cpu_groups(group):
    if not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    w=torch.linspace(-1.125,1.625,3*259,dtype=torch.float16).reshape(3,259)
    expected=fake_quantize_rtn(w,3,group,1)
    actual=fake_quantize_rtn(w.cuda(),3,group,2).cpu()
    assert torch.equal(actual,expected)


def test_selection_is_disjoint_stable_and_cannot_oversample():
    excluded={0,3,7,9}
    a=select_unseen_indices(20,excluded,8,123)
    assert a==select_unseen_indices(20,excluded,8,123)==sorted(set(a))
    assert not set(a)&excluded
    with pytest.raises(ValueError):select_unseen_indices(20,excluded,17,123)
    with pytest.raises(ValueError):select_unseen_indices(20,{20},1,123)


def test_labels_have_independent_atomic_recovery_and_reject_conflicts(tmp_path):
    store=E1bStore(tmp_path)
    for label in ['fp16','g128','g64','g32']:store.put(label,'gsm',0,{'variant':label})
    for label in ['fp16','g128','g64','g32']:assert store.get(label,'gsm',0)=={'variant':label}
    with pytest.raises(ValueError):store.put('g32','gsm',0,{'variant':'g128'})
    with pytest.raises(ValueError):store.get('3','gsm',0)


def test_weight_error_statistics_match_hand_calculation_and_chunking():
    a=torch.tensor([[1.,2.],[-1.,-2.]],dtype=torch.float16);b=torch.tensor([[1.,1.],[-1.,-1.]],dtype=torch.float16)
    for chunk in [1,128]:
        actual=reconstruction_statistics(a,b,chunk)
        assert actual=={'squared_error_sum':2.,'original_squared_sum':10.,'elements':4,'mse':.5,'normalized_mse':.2}
    assert reconstruction_statistics(a,a)['normalized_mse']==0
    assert reconstruction_statistics(torch.zeros(1,2),torch.zeros(1,2))['normalized_mse'] is None
    with pytest.raises(ValueError):reconstruction_statistics(a,b[:1])


@pytest.mark.parametrize('group',[32,64,128])
def test_model_weight_diagnostic_never_mutates_and_matches_scalar_reference(group):
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
    from e1b_common import weight_diagnostics
    model=torch.nn.Linear(259,3,bias=True).double()
    before={k:v.clone() for k,v in model.state_dict().items()}
    expected=torch.tensor(scalar_reference(model.weight.tolist(),3,group),dtype=torch.float64)
    result=weight_diagnostics(model,3,group,2)
    assert all(torch.equal(before[k],v) for k,v in model.state_dict().items())
    assert len(result['per_layer'])==1
    manual=float((before['weight']-expected).square().sum()/before['weight'].square().sum())
    assert result['selected_normalized_mse']==pytest.approx(manual,rel=1e-12)


def test_primary_contrast_direction_is_group32_minus_group128():
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
    from analyze_e1b import compare
    base=[{'correct':bool(v),'prediction':str(v)} for v in [0,1,0,1]]
    quant=[{'correct':True,'prediction':'1'} for _ in range(4)]
    config={'analysis':{'minimum_baseline_correct_for_recovery':1,'paired_bootstrap_resamples':1000,'seed':20261213}}
    result=compare(base,quant,config)
    assert result['score_difference']==.5
    assert result['incorrect_to_correct']==2 and result['correct_to_incorrect']==0
