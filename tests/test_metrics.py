"""Controlled software fixtures validate parsing, pairing and causal token shifts."""
import math
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from evaluation.benchmarks import extract_gsm_answer,normalize_number
from evaluation.scoring import continuation_log_probability,window_negative_log_likelihood
from analysis.paired import paired_comparison,paired_perplexity


@pytest.mark.parametrize('text,expected',[
    ('reasoning\n#### 1,234','1234'),('#### -0.00','0'),('#### +12.50.','12.5'),
    ('#### .5','0.5'),('I think 42',None),('#### $42',None),('#### 42 dollars',None),
    ('#### 1/2',None),('#### 12,34',None),('#### 2\nmore reasoning',None),
])
def test_frozen_numeric_answer_contract(text,expected):
    assert extract_gsm_answer(text)==expected


def test_decimal_normalization_is_exact():
    assert normalize_number('9007199254740993')=='9007199254740993'
    assert normalize_number('1e3') is None


@pytest.mark.parametrize('value',[
    '1.000000000000000000000000000001',
    '123456789012345678901234567890123456789',
])
def test_long_numeric_completions_never_round_into_a_different_answer(value):
    assert extract_gsm_answer('#### '+value)==value


class ToyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lm_head=nn.Linear(4,4,bias=False)
        with torch.no_grad(): self.lm_head.weight.copy_(3*torch.eye(4))
        self.model=self.Inner()

    class Inner(nn.Module):
        def forward(self,input_ids,**kwargs):
            return SimpleNamespace(last_hidden_state=torch.nn.functional.one_hot(input_ids,4).float())

    def forward(self,input_ids,logits_to_keep,**kwargs):
        return SimpleNamespace(logits=self.lm_head(self.model(input_ids).last_hidden_state[:,-logits_to_keep:]))


def test_continuation_uses_preceding_token_and_scores_every_target():
    result=continuation_log_probability(ToyLM(),[0],[1,2,3])
    expected=3*math.log(math.exp(3)+3)
    assert result['token_count']==3
    assert result['sum_log_probability']==pytest.approx(-expected,abs=2e-6)
    assert result['mean_log_probability']==pytest.approx(-expected/3,abs=2e-6)


def test_ppl_shift_and_head_chunking_match_manual_cross_entropy():
    model=ToyLM()
    for chunk in [1,2,64]:
        result=window_negative_log_likelihood(model,[0,1,2,3],chunk)
        assert result['target_count']==3
        assert result['nll_sum']==pytest.approx(3*math.log(math.exp(3)+3),abs=2e-6)


def test_correctness_flips_can_cancel_while_predictions_change():
    b=[1,1,0,0]; q=[1,0,1,0]
    r=paired_comparison(b,q,['a','b','c',None],['a','d','e',None],minimum_correct=1)
    assert r['score_difference']==0 and r['recovery_percent']==100
    assert r['correct_to_incorrect']==1 and r['incorrect_to_correct']==1
    assert r['canonical_prediction_disagreements']==2


def test_zero_and_small_baselines_withhold_recovery():
    for b in [[0]*12,[1]+[0]*11]:
        r=paired_comparison(b,[0]*12,[None]*12,[None]*12)
        assert r['recovery_percent'] is None and r['recovery_ci95_percent'] is None


def test_bootstrap_is_paired_reproducible_and_threshold_specific():
    b=[1]*20+[0]*20; q=[0]*40
    a=paired_comparison(b,q,[1]*40,[0]*40)
    c=paired_comparison(b,q,[1]*40,[0]*40)
    assert a==c
    assert a['recovery_ci95_percent']==[0,0]
    assert a['thresholds']['95']['interval_entirely_below_threshold']


def test_ppl_is_token_weighted_not_mean_window_ppl():
    a=[{'nll_sum':1.,'target_count':1},{'nll_sum':18.,'target_count':9}]
    b=[{'nll_sum':2.,'target_count':1},{'nll_sum':27.,'target_count':9}]
    result=paired_perplexity(a,b)
    assert result['baseline_ppl']==pytest.approx(math.exp(1.9))
    assert result['quantized_ppl']==pytest.approx(math.exp(2.9))
    assert result['ppl_ratio']==pytest.approx(math.e)
