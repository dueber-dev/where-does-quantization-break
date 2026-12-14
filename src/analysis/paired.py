"""No task-performance data is synthesized here; bootstrap resamples real pairs."""
from __future__ import annotations
import math
import numpy as np


def interval(values):
    lo,hi=np.quantile(values,[.025,.975])
    return [float(lo),float(hi)]


def score_interval(correct, resamples=1000, seed=20261210):
    values=np.asarray(correct,dtype=float)
    if not len(values) or not np.isin(values,[0,1]).all():
        raise ValueError('Expected nonempty binary correctness observations')
    ids=np.random.default_rng(seed).integers(0,len(values),size=(resamples,len(values)))
    return {'score':float(values.mean()),'ci95':interval(values[ids].mean(axis=1)),'n':len(values)}


def paired_comparison(baseline,quantized,baseline_predictions,quantized_predictions,minimum_correct=10,resamples=1000,seed=20261210):
    b=np.asarray(baseline,dtype=float); q=np.asarray(quantized,dtype=float)
    if b.ndim!=1 or b.shape!=q.shape or not len(b) or not np.isin(b,[0,1]).all() or not np.isin(q,[0,1]).all():
        raise ValueError('Expected aligned nonempty binary correctness arrays')
    if len(baseline_predictions)!=len(b) or len(quantized_predictions)!=len(b):
        raise ValueError('Predictions and correctness must align')
    ids=np.random.default_rng(seed).integers(0,len(b),size=(resamples,len(b)))
    bs=b[ids].mean(axis=1); qs=q[ids].mean(axis=1)
    c_to_i=int(((b==1)&(q==0)).sum()); i_to_c=int(((b==0)&(q==1)).sum())
    result={
        'n':len(b),'baseline_correct':int(b.sum()),'quantized_correct':int(q.sum()),
        'baseline_score':float(b.mean()),'quantized_score':float(q.mean()),
        'score_difference':float(q.mean()-b.mean()),'score_difference_ci95':interval(qs-bs),
        'correct_to_incorrect':c_to_i,'incorrect_to_correct':i_to_c,
        'both_correct':int(((b==1)&(q==1)).sum()),'both_incorrect':int(((b==0)&(q==0)).sum()),
        'canonical_prediction_disagreements':sum(x!=y for x,y in zip(baseline_predictions,quantized_predictions)),
        'recovery_percent':None,'recovery_ci95_percent':None,'zero_baseline_resamples':int((bs==0).sum()),
        'recovery_guard_minimum_correct':minimum_correct,'thresholds':{},
    }
    if int(b.sum())>=minimum_correct and b.mean()>0:
        result['recovery_percent']=float(100*q.mean()/b.mean())
        if not (bs==0).any():
            result['recovery_ci95_percent']=interval(100*qs/bs)
    for threshold in [95,90]:
        ci=result['recovery_ci95_percent']
        result['thresholds'][str(threshold)]={
            'point_below_threshold':None if result['recovery_percent'] is None else result['recovery_percent']<threshold,
            'interval_entirely_below_threshold':None if ci is None else ci[1]<threshold,
            'interpretation':'exploratory, no multiple-comparison correction; not an architectural/general breakpoint',
        }
    assert i_to_c-c_to_i==int(q.sum()-b.sum())
    return result


def paired_perplexity(baseline_windows,quantized_windows,resamples=1000,seed=20261210):
    if len(baseline_windows)!=len(quantized_windows) or not baseline_windows:
        raise ValueError('Need paired nonempty windows')
    b=np.array([r['nll_sum'] for r in baseline_windows]); q=np.array([r['nll_sum'] for r in quantized_windows])
    counts=np.array([r['target_count'] for r in baseline_windows])
    if not np.array_equal(counts,[r['target_count'] for r in quantized_windows]) or (counts<=0).any():
        raise ValueError('Window target counts differ')
    ids=np.random.default_rng(seed).integers(0,len(b),size=(resamples,len(b)))
    delta=(q[ids].sum(axis=1)-b[ids].sum(axis=1))/counts[ids].sum(axis=1)
    return {'n_windows':len(b),'target_count':int(counts.sum()),
            'baseline_ppl':math.exp(float(b.sum()/counts.sum())),
            'quantized_ppl':math.exp(float(q.sum()/counts.sum())),
            'ppl_ratio':math.exp(float((q.sum()-b.sum())/counts.sum())),
            'ppl_ratio_ci95':interval(np.exp(delta)),
            'bootstrap_unit':'paired non-overlapping 2048-token windows; exchangeable-block approximation, only eight windows, descriptive uncertainty'}
