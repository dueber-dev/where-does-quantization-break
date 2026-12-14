"""Analyze only a complete E1b run; retain the prespecified group32-vs128 contrast."""
from __future__ import annotations
import argparse,json,math,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from analysis.paired import paired_comparison,paired_perplexity,score_interval,interval
from evaluation.benchmarks import extract_gsm_answer
from evaluation.e1b import LABELS
from e1b_common import digest,read_rows


def ppl_score(windows,resamples,seed):
    nll=np.array([r['nll_sum'] for r in windows]);counts=np.array([r['target_count'] for r in windows])
    ids=np.random.default_rng(seed).integers(0,len(windows),size=(resamples,len(windows)))
    values=np.exp(nll[ids].sum(axis=1)/counts[ids].sum(axis=1))
    return {'ppl':math.exp(float(nll.sum()/counts.sum())),'ci95':interval(values),
            'nll_sum':float(nll.sum()),'target_count':int(counts.sum()),'windows':len(windows)}


def compare(a,b,config):
    c=config['analysis']
    return paired_comparison([r['correct'] for r in a],[r['correct'] for r in b],
        [r['prediction'] for r in a],[r['prediction'] for r in b],
        minimum_correct=c['minimum_baseline_correct_for_recovery'],resamples=c['paired_bootstrap_resamples'],seed=c['seed'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True,type=Path);parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args();run=args.run.resolve();out=args.output.resolve()
    if out.exists():raise FileExistsError('Choose a new analysis directory')
    state=json.loads((run/'run.json').read_text())
    if not state['passed'] or len(state['runs'])!=4 or not all(r.get('completed') for r in state['runs']):
        raise ValueError('Only a complete, passed four-configuration E1b can be analyzed')
    config=state['config'];assert tuple(config['variants'])==LABELS
    manifest=json.loads((run/'manifest.json').read_text());assert digest(run/'manifest.json')==state['manifest_sha256']
    for rel,expected in state['source_sha256'].items():assert digest(ROOT/rel)==digest(run/'source'/rel)==expected,rel
    assert state['checkpoint_sha256_before']==state['checkpoint_sha256_after']
    assert len({r['initial_model_sha256'] for r in state['runs']})==1
    assert all(r['model_state_unchanged_during_evaluation'] and r['excluded_sha256_before']==r['excluded_sha256_after_quantization'] for r in state['runs'])
    data={};compact=[];records={r['variant']:r for r in state['runs']}
    for label in LABELS:
        record=records[label]
        for name,expected in record['raw_sha256'].items():assert digest(run/name)==expected,name
        gsm=read_rows(run/f'{label}-gsm.jsonl');wiki=read_rows(run/f'{label}-wikitext.jsonl')
        assert len(gsm)==config['gsm']['n']==len(manifest['tasks']['gsm']['selection'])
        assert len({r['example_id'] for r in gsm})==len(gsm)
        for row,item in zip(gsm,manifest['tasks']['gsm']['selection']):
            assert all(row[k]==item[k] for k in ['example_id','row_index','question_sha256','gold'])
            assert row['row_index'] not in manifest['excluded_indices']
            assert extract_gsm_answer(row['completion'])==row['prediction']
            assert row['correct']==(row['prediction']==row['gold'])
            assert row['parse_valid']==(row['prediction'] is not None)
            keys=['variant','example_id','row_index','question_sha256','gold','prediction','correct','parse_valid','termination','generated_tokens','batch_id']
            compact.append({k:row[k] for k in keys})
        assert len(wiki)==len(manifest['tasks']['wikitext']['windows'])
        for index,(row,item) in enumerate(zip(wiki,manifest['tasks']['wikitext']['windows'])):
            assert row['window_id']==index and row['start']==item['start'] and row['target_count']==item['scored_next_token_targets']
        assert sum(r['target_count'] for r in wiki)==manifest['tasks']['wikitext']['scored_targets']
        data[label]={'gsm':gsm,'wikitext':wiki}
    a=config['analysis'];seed=a['seed'];n=a['paired_bootstrap_resamples']
    summary={'experiment_id':config['experiment_id'],'classification':'e1b_three_bit_group_size_held_out_followup',
        'config':config,'manifest_sha256':state['manifest_sha256'],'protocol_sha256':state['protocol_sha256'],
        'reference_sha256':state['reference_sha256'],'run_started_utc':state['started_utc'],'run_completed_utc':state['completed_utc'],
        'hardware':{k:state[k] for k in ['gpu','compute_capability','cuda_runtime','driver','versions']},
        'run_source_sha256':state['source_sha256'],'variants':{},
        'integrity':{'checkpoint_unchanged':True,'independent_pristine_states_match':True,'excluded_weights_preserved':True,'evaluation_states_preserved':True,
                     'e1_pristine_and_g128_model_hash_checks_passed':True,'real_model_ppl_integration_check':state['real_model_ppl_integration_check']},
        'primary_g32_vs_g128':compare(data['g128']['gsm'],data['g32']['gsm'],config),
        'secondary_g64_vs_g128':compare(data['g128']['gsm'],data['g64']['gsm'],config),
        'secondary_vs_fp16':{label:compare(data['fp16']['gsm'],data[label]['gsm'],config) for label in LABELS[1:]},
        'secondary_ppl_vs_fp16':{},'completion':{'computational_sweep':True,'analysis':True,'human_review':False},
        'limitations':['One checkpoint, one 200-item held-out-by-our-inference cohort; not guaranteed absent from pretraining.',
            'Post-E1 hypothesis with locally fixed primary contrast, not public preregistration or universal group-size mechanism.',
            'Secondary comparisons are descriptive and unadjusted; small effects/equivalence can remain unresolved.',
            'GSM strict answer formatting and 1024-token cap remain part of the outcome; invalid answers need human interpretation.',
            'WikiText input corpus was used in E1; all four losses are recomputed, but it is not independent validation.',
            'Adjacent window bootstrap assumes exchangeability and provides descriptive uncertainty.',
            'Weight NMSE is a numerical diagnostic, not accuracy or proof of hidden reasoning mechanisms.',
            'Fake quantization retains FP16 storage/kernels; scale metadata costs and real compression/speedups are unmeasured.',
            'AI-assisted implementation/analysis require human review; no independent second inference replication claimed.']}
    for label in LABELS:
        values=data[label];g=values['gsm'];record=records[label]
        summary['variants'][label]={'group_size':record['group_size'],
            'gsm_exact_match':score_interval([r['correct'] for r in g],n,seed),
            'gsm_correct':sum(r['correct'] for r in g),'gsm_parse_invalid':sum(not r['parse_valid'] for r in g),
            'gsm_token_limit':sum(r['termination']=='max_new_tokens' for r in g),'gsm_generated_tokens':sum(r['generated_tokens'] for r in g),
            'wikitext':ppl_score(values['wikitext'],n,seed),'parameter_bytes':record['parameter_bytes'],
            'quantization':record['quantization'],'weight_diagnostics':record['weight_diagnostics'],'runtime_diagnostics':record['tasks']}
        if label!='fp16':
            value=paired_perplexity(data['fp16']['wikitext'],values['wikitext'],n,seed)
            value['bootstrap_unit']='paired 142 adjacent independent-context windows including short tail; descriptive exchangeable-block approximation'
            summary['secondary_ppl_vs_fp16'][label]=value
    out.mkdir(parents=True,exist_ok=False)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (out/'predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in compact))
    (out/'wikitext-windows.json').write_text(json.dumps({k:v['wikitext'] for k,v in data.items()},indent=2)+'\n')
    (out/'provenance.json').write_text(json.dumps({'raw_jsonl_sha256':{p.name:digest(p) for p in run.glob('*.jsonl')},
        'run_json_sha256':digest(run/'run.json'),'checkpoint_shard_sha256':state['checkpoint_sha256_before'],
        'config_sha256':state['config_sha256'],'manifest_sha256':state['manifest_sha256'],'protocol_sha256':state['protocol_sha256'],
        'source_snapshots_preserved':True},indent=2)+'\n')
    plots=out/'figures';plots.mkdir();labels=['FP16','3-bit g128','3-bit g64','3-bit g32']
    colors=['#18334e','#bd6a33','#438a70','#356d98'];x=np.arange(4)
    fig,axes=plt.subplots(1,3,figsize=(13,4.6),layout='constrained')
    scores=[100*summary['variants'][k]['gsm_exact_match']['score'] for k in LABELS]
    cis=[[100*c for c in summary['variants'][k]['gsm_exact_match']['ci95']] for k in LABELS]
    axes[0].bar(x,scores,color=colors);axes[0].errorbar(x,scores,yerr=[[max(0,v-ci[0]) for v,ci in zip(scores,cis)],[max(0,ci[1]-v) for v,ci in zip(scores,cis)]],fmt='none',color='black',capsize=3)
    axes[0].set_ylim(0,105);axes[0].set_ylabel('Strict exact match (%)');axes[0].set_title('200 fresh-to-our-runs GSM items')
    axes[1].bar(x,[summary['variants'][k]['wikitext']['ppl'] for k in LABELS],color=colors);axes[1].set_ylabel('Perplexity (lower is better)');axes[1].set_title('Repeated WikiText test diagnostic')
    axes[2].plot(range(3),[summary['variants'][k]['weight_diagnostics']['selected_normalized_mse'] for k in LABELS[1:]],'o-',color='#356d98')
    axes[2].set_xticks(range(3),labels[1:]);axes[2].set_ylabel('Selected-weight normalized MSE');axes[2].set_title('Weight reconstruction diagnostic')
    for ax in axes[:2]:ax.set_xticks(x,labels,rotation=15)
    for ax in axes:ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);ax.spines[['top','right']].set_visible(False)
    fig.suptitle('E1b: fixed 3-bit RTN, group size as intervention')
    fig.supxlabel('GSM intervals are 95% bootstrap; group comparisons are paired in summary.json. Weights remain FP16.',fontsize=9)
    fig.savefig(plots/'quality.png',dpi=180);fig.savefig(plots/'quality.svg');plt.close(fig)
    primary=summary['primary_g32_vs_g128'];ci=primary['score_difference_ci95']
    finding='includes zero' if ci[0]<=0<=ci[1] else ('is entirely above zero' if ci[0]>0 else 'is entirely below zero')
    lines=['# E1b: completed group-size ablation','',
        '**Computation and numeric analysis complete; human scientific/code review remains pending.** All 200 GSM IDs were fixed before outcome scoring and excluded every E1/pilot inference ID.','',
        '| Configuration | GSM correct / 200 | PPL | Invalid / capped GSM | Selected-weight NMSE |','|---|---:|---:|---:|---:|']
    for label,name in zip(LABELS,labels):
        v=summary['variants'][label];nmse='reference' if label=='fp16' else f"{v['weight_diagnostics']['selected_normalized_mse']:.6g}"
        lines.append(f"| {name} | {v['gsm_correct']}/200 ({100*v['gsm_exact_match']['score']:.2f}%) | {v['wikitext']['ppl']:.4f} | {v['gsm_parse_invalid']} / {v['gsm_token_limit']} | {nmse} |")
    lines+=['','## Prespecified primary contrast','',
        f"Group32 minus group128 strict accuracy: {100*primary['score_difference']:.2f} percentage points, paired 95% interval [{100*ci[0]:.2f}, {100*ci[1]:.2f}]. This interval {finding}. Correct-to-incorrect / incorrect-to-correct transitions relative to group128: {primary['correct_to_incorrect']} / {primary['incorrect_to_correct']}. Do not select a favorable group or call a null interval equivalence.",'',
        'Secondary group64/group128 and each-group/FP16 contrasts, diagnostics and intervals are retained in `summary.json`. The primary is a locally specified post-E1 hypothesis, not public preregistration.','',
        '![E1b quality and reconstruction](figures/quality.png)','','## Limits','']+['- '+v for v in summary['limitations']]
    lines+=['','The record contains 800 compact predictions and 568 PPL windows. Full prompts/completions remain local. Run `scripts/verify_e1b.py --results <this-directory>` to verify compact arithmetic; full independent inference reproduction needs official model access. No human annotation, Git action or external publication is implied.']
    (out/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'output':str(out),'primary_difference':primary['score_difference'],'primary_ci95':ci},indent=2))


if __name__=='__main__':main()
