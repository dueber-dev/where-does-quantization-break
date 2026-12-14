"""Analyze one completed frozen pilot and export compact repository evidence.

Uses no outcome-based sample selection. Full copyrighted question text/prompts
stay in local raw records; IDs, hashes, predictions, scores and plots are exported.
"""
from __future__ import annotations
import argparse,hashlib,json,math
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from analysis.paired import paired_comparison,paired_perplexity,score_interval,interval
from evaluation.benchmarks import extract_gsm_answer


def sha(path):
    with path.open('rb') as handle:return hashlib.file_digest(handle,'sha256').hexdigest()


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def ppl_score(windows,resamples,seed):
    nll=np.array([r['nll_sum'] for r in windows]);counts=np.array([r['target_count'] for r in windows])
    idx=np.random.default_rng(seed).integers(0,len(windows),size=(resamples,len(windows)))
    bootstrap=np.exp(nll[idx].sum(axis=1)/counts[idx].sum(axis=1))
    return {'ppl':math.exp(float(nll.sum()/counts.sum())),'ci95':interval(bootstrap),
            'nll_sum':float(nll.sum()),'target_count':int(counts.sum()),'windows':len(windows)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path,help='New directory; never silently replace published results')
    args=parser.parse_args();run=args.run.resolve();out=args.output.resolve()
    if out.exists():raise FileExistsError(f'Refusing to overwrite analysis directory {out}')
    state=json.loads((run/'run.json').read_text())
    if not state['passed'] or len(state['runs'])!=3 or not all(r.get('completed') for r in state['runs']):
        raise ValueError('Only complete successful pilots can be analyzed')
    config=state['config'];seed=config['seed'];resamples=config['analysis']['paired_bootstrap_resamples']
    experiment=ROOT/'experiments'/config['experiment_id']
    manifest=json.loads((experiment/'manifest.json').read_text())
    assert sha(experiment/'manifest.json')==state['manifest_sha256']
    assert sha(ROOT/'src/analysis/paired.py')==state['source_sha256']['src/analysis/paired.py']
    assert state['checkpoint_sha256_before']==state['checkpoint_sha256_after']
    assert len({r['initial_model_sha256'] for r in state['runs']})==1
    assert all(r['model_state_unchanged_during_evaluation'] for r in state['runs'])
    assert all(r['excluded_sha256_before']==r['excluded_sha256_after_quantization'] for r in state['runs'])
    data={};compact=[];scoring_corrections=[]
    for record in state['runs']:
        label=str(record['variant']);data[label]={}
        for task in ['arc','gsm','wikitext']:
            values=rows(run/f'{label}-{task}.jsonl')
            if task=='gsm':
                # Re-score immutable completions with context-free exact decimal normalization.
                # The live first runner used Decimal.normalize(); preserve its raw observations.
                for row in values:
                    prediction=extract_gsm_answer(row['completion'])
                    if prediction!=row['prediction']:
                        scoring_corrections.append({'variant':record['variant'],'example_id':row['example_id'],
                            'original_prediction':row['prediction'],'audited_prediction':prediction})
                    row['prediction']=prediction;row['correct']=prediction==row['gold'];row['parse_valid']=prediction is not None
            data[label][task]=values
            if task!='wikitext':
                expected=manifest['tasks'][task]['selection']
                assert len(values)==len(expected)==config[task]['n']
                assert len({r['example_id'] for r in values})==len(expected)
                for row,item in zip(values,expected):
                    assert row['example_id']==item['example_id'] and row['question_sha256']==item['question_sha256'] and row['gold']==item['gold']
                    assert row['correct']==(row['prediction']==row['gold'])
                    keys=['variant','example_id','row_index','question_sha256','gold','prediction','correct']
                    if task=='arc':keys+=['sum_score_prediction','sum_score_correct','option_scores']
                    else:keys+=['parse_valid','termination','generated_tokens','batch_id']
                    compact.append({'task':task,**{k:row[k] for k in keys}})
            else:
                assert len(values)==len(manifest['tasks']['wikitext']['windows'])
                assert [r['window_id'] for r in values]==list(range(len(values)))
                assert sum(r['target_count'] for r in values)==manifest['tasks']['wikitext']['scored_targets']
    result={
        'experiment_id':config['experiment_id'],'classification':'exploratory_1b_pilot_not_formal_e1',
        'config':config,'manifest_sha256':state['manifest_sha256'],'protocol_sha256':state['protocol_sha256'],
        'run_started_utc':state['started_utc'],'run_completed_utc':state['completed_utc'],
        'hardware':{k:state[k] for k in ['gpu','compute_capability','cuda_runtime','driver','versions']},
        'run_source_sha256':state['source_sha256'],
        'analysis_source_sha256':{'scripts/analyze_pilot.py':sha(Path(__file__)),'src/analysis/paired.py':sha(ROOT/'src/analysis/paired.py'),
                                  'src/evaluation/benchmarks.py':sha(ROOT/'src/evaluation/benchmarks.py')},
        'numeric_scoring_audit':{'reason':'Use fixed-point decimal formatting and string trimming to avoid Decimal context rounding on extremely long numeric completions.',
                                'raw_completions_preserved':True,'rescored_all_gsm_completions':True,
                                'changed_predictions':scoring_corrections},
        'integrity':{'checkpoint_file_unchanged':True,'independently_identical_initial_states':True,
                     'excluded_state_unchanged':True,'model_state_unchanged_during_evaluation':True,
                     'real_model_ppl_integration_check':state['real_model_ppl_integration_check']},
        'variants':{},'paired_comparisons':{},
        'limitations':[
            'One 1B instruction-tuned checkpoint and two quantized precisions; formal 3B/six-precision E1 remains pending.',
            'Small fixed test subsets, one dataset-sampling seed, no calibration and no repeated generations per example.',
            'Custom ARC token-normalized raw continuation protocol; no claim of exact official/harness/Meta comparability.',
            'GSM zero-shot strict numeric format and 512-token budget conflate reasoning, formatting and truncation; diagnostic rates are reported.',
            'Percentile bootstrap intervals can degenerate at 0/1 observed scores; zero observed successes is not proof of zero population accuracy.',
            'Recovery guard and 95/90 cutoffs are declared conventions; comparisons are exploratory and not adjusted for multiplicity.',
            'Only eight non-overlapping adjacent WikiText windows; exchangeable-block bootstrap is approximate and descriptive.',
            'This design cannot validate a PPL predictor, causal mechanism, architecture effect or universal quantization breakpoint.',
            'FP16 fake quantization retains parameter storage; timings and memory are diagnostics, not real compression/speedup evidence.',
            'AI-assisted code and wording require human review; no claim of sole unassisted implementation.',
        ],
    }
    for label,values in data.items():
        arc=values['arc'];gsm=values['gsm']
        record=next(r for r in state['runs'] if str(r['variant'])==label)
        result['variants'][label]={
            'arc_primary':score_interval([r['correct'] for r in arc],resamples,seed),
            'arc_summed_secondary':score_interval([r['sum_score_correct'] for r in arc],resamples,seed),
            'gsm_exact_match':score_interval([r['correct'] for r in gsm],resamples,seed),
            'gsm_parse_invalid':sum(not r['parse_valid'] for r in gsm),
            'gsm_token_limit':sum(r['termination']=='max_new_tokens' for r in gsm),
            'gsm_generated_tokens':sum(r['generated_tokens'] for r in gsm),
            'wikitext':ppl_score(values['wikitext'],resamples,seed),
            'parameter_bytes':record['parameter_bytes'],'quantization':record['quantization'],
            'diagnostics':record['tasks'],
        }
    for label in ['4','2']:
        result['paired_comparisons'][label]={}
        for task in ['arc','gsm']:
            b=data['fp16'][task];q=data[label][task]
            result['paired_comparisons'][label][task]=paired_comparison(
                [r['correct'] for r in b],[r['correct'] for r in q],
                [r['prediction'] for r in b],[r['prediction'] for r in q],
                minimum_correct=config['analysis']['minimum_baseline_correct_for_recovery'],resamples=resamples,seed=seed)
        result['paired_comparisons'][label]['wikitext']=paired_perplexity(data['fp16']['wikitext'],data[label]['wikitext'],resamples,seed)
    suite_path=ROOT/'results/raw/pilot-unit-tests.xml'
    if suite_path.exists():
        suite=ET.parse(suite_path).getroot().find('testsuite')
        result['software_validation_before_inference']={k:int(suite.attrib[k]) for k in ['tests','failures','errors','skipped']}
    final_suite_path=ROOT/'results/raw/pilot-unit-tests-final.xml'
    if final_suite_path.exists():
        suite=ET.parse(final_suite_path).getroot().find('testsuite')
        result['software_validation']={k:int(suite.attrib[k]) for k in ['tests','failures','errors','skipped']}
    out.mkdir(parents=True,exist_ok=False)
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    (out/'predictions.jsonl').write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in compact),encoding='utf-8')
    (out/'wikitext-windows.json').write_text(json.dumps({k:v['wikitext'] for k,v in data.items()},indent=2)+'\n')
    raw_hashes={p.name:sha(p) for p in run.glob('*.jsonl')}
    (out/'provenance.json').write_text(json.dumps({'raw_jsonl_sha256':raw_hashes,'raw_run_json_sha256':sha(run/'run.json'),
         'config_sha256':state['config_sha256'],'manifest_sha256':state['manifest_sha256'],
         'source_snapshots_saved_with_raw_run':True,'checkpoint_sha256':state['checkpoint_sha256_before']},indent=2)+'\n')
    figures=out/'figures';figures.mkdir()
    labels=['fp16','4','2'];display=['FP16','RTN 4-bit','RTN 2-bit'];colors=['#18334e','#d69b31','#b44c48']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,3,figsize=(12.5,4.6),layout='constrained')
    for ax,metric,title in zip(axes,['wikitext','arc_primary','gsm_exact_match'],['WikiText-2 prefix\n16,376 scored tokens','ARC-Challenge\n128 fixed test questions','GSM8K strict final answer\n64 fixed test problems']):
        items=[result['variants'][k][metric] for k in labels]
        means=[r['ppl'] if metric=='wikitext' else 100*r['score'] for r in items]
        cis=[r['ci95'] if metric=='wikitext' else [100*x for x in r['ci95']] for r in items]
        ax.bar(range(3),means,color=colors,width=.65)
        ax.errorbar(range(3),means,yerr=[[max(0,m-c[0]) for m,c in zip(means,cis)],[max(0,c[1]-m) for m,c in zip(means,cis)]],fmt='none',ecolor='#222222',capsize=4)
        ax.set_xticks(range(3),display);ax.set_title(title,fontsize=11);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
        if metric=='wikitext':ax.set_yscale('log');ax.set_ylabel('Perplexity (log scale; lower is better)')
        else:ax.set_ylim(0,105);ax.set_ylabel('Score (%)')
        for x,mean,ci in zip(range(3),means,cis):
            text=f'{mean:.2f}' if metric=='wikitext' else f'{mean:.1f}%'
            ax.annotate(text,(x,mean),xytext=(0,5),textcoords='offset points',ha='center',fontsize=9)
    fig.suptitle('Exploratory Llama-3.2-1B-Instruct RTN pilot',fontsize=14)
    fig.supxlabel('Fixed subsets; 95% bootstrap intervals; weight-only group 128; reconstructed weights remain FP16',fontsize=9)
    fig.savefig(figures/'quality.png',dpi=190);fig.savefig(figures/'quality.svg');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4.4),layout='constrained')
    for ax,task,n in zip(axes,['arc','gsm'],[128,64]):
        entries=[result['paired_comparisons'][k][task] for k in ['4','2']]
        x=np.arange(2);width=.24
        ax.bar(x-width,[r['correct_to_incorrect'] for r in entries],width,label='Correct -> incorrect',color='#b44c48')
        ax.bar(x,[r['incorrect_to_correct'] for r in entries],width,label='Incorrect -> correct',color='#438a70')
        ax.bar(x+width,[r['canonical_prediction_disagreements'] for r in entries],width,label='Canonical prediction changed',color='#d69b31')
        ax.set_xticks(x,['RTN 4-bit','RTN 2-bit']);ax.set_title(f'{task.upper()}: paired against FP16 (n={n})')
        ax.set_ylabel('Number of fixed examples');ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    axes[0].legend(fontsize=8);fig.suptitle('Response changes and correctness transitions',fontsize=13)
    fig.supxlabel('GSM disagreement uses normalized numeric answers; distinct invalid outputs share a None sentinel.',fontsize=9)
    fig.savefig(figures/'paired-transitions.png',dpi=190);fig.savefig(figures/'paired-transitions.svg');plt.close(fig)
    lines=['# Pilot results: fixed real-data subsets','',
           '**Exploratory 1B pilot, not formal E1.** See the frozen [protocol](../protocol.md) and [manifest](../manifest.json).',
           '', '| Variant | WikiText subset PPL | ARC primary correct / 128 | GSM strict correct / 64 | GSM invalid / token-limited |',
           '|---|---:|---:|---:|---:|']
    for label,name in zip(labels,display):
        r=result['variants'][label]
        lines.append(f"| {name} | {r['wikitext']['ppl']:.3f} | {round(r['arc_primary']['score']*128)}/128 ({100*r['arc_primary']['score']:.2f}%) | {round(r['gsm_exact_match']['score']*64)}/64 ({100*r['gsm_exact_match']['score']:.2f}%) | {r['gsm_parse_invalid']} / {r['gsm_token_limit']} |")
    lines+=['','![Pilot quality](figures/quality.png)','','![Paired transitions](figures/paired-transitions.png)','',
            '## Paired exploratory contrasts','', '| Variant/task | Score difference (percentage points), 95% paired CI | Recovery %, 95% paired CI | C->I / I->C |',
            '|---|---|---|---|']
    for label in ['4','2']:
        for task in ['arc','gsm']:
            r=result['paired_comparisons'][label][task];ci=r['score_difference_ci95'];rec=r['recovery_percent'];rci=r['recovery_ci95_percent']
            rec_text='withheld by denominator guard' if rec is None else f'{rec:.2f}'+(' (CI withheld)' if rci is None else f' [{rci[0]:.2f}, {rci[1]:.2f}]')
            lines.append(f"| RTN {label}-bit / {task.upper()} | {100*r['score_difference']:.2f} [{100*ci[0]:.2f}, {100*ci[1]:.2f}] | {rec_text} | {r['correct_to_incorrect']} / {r['incorrect_to_correct']} |")
    lines+=['','The canonical score differences and transitions use exactly the same selected IDs. Point estimates below 95% recovery and intervals entirely below 95% are separate fields in `summary.json`. No multiplicity-adjusted or general breakpoint conclusion is claimed.','',
            '## Limits','']+['- '+text for text in result['limitations']]
    lines+=['','## Files','',
            '`summary.json` contains all aggregate and paired intervals. `predictions.jsonl` contains every compact per-example prediction and scoring observation; `wikitext-windows.json` retains loss sums/counts for each real window. `provenance.json` hashes the local full prompt/response records and frozen source snapshots. Full questions/prompts/completions remain in ignored local raw records and can be regenerated from the pinned datasets.','',
            'These results and the AI-assisted implementation still require review by the human researchers. No publication, external upload or repository visibility change is implied.']
    (out/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'output':str(out),'variants':{k:{'arc':v['arc_primary']['score'],'gsm':v['gsm_exact_match']['score'],'ppl':v['wikitext']['ppl']} for k,v in result['variants'].items()}},indent=2))


if __name__=='__main__':main()
