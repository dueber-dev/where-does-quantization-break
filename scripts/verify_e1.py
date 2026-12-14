"""Verify curated E1 metrics from saved per-example evidence, without a model/GPU."""
from __future__ import annotations
import argparse,hashlib,json,math
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from analysis.paired import score_interval,paired_comparison,paired_perplexity


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=ROOT/'experiments/e1-3b-rtn-v1/results')
    args=parser.parse_args();folder=args.results
    summary=json.loads((folder/'summary.json').read_text())
    predictions=[json.loads(t) for t in (folder/'predictions.jsonl').read_text().splitlines() if t.strip()]
    windows=json.loads((folder/'wikitext-windows.json').read_text())
    manifest_path=ROOT/'experiments'/summary['experiment_id']/'manifest.json'
    assert hashlib.sha256(manifest_path.read_bytes()).hexdigest()==summary['manifest_sha256']
    manifest=json.loads(manifest_path.read_text())
    config=summary['config'];resamples=config['analysis']['paired_bootstrap_resamples'];seed=config['seed']
    tasks={}
    for label in ['fp16','8','6','4','3','2']:
        tasks[label]={}
        for task,field in [('arc','arc_primary'),('gsm','gsm_exact_match')]:
            selected=[r for r in predictions if str(r['variant'])==label and r['task']==task]
            assert len(selected)==config[task]['n']
            expected=manifest['tasks'][task]['selection']
            assert len({r['example_id'] for r in selected})==len(expected)
            for row,item in zip(selected,expected):
                assert row['example_id']==item['example_id'] and row['question_sha256']==item['question_sha256']
                assert row['gold']==item['gold'] and row['correct']==(row['prediction']==row['gold'])
            score=score_interval([r['correct'] for r in selected],resamples,seed)
            assert score==summary['variants'][label][field]
            if task=='arc':
                secondary=score_interval([r['sum_score_correct'] for r in selected],resamples,seed)
                assert secondary==summary['variants'][label]['arc_summed_secondary']
            else:
                assert sum(not r['parse_valid'] for r in selected)==summary['variants'][label]['gsm_parse_invalid']
                assert sum(r['termination']=='max_new_tokens' for r in selected)==summary['variants'][label]['gsm_token_limit']
            tasks[label][task]=selected
        total=sum(r['nll_sum'] for r in windows[label]);count=sum(r['target_count'] for r in windows[label])
        assert count==manifest['tasks']['wikitext']['scored_targets']
        assert math.isclose(math.exp(total/count),summary['variants'][label]['wikitext']['ppl'],rel_tol=1e-12)
    for label in ['8','6','4','3','2']:
        for task in ['arc','gsm']:
            b=tasks['fp16'][task];q=tasks[label][task]
            comparison=paired_comparison([r['correct'] for r in b],[r['correct'] for r in q],
                [r['prediction'] for r in b],[r['prediction'] for r in q],
                minimum_correct=config['analysis']['minimum_baseline_correct_for_recovery'],resamples=resamples,seed=seed)
            assert comparison==summary['paired_comparisons'][label][task]
        comparison=paired_perplexity(windows['fp16'],windows[label],resamples,seed)
        comparison['bootstrap_unit']='paired non-overlapping windows up to 2048 tokens, including final short window; exchangeable-block descriptive approximation'
        assert comparison==summary['paired_comparisons'][label]['wikitext']
    assert len(predictions)==6*(config['arc']['n']+config['gsm']['n'])
    assert all(summary['integrity'][key] for key in ['checkpoint_file_unchanged','independently_identical_initial_states','excluded_state_unchanged','model_state_unchanged_during_evaluation'])
    print(f"VERIFIED: {len(predictions)} real per-example predictions, full-test WikiText window records, primary/secondary scores and paired intervals.")
    print('This validates arithmetic and artifact consistency; full independent inference reproduction still needs official model access.')


if __name__=='__main__':main()
