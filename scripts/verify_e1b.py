"""Verify compact E1b observations, disjoint IDs and primary/secondary arithmetic."""
import argparse,json,math,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from analysis.paired import paired_comparison,paired_perplexity,score_interval
from e1b_common import digest,read_rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=ROOT/'experiments/e1b-3b-group-size-v1/results')
    f=parser.parse_args().results;s=json.loads((f/'summary.json').read_text());c=s['config'];a=c['analysis']
    manifest_path=ROOT/'experiments'/s['experiment_id']/'manifest.json'
    assert digest(manifest_path)==s['manifest_sha256'];m=json.loads(manifest_path.read_text())
    assert digest(ROOT/'experiments'/s['experiment_id']/'protocol.md')==s['protocol_sha256']
    predictions=read_rows(f/'predictions.jsonl');windows=json.loads((f/'wikitext-windows.json').read_text());data={}
    for label in c['variants']:
        rows=[r for r in predictions if r['variant']==label];data[label]=rows
        assert len(rows)==200 and len({r['example_id'] for r in rows})==200
        for r,e in zip(rows,m['tasks']['gsm']['selection']):
            assert all(r[k]==e[k] for k in ['example_id','row_index','question_sha256','gold'])
            assert r['row_index'] not in m['excluded_indices']
            assert r['correct']==(r['prediction']==r['gold']) and r['parse_valid']==(r['prediction'] is not None)
        v=s['variants'][label]
        assert score_interval([r['correct'] for r in rows],a['paired_bootstrap_resamples'],a['seed'])==v['gsm_exact_match']
        assert sum(r['correct'] for r in rows)==v['gsm_correct']
        assert sum(not r['parse_valid'] for r in rows)==v['gsm_parse_invalid']
        assert sum(r['termination']=='max_new_tokens' for r in rows)==v['gsm_token_limit']
        w=windows[label];assert len(w)==len(m['tasks']['wikitext']['windows'])
        assert sum(r['target_count'] for r in w)==v['wikitext']['target_count']==m['tasks']['wikitext']['scored_targets']
        assert math.isclose(math.exp(sum(r['nll_sum'] for r in w)/sum(r['target_count'] for r in w)),v['wikitext']['ppl'],rel_tol=1e-12)
        if label!='fp16':
            d=v['weight_diagnostics'];energy=sum(r['original_squared_sum'] for r in d['per_layer']);error=sum(r['squared_error_sum'] for r in d['per_layer'])
            assert d['selected_normalized_mse']==error/energy
    def comparison(base,quant):
        b=data[base];q=data[quant]
        return paired_comparison([r['correct'] for r in b],[r['correct'] for r in q],[r['prediction'] for r in b],[r['prediction'] for r in q],
             minimum_correct=a['minimum_baseline_correct_for_recovery'],resamples=a['paired_bootstrap_resamples'],seed=a['seed'])
    assert comparison('g128','g32')==s['primary_g32_vs_g128']
    assert comparison('g128','g64')==s['secondary_g64_vs_g128']
    for label in c['variants'][1:]:
        assert comparison('fp16',label)==s['secondary_vs_fp16'][label]
        value=paired_perplexity(windows['fp16'],windows[label],a['paired_bootstrap_resamples'],a['seed'])
        value['bootstrap_unit']='paired 142 adjacent independent-context windows including short tail; descriptive exchangeable-block approximation'
        assert value==s['secondary_ppl_vs_fp16'][label]
    assert len(predictions)==800 and all(s['integrity'][k] for k in ['checkpoint_unchanged','independent_pristine_states_match','excluded_weights_preserved','evaluation_states_preserved'])
    print('VERIFIED: 800 held-out-by-our-runs predictions, 568 windows, primary/secondary paired arithmetic and disjoint IDs. This is not independent inference reproduction.')


if __name__=='__main__':main()
