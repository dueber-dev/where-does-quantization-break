"""Plot saved E1 paired intervals; keep PPL ratios separate from score recovery."""
import argparse,hashlib,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',required=True,type=Path)
    args=parser.parse_args();folder=args.results
    summary=json.loads((folder/'summary.json').read_text())
    labels=['8','6','4','3','2'];x=np.arange(5)
    fig,axes=plt.subplots(1,2,figsize=(11,4.7),layout='constrained')
    for task,name,color,offset in [('arc','ARC-Challenge','#285c89',-.04),('gsm','GSM8K strict EM','#bd6a33',.04)]:
        values=[summary['paired_comparisons'][k][task] for k in labels]
        points=np.array([r['recovery_percent'] if r['recovery_percent'] is not None else np.nan for r in values])
        lo=np.array([r['recovery_ci95_percent'][0] if r['recovery_ci95_percent'] is not None else np.nan for r in values])
        hi=np.array([r['recovery_ci95_percent'][1] if r['recovery_ci95_percent'] is not None else np.nan for r in values])
        axes[0].plot(x+offset,points,'o-',label=name,color=color)
        axes[0].vlines(x+offset,lo,hi,color=color,alpha=.7)
    axes[0].axhline(100,color='gray',linewidth=1,label='FP16 reference')
    axes[0].axhline(95,color='#b44c48',linestyle='--',linewidth=1,label='95% convention')
    axes[0].set_ylabel('Accuracy recovery relative to FP16 (%)')
    axes[0].set_title('Paired task recovery and 95% intervals')
    axes[0].legend(fontsize=8)
    values=[summary['paired_comparisons'][k]['wikitext'] for k in labels]
    axes[1].plot(x,[r['ppl_ratio'] for r in values],'o-',color='#438a70')
    axes[1].vlines(x,[r['ppl_ratio_ci95'][0] for r in values],[r['ppl_ratio_ci95'][1] for r in values],color='#438a70')
    axes[1].axhline(1,color='gray',linewidth=1)
    axes[1].set_yscale('log');axes[1].set_ylabel('PPL ratio, quantized / FP16 (log scale)')
    axes[1].set_title('Perplexity diagnostic; lower is better')
    for ax in axes:
        ax.set_xticks(x,[k+'-bit' for k in labels]);ax.set_xlabel('Independently reconstructed precision')
        ax.grid(axis='y',alpha=.2);ax.spines[['top','right']].set_visible(False)
    fig.suptitle('E1: Llama-3.2-3B-Instruct, weight-only RTN group 128')
    fig.supxlabel('Descriptive, unadjusted intervals; fake quantization retains FP16 storage. PPL is not a task-failure definition.',fontsize=9)
    target=folder/'figures/recovery.png'
    if target.exists():raise FileExistsError('Refusing to replace an existing figure')
    fig.savefig(target,dpi=190);fig.savefig(target.with_suffix('.svg'));plt.close(fig)
    provenance={'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'summary_sha256':hashlib.sha256((folder/'summary.json').read_bytes()).hexdigest(),
                'statistics_recomputed':False,'source':'Saved complete E1 paired estimates/intervals'}
    (folder/'figures/recovery-provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')


if __name__=='__main__':main()
