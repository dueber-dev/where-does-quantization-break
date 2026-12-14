"""Validate executed artifacts, analyze a complete E1 run and verify compact metrics."""
from __future__ import annotations
import argparse, hashlib, json, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle,'sha256').hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    run=args.run.resolve(); output=args.output.resolve()
    state=json.loads((run/'run.json').read_text())
    if not state['passed'] or len(state['runs'])!=6 or not all(r.get('completed') for r in state['runs']):
        raise ValueError('E1 computational sweep is incomplete; no final analysis created')
    if state['config']['variants']!=['fp16',8,6,4,3,2]:
        raise ValueError('Unexpected E1 variants')
    for name,expected in state['source_sha256'].items():
        if sha(run/'source'/name)!=expected or sha(ROOT/name)!=expected:
            raise ValueError('Executed/current source mismatch: '+name)
    for name,field in [('config.yaml','config_sha256'),('manifest.json','manifest_sha256'),('protocol.md','protocol_sha256')]:
        if sha(run/name)!=state[field]:
            raise ValueError('Preserved run artifact mismatch: '+name)
    for record in state['runs']:
        if len(record['raw_sha256'])!=4:
            raise ValueError('Missing final task records')
        for name,expected in record['raw_sha256'].items():
            if sha(run/name)!=expected:
                raise ValueError('Raw observation mismatch: '+name)
    subprocess.run([sys.executable,str(ROOT/'scripts/analyze_e1.py'),'--run',str(run),'--output',str(output)],check=True,cwd=ROOT)
    subprocess.run([sys.executable,str(ROOT/'scripts/verify_e1.py'),'--results',str(output)],check=True,cwd=ROOT)
    print('Computational evidence verified. Human annotations, figure inspection and Git actions remain separate.')


if __name__=='__main__': main()
