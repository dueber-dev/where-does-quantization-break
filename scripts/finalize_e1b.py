"""Gate E1b analysis on complete original artifacts, then verify compact outputs."""
import argparse,json,subprocess,sys
from pathlib import Path
from e1b_common import digest
ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True,type=Path);parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args();run=args.run.resolve();state=json.loads((run/'run.json').read_text())
    if not state['passed'] or len(state['runs'])!=4 or not all(r.get('completed') for r in state['runs']):
        raise ValueError('E1b incomplete; no final analysis created')
    for rel,expected in state['source_sha256'].items():assert digest(ROOT/rel)==digest(run/'source'/rel)==expected,rel
    for filename,field in [('config.yaml','config_sha256'),('manifest.json','manifest_sha256'),('protocol.md','protocol_sha256'),('reference-e1.json','reference_sha256')]:
        assert digest(run/filename)==state[field],filename
    for record in state['runs']:
        assert len(record['raw_sha256'])==3
        for filename,expected in record['raw_sha256'].items():assert digest(run/filename)==expected,filename
    subprocess.run([sys.executable,str(ROOT/'scripts/analyze_e1b.py'),'--run',str(run),'--output',str(args.output.resolve())],check=True,cwd=ROOT)
    subprocess.run([sys.executable,str(ROOT/'scripts/verify_e1b.py'),'--results',str(args.output.resolve())],check=True,cwd=ROOT)


if __name__=='__main__':main()
