"""Check public completions, option scores and losses against compact evidence."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from evaluation.benchmarks import extract_gsm_answer
from export_public_observations import RECORDED_RUNS, FIELDS, digest, read_rows


def check_experiment(experiment, raw_root=None):
    base = ROOT / 'experiments' / experiment
    folder = base / 'observations'
    manifest = json.loads((folder / 'manifest.json').read_text())
    assert manifest['experiment_id'] == experiment
    assert manifest['source_run'] == RECORDED_RUNS[experiment]
    provenance_path = base / 'results/provenance.json'
    assert digest(provenance_path) == manifest['provenance_sha256']
    assert digest(ROOT / 'scripts/export_public_observations.py') == manifest['export_script_sha256']
    provenance = json.loads(provenance_path.read_text())
    public = {}
    for filename, record in manifest['exports'].items():
        task = filename.removesuffix('.jsonl')
        assert task in FIELDS and record['fields'] == FIELDS[task]
        assert digest(folder / filename) == record['sha256']
        rows = read_rows(folder / filename)
        assert len(rows) == record['rows']
        assert all(set(row) == set(FIELDS[task]) for row in rows)
        public[task] = rows
    expected_sources = {k: v for k, v in provenance['raw_jsonl_sha256'].items() if not k.endswith('-gsm-batches.jsonl')}
    assert set(manifest['source_jsonl']) == set(expected_sources)
    for filename, expected in expected_sources.items():
        record = manifest['source_jsonl'][filename]
        assert record['sha256'] == expected
        if raw_root is not None:
            source = raw_root / RECORDED_RUNS[experiment] / filename
            assert digest(source) == expected
            task = record['export'].removesuffix('.jsonl')
            originals = read_rows(source)
            assert len(originals) == record['rows']
            projected = [{key: row[key] for key in FIELDS[task]} for row in originals]
            observed = [row for row in public[task] if row['variant'] == originals[0]['variant']]
            assert projected == observed, filename
    for task, rows in public.items():
        assert len(rows) == sum(r['rows'] for r in manifest['source_jsonl'].values() if r['export'] == f'{task}.jsonl')
    compact = read_rows(base / 'results/predictions.jsonl')
    observations = {(task, row['variant'], row['example_id']): row
                    for task in ('arc', 'gsm') for row in public.get(task, [])}
    assert len(observations) == len(compact)
    for row in compact:
        task = row.get('task', 'gsm')
        observed = observations[(task, row['variant'], row['example_id'])]
        assert all(observed[key] == value for key, value in row.items() if key != 'task')
        if task == 'gsm':
            assert extract_gsm_answer(observed['completion']) == observed['prediction']
            assert observed['correct'] == (observed['prediction'] == observed['gold'])
            assert observed['parse_valid'] == (observed['prediction'] is not None)
    compact_windows = json.loads((base / 'results/wikitext-windows.json').read_text())
    # JSON object keys are strings; original numeric precision labels stay numeric
    # in observation rows. Normalize lookup keys without changing saved values.
    window_lookup = {(str(row['variant']), row['window_id']): row for row in public['wikitext']}
    assert len(window_lookup) == sum(map(len, compact_windows.values()))
    for variant, windows in compact_windows.items():
        for row in windows:
            observed = window_lookup[(variant, row['window_id'])]
            assert all(observed[key] == value for key, value in row.items())
    print(f'VERIFIED public {experiment}: {len(compact)} task observations, {len(window_lookup)} loss windows; exact saved-completion rescoring.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-root', type=Path, help='Optional private raw root for exact projection comparison')
    args = parser.parse_args()
    for experiment in RECORDED_RUNS:
        check_experiment(experiment, args.raw_root)


if __name__ == '__main__':
    main()
