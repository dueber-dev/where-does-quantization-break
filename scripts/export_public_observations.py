"""Export recorded observations without copied benchmark prompts or local logs.

This is a deterministic publication projection, not a byte-identical raw-run copy.
Original source JSONL hashes must match the recorded result provenance.
"""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECORDED_RUNS = {
    'pilot-1b-rtn-v1': 'pilot-1b-rtn-v1-55512a38065d',
    'e1-3b-rtn-v1': 'e1-3b-rtn-v1-424228f93ffc',
    'e1b-3b-group-size-v1': 'e1b-3b-group-size-v1-8d771ce95c08',
}
BASE = ['variant', 'example_id', 'row_index', 'question_sha256', 'gold', 'prediction', 'correct']
FIELDS = {
    'arc': BASE + ['sum_score_prediction', 'sum_score_correct', 'option_scores'],
    'gsm': BASE + ['parse_valid', 'termination', 'generated_tokens', 'batch_id', 'output_token_ids', 'completion'],
    'wikitext': ['variant', 'window_id', 'start', 'nll_sum', 'target_count'],
}


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-root', type=Path, default=ROOT / 'results/raw')
    parser.add_argument('--destination-root', type=Path, default=ROOT / 'experiments')
    args = parser.parse_args()
    for experiment, run_name in RECORDED_RUNS.items():
        provenance = json.loads((ROOT / 'experiments' / experiment / 'results/provenance.json').read_text())
        source = args.raw_root / run_name
        destination = args.destination_root / experiment / 'observations'
        if destination.exists():
            raise FileExistsError(f'Preserve existing export: {destination}')
        grouped = {}
        source_files = {}
        # Validate all sources and prepare rows before creating this export.
        for filename, expected in sorted(provenance['raw_jsonl_sha256'].items()):
            if filename.endswith('-gsm-batches.jsonl'):
                continue  # Operational timing is not a quality/speedup outcome.
            task = next((t for t in FIELDS if filename.endswith(f'-{t}.jsonl')), None)
            if task is None:
                raise ValueError(f'Unrecognized scientific record: {filename}')
            original = source / filename
            if digest(original) != expected:
                raise ValueError(f'Recorded source hash mismatch: {filename}')
            rows = read_rows(original)
            for row in rows:
                projected = {key: row[key] for key in FIELDS[task]}
                grouped.setdefault(task, []).append(projected)
            source_files[filename] = {'sha256': expected, 'rows': len(rows), 'export': f'{task}.jsonl'}
        destination.mkdir(parents=True)
        exports = {}
        for task, rows in grouped.items():
            path = destination / f'{task}.jsonl'
            with path.open('x', encoding='utf-8', newline='\n') as handle:
                for row in rows:
                    handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            exports[path.name] = {'sha256': digest(path), 'rows': len(rows), 'fields': FIELDS[task]}
        manifest = {
            'experiment_id': experiment,
            'source_run': run_name,
            'kind': 'public observation-level projection of recorded local raw JSONL',
            'values_preserved': 'All included values, generated completions and output token IDs are unchanged.',
            'omitted': ['copied benchmark prompts', 'input/context token IDs', 'ARC choice text',
                        'batch timing exports', 'run state and machine/controller logs', 'private source snapshots'],
            'source_jsonl': source_files,
            'exports': exports,
            'provenance_sha256': digest(ROOT / 'experiments' / experiment / 'results/provenance.json'),
            'export_script_sha256': digest(Path(__file__)),
        }
        (destination / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
        print(f'EXPORTED {experiment}: ' + ', '.join(f'{k}={v["rows"]}' for k, v in exports.items()))


if __name__ == '__main__':
    main()
