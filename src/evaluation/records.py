"""Atomic per-observation checkpoints; refuse conflicting recomputation."""
import json
import os
from pathlib import Path


def atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


class ObservationStore:
    def __init__(self, root):
        self.root = Path(root)

    def path(self, label, task, index):
        if task not in {'arc', 'gsm', 'wikitext', 'gsm-batches'}:
            raise ValueError('Unknown observation task')
        if label not in {'fp16', '8', '6', '4', '3', '2'} or index < 0:
            raise ValueError('Invalid variant/index')
        return self.root / label / task / f'{index:06d}.json'

    def get(self, label, task, index):
        path = self.path(label, task, index)
        return json.loads(path.read_text(encoding='utf-8')) if path.exists() else None

    def put(self, label, task, index, value):
        old = self.get(label, task, index)
        if old is not None:
            if old != value:
                raise ValueError('Recomputed observation differs from preserved checkpoint')
            return
        atomic_json(self.path(label, task, index), value)

    def export(self, label, task, count, path):
        found = sorted(self.path(label, task, 0).parent.glob('*.json'))
        if len(found) != count:
            raise ValueError('Missing/extra observation checkpoints')
        values = [self.get(label, task, i) for i in range(count)]
        if any(value is None for value in values):
            raise ValueError('Observation sequence has gaps')
        text = ''.join(json.dumps(value, ensure_ascii=False, allow_nan=False)+'\n' for value in values)
        temporary = Path(str(path)+'.tmp')
        temporary.write_text(text, encoding='utf-8')
        temporary.replace(path)
