"""Check the explicit publication file list, hashes and optional Git index scope."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-index', action='store_true', help='After manual staging, require index paths/blobs to match the snapshot')
    args = parser.parse_args()
    manifest = json.loads((ROOT / 'PUBLIC_FILES.json').read_text())
    names = manifest['files']
    assert len(names) == len(set(names))
    assert set(manifest['sha256']) == set(names) - {'PUBLIC_FILES.json'}
    for name in names:
        relative = Path(name)
        assert not relative.is_absolute() and '..' not in relative.parts
        path = ROOT / relative
        assert path.is_file() and not path.is_symlink(), name
        if name != 'PUBLIC_FILES.json':
            assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest['sha256'][name], name
    if args.check_index:
        indexed = subprocess.check_output(['git', 'ls-files', '--cached', '-z'], cwd=ROOT).decode().split('\0')
        assert set(indexed) - {''} == set(names), 'Index paths differ from PUBLIC_FILES.json; inspect staged files.'
        # Git may normalize CRLF to LF. Compare the staged blob against Git's
        # filtered working-tree object rather than an unfiltered byte digest.
        for name in names:
            staged = subprocess.check_output(['git', 'rev-parse', ':' + name], cwd=ROOT).strip()
            working = subprocess.check_output(['git', 'hash-object', '--', name], cwd=ROOT).strip()
            assert staged == working, 'Index differs from reviewed working file: ' + name
    print(f'VERIFIED: {len(names)} publication files and declared SHA-256 hashes; ' + ('index matches.' if args.check_index else 'no Git mutation performed.'))


if __name__ == '__main__':
    main()
