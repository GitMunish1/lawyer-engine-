"""Retrieve pinned Qwen weights or validate a local copy without a network call."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOCK = json.loads((ROOT / 'model/lock.json').read_text())
REVISION = LOCK['revision']


def verify(folder):
    for name, expected in LOCK['files'].items():
        path = Path(folder) / name
        if not path.is_file() or path.stat().st_size != expected['bytes']:
            raise ValueError(f'Missing or incomplete file: {path}')
        with path.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != expected['sha256']:
                raise ValueError(f'Checksum mismatch: {path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, default=ROOT / 'weights')
    parser.add_argument('--offline', action='store_true')
    args = parser.parse_args()
    if not args.offline:
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id=LOCK['repo'], revision=REVISION,
                          local_dir=args.folder, allow_patterns=list(LOCK['files']))
    verify(args.folder)
    print(f'Verified {LOCK["repo"]} at {REVISION}')
