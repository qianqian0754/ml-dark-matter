"""Verify the instructor-provided dataset without copying or downloading it."""
import argparse
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cdm_sidm import PROJECT
from cdm_sidm.io import digest, read_json

DEFAULT_DATA = PROJECT / 'data/bahamas_matched.pkl'
SOURCE_URL = 'https://drive.google.com/file/d/1QRngEqY3yrr5o9syF0pZfxqL9_oRHIEk/view'
RAW = read_json(PROJECT / 'results/provenance/original-artifact-index.json')['raw_dataset']


def verify_dataset(path):
    path = Path(path).resolve()
    if not path.is_file():
        raise ValueError(
            f'Dataset missing: {path}\n'
            f'Download bahamas_matched.pkl with an authorized Google account: {SOURCE_URL}\n'
            'If access is denied, request permission from the dataset owner. '
            'Place the file at data/bahamas_matched.pkl or pass its path with --data.'
        )
    size = path.stat().st_size
    if size != RAW['bytes']:
        raise ValueError(f'Dataset size mismatch at {path}: expected {RAW["bytes"]}, found {size}')
    if digest(path) != RAW['archived_source_sha256']:
        raise ValueError(f'Dataset SHA-256 mismatch at {path}')
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--verify-only', action='store_true', help='Verify the existing file (default)')
    args = parser.parse_args()
    try:
        path = verify_dataset(args.data)
    except (OSError, ValueError) as exc:
        parser.exit(1, f'{exc}\n')
    print(f'Verified {path}: {RAW["bytes"]} bytes, SHA-256 {RAW["archived_source_sha256"]}')


if __name__ == '__main__':
    main()
