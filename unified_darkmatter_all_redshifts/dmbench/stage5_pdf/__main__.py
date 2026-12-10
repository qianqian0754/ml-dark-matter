"""Consolidate completed Stage 5 evaluation outputs in a PDF."""
import argparse
from pathlib import Path

from .document import build_pdf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cache', 'run', 'results'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    output = args.output or args.results / 'stage5_report.pdf'
    build_pdf(args.cache, args.run, args.results, output)
    print(output.resolve())


if __name__ == '__main__':
    main()
