"""Evaluate and select from verified existing development OOF predictions only."""
import argparse
from pathlib import Path

from .evaluate import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cache','cv','final-cv','out'):
        parser.add_argument(f'--{name}',required=True,type=Path)
    parser.add_argument('--historical-benchmark',type=Path)
    parser.add_argument('--archive-root',type=Path,help='Local mirror of absolute paths in verified receipts')
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    result = run(args.cache,args.cv,args.final_cv,args.out,args.smoke,args.historical_benchmark,args.archive_root)
    print(f'Best reconstruction: {result["best_reconstruction_model"]}')
    print(f'Balanced physics-guided: {result["balanced_physics_guided_model"]}')
    print(args.out/'report/index.html')


if __name__=='__main__':
    main()
