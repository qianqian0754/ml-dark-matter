"""Run Stage 6 using existing Stage 5 development-only U-Net forecasts."""
import argparse
from pathlib import Path

from .experiment import run
from .source import load_stage5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cache', 'cv', 'out'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true', help='Require a completed Stage 5 smoke source')
    parser.add_argument('--phase', choices=('calibrate','assess','all'), default='all')
    args = parser.parse_args()
    if any(args.out.resolve().is_relative_to(path.resolve()) for path in (args.cv, args.cache)):
        parser.error('Choose a new experiment directory outside the Stage 5 run and cache')
    source = load_stage5(args.cache, args.cv, args.smoke)
    result = run(source, args.out, args.phase)
    print(result.resolve())


if __name__ == '__main__':
    main()
