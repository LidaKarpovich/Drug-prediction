"""Run the original synthetic comparison; skip predictions that already exist."""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3])
    parser.add_argument('--sizes', type=int, nargs='+', default=[5000, 20000, 80000])
    parser.add_argument('--structures', nargs='+', choices=['shared', 'indep', 'notebook'],
                        default=['shared', 'indep'])
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if any(n <= 0 or n > 80000 for n in args.sizes):
        parser.error('training sizes must be between 1 and 80000')
    root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    for seed in args.seeds:
        for structure in args.structures:
            shared = ['--seed', str(seed), '--structure', structure]
            commands = []
            if not (root / f'data/synth/{structure}_s{seed}.npz').exists():
                commands.append([sys.executable, 'src/synth.py', 'gen', *shared])
            for size in args.sizes:
                for kind in ['nn', 'xgb']:
                    prediction = root / f'results/synth_tail/preds/{kind}_{structure}_s{seed}_n{size}.npz'
                    if not prediction.exists():
                        commands.append([sys.executable, 'src/synth.py', kind, *shared,
                                         '--n-train', str(size)])
            for command in commands:
                print(shlex.join(command), flush=True)
                if not args.dry_run:
                    subprocess.run(command, cwd=root, env=env, check=True)
    command = [sys.executable, 'src/synth.py', 'report']
    print(shlex.join(command), flush=True)
    if not args.dry_run:
        subprocess.run(command, cwd=root, env=env, check=True)


if __name__ == '__main__':
    main()
