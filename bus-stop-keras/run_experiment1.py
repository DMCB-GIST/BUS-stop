"""Run paired T comparisons in separate processes, or summarize saved results.

Uses only the standard library so planning and summarizing need no GPU packages.
"""

import argparse
import csv
import json
import os
from pathlib import Path
import shlex
import statistics
import subprocess
import sys
from datetime import datetime, timezone


SCRIPT_DIR = Path(__file__).resolve().parent
METRICS = ('test_accuracy', 'test_loss', 'selected_epoch', 'total_seconds',
           'preliminary_seconds', 'main_seconds')


def summarize(directories):
    """Reject duplicate seeds or mixed setups instead of silently pooling them."""
    paths = sorted({path.resolve() for directory in directories
                    for path in Path(directory).glob('T*_seed*.json')})
    if not paths:
        raise ValueError('No T*_seed*.json results found in the supplied directories')
    groups = {}
    reference = None
    for path in paths:
        result = json.loads(path.read_text(encoding='utf-8'))
        config = result['config']
        comparable = {key: value for key, value in config.items()
                      if key not in ('T', 'seed', 'log_prefix', 'results_file')}
        signature = (comparable, result['data_counts'], result['environment'])
        if reference is None:
            reference = signature
        elif signature != reference:
            raise ValueError('Different configurations or environments: {}'.format(path))
        group = groups.setdefault(config['T'], {})
        if config['seed'] in group:
            raise ValueError('Duplicate T={}, seed={}'.format(config['T'], config['seed']))
        group[config['seed']] = result

    rows = []
    for runs, by_seed in sorted(groups.items()):
        row = {'T': runs, 'n': len(by_seed), 'seeds': ','.join(map(str, sorted(by_seed)))}
        for metric in METRICS:
            values = [result[metric] for result in by_seed.values()]
            row[metric + '_mean'] = statistics.mean(values)
            # One observation cannot estimate variability; do not report a misleading zero.
            row[metric + '_sd'] = statistics.stdev(values) if len(values) > 1 else ''
        rows.append(row)
    if len({tuple(sorted(group)) for group in groups.values()}) > 1:
        print('WARNING: T settings have different seed sets; complete paired runs before comparison.',
              file=sys.stderr)
    return rows


def print_summary(rows):
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', nargs='+', type=int, default=[0])
    parser.add_argument('--T', nargs='+', type=int, default=[5, 10, 15])
    parser.add_argument('--epochs', type=int, default=50,
                        help='Use 2 only for a smoke test; use 50 for report runs')
    parser.add_argument('--output-dir', type=Path,
                        help='New directory for this batch; refuses existing directories')
    parser.add_argument('--dry-run', action='store_true', help='Print commands without creating files')
    parser.add_argument('--summarize', nargs='+', type=Path,
                        help='Summarize existing batch directories without training')
    args = parser.parse_args()
    if args.summarize:
        try:
            print_summary(summarize(args.summarize))
        except (ValueError, KeyError) as error:
            parser.error(str(error))
        return
    if args.epochs < 1 or any(t < 1 for t in args.T):
        parser.error('epochs and T must be positive')
    if any(not 0 <= seed < 2**32 for seed in args.seeds):
        parser.error('seeds must be between 0 and 2**32 - 1')
    if len(set(args.T)) != len(args.T) or len(set(args.seeds)) != len(args.seeds):
        parser.error('T values and seeds must not contain duplicates')

    batch_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output_dir = (args.output_dir or SCRIPT_DIR / 'results' / ('experiment1_' + batch_id)).resolve()
    if output_dir.exists():
        parser.error('output-dir already exists; use a new directory to preserve previous results')
    if not args.dry_run:
        output_dir.mkdir(parents=True)
    for seed in args.seeds:
        for runs in args.T:
            run_id = 'T{}_seed{}'.format(runs, seed)
            command = [sys.executable, str(SCRIPT_DIR / 'main.py'),
                       '--task', 'SST-2', '--data_path', 'bal/0',
                       '--pt_model_checkpoint', './params/bert_tf/',
                       '--epochs', str(args.epochs), '--T', str(runs), '--n_base', '1',
                       '--batch_size', '16', '--seed', str(seed), '--verbose', '1',
                       '--log_prefix', 'experiment1_{}_{}_'.format(batch_id, run_id),
                       '--results_file', str(output_dir / (run_id + '.json'))]
            print(shlex.join(command), flush=True)
            if args.dry_run:
                continue
            # Hash seeding must be set before Python starts. A fresh process also releases
            # GPU memory between configurations. Fail fast and retain completed results.
            environment = dict(os.environ, TF_USE_LEGACY_KERAS='1', PYTHONHASHSEED=str(seed))
            subprocess.run(command, cwd=SCRIPT_DIR, env=environment, check=True)
    if not args.dry_run:
        rows = summarize([output_dir])
        with (output_dir / 'summary.csv').open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print_summary(rows)
        print('Results saved in {}'.format(output_dir), file=sys.stderr)


if __name__ == '__main__':
    main()
