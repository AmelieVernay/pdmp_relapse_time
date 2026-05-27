#!/usr/bin/env python3
"""
run_one_rep.py
Run exactly one simulation replicate and save results.
Called by the PBS array job; each array task is one replicate.

Usage:
  python run_one_rep.py --task-id 42 --config config_full.json --out-dir /scratch/PROJECT/results
"""
import argparse, json, sys
import pandas as pd
import numpy as np
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--task-id',  type=int, required=True,
                   help='PBS_ARRAY_INDEX (used as replicate ID)')
    p.add_argument('--config',   default='config_full.json',
                   help='Path to JSON config file')
    p.add_argument('--out-dir',  default='./results',
                   help='Parent results directory; rep saved in out-dir/rep_{task_id}/')
    return p.parse_args()


def main():
    args = parse_args()

    # Load config
    with open(args.config) as f:
        cfg_dict = json.load(f)

    # Add revised_analysis/ and pdmp_relapse_time/code/ to path.
    # pdmp_relapse_time/ must sit alongside revised_analysis/ under the same parent.
    script_dir   = Path(__file__).resolve().parent.parent   # .../revised_analysis/
    pdmp_code    = script_dir.parent / 'pdmp_relapse_time' / 'code'
    if not pdmp_code.exists():
        raise FileNotFoundError(
            f'pdmp_relapse_time/code not found at {pdmp_code}\n'
            f'Upload it with:\n'
            f'  rsync -av ~/Dropbox/.../Code/pdmp_relapse_time/ '
            f'ac3047@gadi.nci.org.au:{pdmp_code.parent}/')
    sys.path.insert(0, str(pdmp_code))    # must come first so 'simulate' is importable
    sys.path.insert(0, str(script_dir))

    from run_full_comparison import run_one_rep, CFG

    # Build config (override CFG defaults with config_full.json values)
    cfg = dict(CFG)
    cfg.update(cfg_dict)
    cfg['n_reps'] = 1  # always 1 per task

    rep_dir = Path(args.out_dir) / f'rep_{args.task_id:04d}'
    rep_dir.mkdir(parents=True, exist_ok=True)

    print(f'[task {args.task_id}] Running one replicate -> {rep_dir}')
    metrics, errors, km, true_km = run_one_rep(cfg)

    # Tag with replicate ID
    for m in metrics:
        m['rep'] = args.task_id

    # Save metrics
    pd.DataFrame(metrics).to_csv(rep_dir / 'metrics.csv', index=False)

    # Save pooled errors
    combined = pd.concat(
        [df.assign(method=mn, rep=args.task_id)
         for mn, df in errors.items()],
        ignore_index=True)
    combined.to_csv(rep_dir / 'errors.csv', index=False)

    # Save km data
    km_save = {mn: {'T': [float(x) for x in T], 'E': [int(e) for e in E]}
               for mn, (T, E) in km.items()}
    with open(rep_dir / 'km_data.json', 'w') as f:
        json.dump(km_save, f)

    # Save true km data
    with open(rep_dir / 'true_km_data.json', 'w') as f:
        json.dump({str(k): v for k, v in true_km.items()}, f)

    print(f'[task {args.task_id}] Done. Results in {rep_dir}')


if __name__ == '__main__':
    main()
