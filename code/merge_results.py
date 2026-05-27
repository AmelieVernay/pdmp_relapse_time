#!/usr/bin/env python3
"""
merge_results.py
Merge all per-replicate results (rep_XXXX/) into a single combined result.
Run after the PBS array job has finished.

Usage:
  python merge_results.py --results-dir /scratch/PROJECT/results --out-dir /scratch/PROJECT/merged
  python merge_results.py  # uses defaults below
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

RESULTS_DIR = Path('./results')
OUT_DIR     = Path('./results/merged')

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--results-dir', default=str(RESULTS_DIR))
    p.add_argument('--out-dir',     default=str(OUT_DIR))
    return p.parse_args()


def main():
    args = parse_args()
    results_dir = Path(args.results_dir)
    out_dir     = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rep_dirs = sorted(results_dir.glob('rep_*'))
    if not rep_dirs:
        print(f'No rep_* directories found in {results_dir}')
        return
    print(f'Found {len(rep_dirs)} replicate directories.')

    all_metrics  = []
    all_errors   = []
    all_km       = {}     # method -> (T_list, E_list)
    all_true_km  = {'T': [], 'E': []}

    for rep_dir in rep_dirs:
        metrics_path  = rep_dir / 'metrics.csv'
        errors_path   = rep_dir / 'errors.csv'
        km_path       = rep_dir / 'km_data.json'
        true_km_path  = rep_dir / 'true_km_data.json'

        if not metrics_path.exists():
            print(f'  WARNING: {rep_dir} missing metrics.csv — skipping.')
            continue

        all_metrics.append(pd.read_csv(metrics_path))

        if errors_path.exists():
            all_errors.append(pd.read_csv(errors_path))

        if km_path.exists():
            with open(km_path) as f:
                km_raw = json.load(f)
            for mn, v in km_raw.items():
                existing_T, existing_E = all_km.get(mn, ([], []))
                all_km[mn] = (list(existing_T) + v['T'],
                              list(existing_E) + v['E'])

        if true_km_path.exists():
            with open(true_km_path) as f:
                tkm = json.load(f)
            all_true_km['T'].extend(tkm.get('T', []))
            all_true_km['E'].extend(tkm.get('E', []))

    # ── Combine and save ──────────────────────────────────────────────────────
    # Add sys.path for summary table generation
    script_dir = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(script_dir))

    metrics_df = pd.concat(all_metrics, ignore_index=True)
    metrics_df.to_csv(out_dir / 'all_reps_metrics.csv', index=False)

    if 'visit_every' not in metrics_df.columns:
        metrics_df['visit_every'] = 30   # backward compat
    agg = (metrics_df.groupby(['method', 'visit_every'])
           .agg(sensitivity_mean=('sensitivity', 'mean'),
                sensitivity_std =('sensitivity', 'std'),
                specificity_mean=('specificity', 'mean'),
                specificity_std =('specificity', 'std'),
                ari_mean        =('ari',         'mean'),
                ari_std         =('ari',         'std'),
                l1_mean         =('l1_distance', 'mean'),
                l1_std          =('l1_distance', 'std'),
                compute_time_s  =('compute_time','mean'))
           .reset_index())
    agg.to_csv(out_dir / 'summary_table.csv', index=False)

    if all_errors:
        pd.concat(all_errors, ignore_index=True).to_csv(
            out_dir / 'pooled_errors.csv', index=False)

    km_save = {mn: {'T': T, 'E': E} for mn, (T, E) in all_km.items()}
    with open(out_dir / 'km_data.json', 'w') as f:
        json.dump(km_save, f)

    with open(out_dir / 'true_km_data.json', 'w') as f:
        json.dump(all_true_km, f)

    print(f'\n── Summary ({len(rep_dirs)} replicates merged) ──')
    print(agg.to_string(index=False))
    print(f'\nMerged results saved to {out_dir}')
    print('Run make_figures.py to regenerate plots:')
    print(f'  python ../make_figures.py {out_dir}')


if __name__ == '__main__':
    main()
