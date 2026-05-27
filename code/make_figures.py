#!/usr/bin/env python3
"""
make_figures.py
Regenerate comparison figures from saved simulation results.
No re-simulation needed.

Usage:
  python make_figures.py                        # uses RESULTS_DIR below
  python make_figures.py results/full           # pass results dir as argument
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from scipy.stats import weibull_min
from lifelines import KaplanMeierFitter

# ── Configuration ─────────────────────────────────────────────────────────────
RESULTS_DIR = Path('results/test')
W_SHAPE  = 4.69
W_SCALE  = 1650.0
SENTINEL = 200

METHOD_ORDER  = ['PDMP', 'PWR', 'Threshold-2', 'Threshold-5', 'Threshold-10',
                 'HMM', 'Changepoint']
METHOD_COLORS = {
    'PDMP':         '#2196F3',
    'PWR':          '#FF9800',
    'Threshold-2':  '#9C27B0',
    'Threshold-5':  '#E91E63',
    'Threshold-10': '#795548',
    'HMM':          '#4CAF50',
    'Changepoint':  '#607D8B',
}
KM_EXCLUDE = {'HMM', 'Changepoint'}   # no valid survival estimate for these

# ── Helpers ───────────────────────────────────────────────────────────────────

def true_survival(t):
    return weibull_min.sf(t, c=W_SHAPE, scale=W_SCALE)


def broken_bar(ax, x, count, cap, bw, color, hatch='///'):
    """
    Draw a sentinel bar.
    If count > cap: bar is drawn to cap, two diagonal white slash marks are
    drawn at the top (standard broken-axis indicator), and the actual count
    is annotated above as text.
    If count <= cap: drawn normally with just a count annotation.
    """
    display_h = min(count, cap)
    ax.bar(x, display_h, width=bw * 1.6, color=color, edgecolor='white',
           hatch=hatch, alpha=0.85, zorder=2)

    if count > cap:
        # Two short diagonal white slashes across the bar top
        # — drawn as two parallel lines tilted ~60° to the bar axis
        half_w  = bw * 0.55
        slash_h = cap * 0.07   # height of each slash
        for x_off in [-bw * 0.2, bw * 0.2]:
            ax.plot([x + x_off - half_w / 2, x + x_off + half_w / 2],
                    [display_h - slash_h,     display_h + slash_h],
                    color='white', lw=2.8, solid_capstyle='round', zorder=6)
            # thin dark shadow beneath each slash for contrast
            ax.plot([x + x_off - half_w / 2, x + x_off + half_w / 2],
                    [display_h - slash_h,     display_h + slash_h],
                    color=color, lw=1.2, solid_capstyle='round',
                    alpha=0.5, zorder=5)

    # Count label above the bar
    ax.text(x, display_h + cap * 0.06,
            f'n={count}', ha='center', va='bottom',
            fontsize=7, color=color, fontweight='bold', zorder=7)


# ── Error histograms ──────────────────────────────────────────────────────────

def make_error_histograms(errors_df, out_prefix):
    """
    One figure per visit interval, saved as <out_prefix>_delta<d>.pdf.
    Layout: 2 rows × N_methods columns.
      Row 0: T1 signed errors
      Row 1: T2 signed errors (with sentinel bars for misclassifications)
    All methods share the same y-scale within each row.
    A dotted vertical line marks the median of correct estimates.
    The sign convention label appears once per row in the centre column title.
    """
    methods = [m for m in METHOD_ORDER if m in errors_df['method'].unique()]
    n_m     = len(methods)
    mid_col = n_m // 2

    for v in sorted(errors_df['visit_every'].unique()):
        sub = errors_df[errors_df['visit_every'] == v]

        fig, axes = plt.subplots(2, n_m, figsize=(3.0 * n_m, 7),
                                 gridspec_kw={'hspace': 0.45, 'wspace': 0.08})
        if n_m == 1:
            axes = axes.reshape(2, 1)

        for row, (err_col, row_label) in enumerate([('T1_err', 'T1'),
                                                     ('T2_err', 'T2')]):
            # ── compute shared x-range and bins ───────────────────────────
            ok_all = sub[
                (sub['method'].isin(methods)) &
                (sub[err_col].abs() < SENTINEL)
            ][err_col].dropna()
            if len(ok_all) == 0:
                continue
            x_lo = ok_all.quantile(0.01)
            x_hi = ok_all.quantile(0.99)
            bins = np.linspace(x_lo, x_hi, 30)
            bw   = (bins[1] - bins[0]) if len(bins) > 1 else 10

            # ── first pass: compute max of CORRECT bars → sets y-cap ─────
            max_correct = 0
            for mn in methods:
                s  = sub[sub['method'] == mn]
                ok = s[s[err_col].abs() < SENTINEL][err_col].dropna()
                n, _ = np.histogram(ok, bins=bins)
                max_correct = max(max_correct, n.max() if len(n) > 0 else 0)

            # Sentinel bars are capped at this level; y-axis scale follows it
            sentinel_cap = max(max_correct * 1.4, 20)
            y_max        = sentinel_cap * 1.35  # room for text annotation

            # ── second pass: draw ─────────────────────────────────────────
            for col, mn in enumerate(methods):
                ax = axes[row, col]
                s  = sub[sub['method'] == mn]
                ok = s[s[err_col].abs() < SENTINEL][err_col].dropna()

                ax.hist(ok, bins=bins,
                        color=METHOD_COLORS.get(mn, 'steelblue'),
                        edgecolor='white', alpha=0.85, zorder=2)

                # median of correct estimates (dotted black line)
                if len(ok) > 0:
                    med = float(np.median(ok))
                    ax.axvline(med, color='black', lw=1.8, ls=':',
                               label=f'med={med:+.0f}d', zorder=3)
                    ax.legend(fontsize=9, loc='upper left',
                              handlelength=1.2, framealpha=0.6)

                ax.axvline(0, color='gray', lw=0.9, ls='--', alpha=0.5, zorder=1)

                # sentinel bars — broken if taller than y-cap
                if err_col == 'T2_err':
                    nfc = int((s['T2_type'] == 'false_censoring').sum())
                    nfr = int((s['T2_type'] == 'false_relapse').sum())
                    if nfc > 0:
                        broken_bar(ax, x_lo - 2.2 * bw, nfc,
                                   sentinel_cap, bw, '#C62828')
                    if nfr > 0:
                        broken_bar(ax, x_hi + 2.2 * bw, nfr,
                                   sentinel_cap, bw, '#4527A0')

                ax.set_ylim(0, y_max)
                ax.tick_params(labelsize=10)
                ax.yaxis.set_major_locator(ticker.MaxNLocator(integer=True, nbins=4))

                # Method name as column title (row 0 only)
                if row == 0:
                    ax.set_title(mn, fontsize=12, fontweight='bold', pad=6)

                # y-axis label only on left column
                if col == 0:
                    ax.set_ylabel('Count (all reps pooled)', fontsize=11)
                else:
                    ax.set_yticklabels([])

                # x-axis label: sign convention once in centre column, plain otherwise
                if col == mid_col:
                    ax.set_xlabel(
                        f'Signed $\\widehat{{T}}_{row_label[-1]}$ error (days)'
                        f'\n[positive = estimated late]',
                        fontsize=10)
                else:
                    ax.set_xlabel(f'Signed $\\widehat{{T}}_{row_label[-1]}$ error (days)',
                                  fontsize=10)

        fig.suptitle(
            f'Estimation errors — visit interval $\\delta = {v}$ days'
            f' — all replicates pooled',
            fontsize=13, y=0.98)
        out_path = f'{out_prefix}_delta{v}.pdf'
        fig.savefig(out_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f'  Error histogram → {out_path}')


# ── KM comparison ─────────────────────────────────────────────────────────────

def make_km_plot(km_data, true_km_data, out_path, title_suffix=''):
    """
    KM survival curves for all survival-capable methods (HMM/Changepoint excluded).
    Also plots:
      - True Weibull (theoretical, dashed black)
      - True KM (empirical KM from true survival times + true censoring, solid black)
    """
    fig, ax = plt.subplots(figsize=(9, 6))

    all_T = [float(t) for (T, _) in km_data.values()
             for t in T if t is not None and not np.isnan(float(t))]
    t_max  = max(all_T) if all_T else W_SCALE * 2
    t_grid = np.linspace(0, t_max, 1000)

    # True Weibull (theoretical)
    ax.plot(t_grid, true_survival(t_grid),
            color='black', lw=2.5, ls='--',
            label='True Weibull (theoretical)', zorder=10)

    # True KM (empirical — accounts for right-censoring in this finite sample)
    if true_km_data and len(true_km_data.get('T', [])) > 0:
        T_t = np.array([x for x in true_km_data['T'] if x is not None], dtype=float)
        E_t = np.array([e for x, e in zip(true_km_data['T'], true_km_data['E'])
                        if x is not None], dtype=int)
        if len(T_t) >= 5:
            kmf = KaplanMeierFitter()
            kmf.fit(T_t, event_observed=E_t, label='True KM (empirical)')
            kmf.plot_survival_function(ax=ax, color='black', lw=1.8, ls='-',
                                       ci_show=True, ci_alpha=0.08, zorder=9)

    # One curve per method
    for mname in METHOD_ORDER:
        if mname in KM_EXCLUDE or mname not in km_data:
            continue
        T_raw, E_raw = km_data[mname]
        pairs = [(float(t), int(e)) for t, e in zip(T_raw, E_raw)
                 if t is not None and not np.isnan(float(t))]
        if len(pairs) < 5:
            continue
        T = np.array([p[0] for p in pairs])
        E = np.array([p[1] for p in pairs])
        kmf = KaplanMeierFitter()
        kmf.fit(T, event_observed=E, label=mname)
        kmf.plot_survival_function(ax=ax, color=METHOD_COLORS[mname],
                                   ci_show=False, lw=2.2)

    ax.set_xlabel('Time since remission (days)', fontsize=13)
    ax.set_ylabel('Survival probability', fontsize=13)
    ax.tick_params(labelsize=12)
    ax.legend(fontsize=11, loc='lower left', framealpha=0.9)
    ax.set_ylim(0, 1.05)
    if title_suffix:
        ax.set_title(title_suffix, fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  KM comparison → {out_path}')


# ── Main ──────────────────────────────────────────────────────────────────────

def main(results_dir=RESULTS_DIR):
    results_dir = Path(results_dir)

    errors_path   = results_dir / 'pooled_errors.csv'
    km_path       = results_dir / 'km_data.json'
    true_km_path  = results_dir / 'true_km_data.json'

    if not errors_path.exists():
        print(f'ERROR: {errors_path} not found. Run run_full_comparison.py first.')
        sys.exit(1)

    print(f'Loading data from {results_dir}...')
    errors_df = pd.read_csv(errors_path)

    with open(km_path) as f:
        km_raw = json.load(f)
    # Only use keys properly tagged with visit frequency (__d{freq}).
    # Old-format keys cannot be attributed to a specific visit frequency.
    old_keys = [k for k in km_raw if '__d' not in k]
    if old_keys:
        print(f'  WARNING: discarding {len(old_keys)} old-format km keys '
              f'(no visit-frequency tag). Re-run replicates to regenerate.')
    km_data = {k: (v['T'], v['E']) for k, v in km_raw.items() if '__d' in k}

    true_km_data = None
    if true_km_path.exists():
        with open(true_km_path) as f:
            raw_tkm = json.load(f)
        # Detect old flat format {'T': [...], 'E': [...]} vs new {'30': {...}}
        if 'T' in raw_tkm:
            true_km_data = {'30': raw_tkm}   # backward compat
        else:
            true_km_data = raw_tkm

    print('Generating error histograms...')
    make_error_histograms(errors_df, str(results_dir / 'error_hist'))

    print('Generating KM comparisons (one per visit frequency)...')
    # km keys are 'METHOD__dVF'; group by visit frequency
    visit_freqs = sorted(set(int(k.split('__d')[1])
                             for k in km_data if '__d' in k))
    if not visit_freqs:
        # Legacy format (no visit-freq tagging) — single plot
        visit_freqs = [None]

    for vf in visit_freqs:
        if vf is None:
            km_for_freq = km_data
            tkm = true_km_data
            out_path = results_dir / 'km_comparison.pdf'
        else:
            km_for_freq = {k.split('__d')[0]: v
                           for k, v in km_data.items()
                           if k.endswith(f'__d{vf}')}
            tkm = (true_km_data or {}).get(str(vf),
                   (true_km_data or {}).get(vf))
            out_path = results_dir / f'km_comparison_delta{vf}.pdf'
        make_km_plot(km_for_freq, tkm, out_path, title_suffix=f'  δ = {vf} days' if vf else '')

    print('\nDone. Figures saved to', results_dir)


if __name__ == '__main__':
    d = sys.argv[1] if len(sys.argv) > 1 else RESULTS_DIR
    main(d)
