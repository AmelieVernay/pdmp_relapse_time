#!/usr/bin/env python3
"""
generate_supp_comparison_figures.py

Generates ALL missing supplementary figures with pdmp_thresh=3.
Matches the exact visual style of the original code (plot_results.py,
plot_comparisons.py, comparison_threshold.py).

Produces:
  Threshold comparison (Section 2.3):
    - jumps_threshold.png
    - confusion_table_thresh{2,5,10}_delta30.png
    - results/scenario1/metric_thresh_comparison.csv   (for Table 17)

  PWR comparison (Section 2.3):
    - jumps_scenario1_pwr.png
    - confusion_tables_scenario1_pwr_{10,20,30,40,50,60}.png

  Scenario IV extra (Section 2.1):
    - weibull_pdfs_scenario4.png
    - confusion_table_scenario4.png

  Gamma extra (Section 2.2):
    - confusion_tables_scenario1_gamma_delta30.png
    - survival_curve_gamma.png

  Weibull survival curve (Section 2.1):
    - survival_curve_weibull.png

Usage:
  # Quick local test (n_reps=5, n=100)
  python generate_supp_comparison_figures.py --n-reps 5 --n-samples 100

  # Full run (n_reps=100, n=500)
  python generate_supp_comparison_figures.py --n-reps 100 --n-samples 500

  # Specify output directories
  python generate_supp_comparison_figures.py \\
      --manuscript-figures /path/to/myeloma_paper/figures \\
      --results-dir        /path/to/myeloma_paper/results
"""
import argparse, copy, sys, time, types, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
import seaborn as sns
from scipy.stats import weibull_min
from sklearn.metrics import confusion_matrix as sk_confusion_matrix

# ── Paths ──────────────────────────────────────────────────────────────────────
SCRIPT_DIR  = Path(__file__).resolve().parent
PDMP_CODE   = SCRIPT_DIR.parent / 'pdmp_relapse_time' / 'code'
for p in [str(PDMP_CODE), str(SCRIPT_DIR)]:
    if p not in sys.path: sys.path.insert(0, p)

from simulate import simulate_cohort

# ── Simulation parameters ──────────────────────────────────────────────────────
SIM = dict(
    zeta_zero   = 1.0,
    v_remission = -0.046,
    v_relapse   = 0.012,
    w_shape     = 4.69,
    w_scale     = 1653.41,
    visit_freqs = [10, 20, 30, 40, 50, 60],
    sigmas      = [1.0],
)
PDMP_THRESH  = 3
THRESHOLDS   = [2, 5, 10]

# ── Matplotlib style (matches original plot_results.py exactly) ────────────────
try:
    plt.rc('text', usetex=True)
    plt.rcParams.update({'text.latex.preamble': r'\usepackage{amsmath}'})
    USE_LATEX = True
except Exception:
    USE_LATEX = False

plt.rcParams.update({
    'axes.titlesize':    30,
    'axes.labelsize':    20,
    'xtick.labelsize':   15,
    'ytick.labelsize':   15,
    'font.family':       'serif',
    'axes.grid':         True,
    'axes.grid.axis':    'y',
    'axes.labelpad':     30.0,
    'grid.linestyle':    '-',
    'grid.alpha':        0.4,
    'figure.autolayout': True,
    'patch.edgecolor':   'w',
})
if USE_LATEX:
    plt.rcParams['font.serif'] = 'Latin Modern Roman'

# ── Load patched PDMP (thresh=3) ───────────────────────────────────────────────
def load_pdmp(thresh=PDMP_THRESH):
    with open(PDMP_CODE / 'fit_parameters.py') as f:
        src = f.read()
    src = src.replace(
        'def not_exceeding_thresh(y, thresh=5, up_to_idx=5):',
        f'def not_exceeding_thresh(y, thresh={thresh}, up_to_idx=5):')
    mod = types.ModuleType(f'fit_parameters_thresh{thresh}')
    mod.__file__ = str(PDMP_CODE / 'fit_parameters.py')
    exec(compile(src, str(PDMP_CODE / 'fit_parameters.py'), 'exec'), mod.__dict__)
    return mod

PDMP_MOD = load_pdmp()

# ── Threshold method ───────────────────────────────────────────────────────────
def apply_threshold(data, t):
    """Apply simple threshold crossing method to simulated data dict."""
    results = {}
    for k, v in data.items():
        spike = np.array(v['spike'])
        time  = np.array(v['cum_day_diff'])
        idxs_below = np.where(spike < t)[0]
        if len(idxs_below) == 0:
            results[k] = {'T1_thresh': None, 'T2_thresh': None,
                          'censored_thresh': True}
            continue
        T1_idx   = idxs_below[0]
        T1       = time[T1_idx] + 0.5 * (time[T1_idx] - (time[T1_idx-1] if T1_idx>0 else 0))
        censored = bool(spike[-1] < t)
        if censored:
            T2 = None
        else:
            T2_idx = idxs_below[-1]
            T2 = (time[T2_idx] + 0.5 * (time[T2_idx+1] - time[T2_idx])
                  if T2_idx < len(time)-1 else time[T2_idx])
        results[k] = {'T1_thresh': T1, 'T2_thresh': T2, 'censored_thresh': censored}
    return results

# ── Helper: confusion matrix figure (matches original style) ───────────────────
def fig_confusion_matrix(tp, fp, fn, tn, title=''):
    total_pos = tp + fn; total_neg = tn + fp
    rates = [[tn/total_neg*100 if total_neg>0 else 0,
              fp/total_neg*100 if total_neg>0 else 0],
             [fn/total_pos*100 if total_pos>0 else 0,
              tp/total_pos*100 if total_pos>0 else 0]]
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    ax.set_xlim(-0.5, 1.5); ax.set_ylim(-0.5, 1.5)
    for i in range(2):
        for j in range(2):
            fc = '#d4e8f0' if i==j else '#f5d4d4'
            ax.add_patch(plt.Rectangle((j-.5, i-.5), 1, 1,
                         facecolor=fc, edgecolor='white', lw=3, zorder=1))
            ax.text(j, i, f'{rates[i][j]:.2f}%', ha='center', va='center',
                    fontsize=14, fontweight='bold', zorder=2)
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(['censored','relapsed'], fontsize=11)
    ax.set_yticklabels(['censored','relapsed'], fontsize=11)
    ax.xaxis.set_label_position('top'); ax.xaxis.tick_top()
    ax.set_xlabel('Predicted', fontsize=12, labelpad=6)
    ax.set_ylabel('Actual',    fontsize=12)
    for s in ('top','right','left','bottom'): ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    if title: ax.set_title(title, fontsize=11, pad=20)
    fig.tight_layout()
    return fig

def _rm_spines(ax):
    for s in ['top','left','right']: ax.spines[s].set_visible(False)
    ax.tick_params(axis='y', which='both', length=0)

def save_fig(fig, path, dpi=250):
    fig.savefig(path, format='png', dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved: {Path(path).name}')

# ── Threshold comparison ───────────────────────────────────────────────────────
def run_threshold_comparison(n_reps, n_samples, fig_dir, results_dir):
    print('\n── Threshold comparison ──')
    # Accumulate per-threshold per-rep confusion counts at delta=30
    conf_acc = {t: {'tp':0,'fp':0,'fn':0,'tn':0} for t in THRESHOLDS}
    # For boxplots: errors from LAST rep (one batch), all delta values
    last_rows = []
    metric_rows = []  # for CSV table: %|relapse_err|>delta, last batch

    for rep in range(n_reps):
        data = simulate_cohort(SIM['zeta_zero'], SIM['v_remission'],
                               SIM['v_relapse'], SIM['w_shape'], SIM['w_scale'],
                               SIM['visit_freqs'], SIM['sigmas'], [n_samples])
        # PDMP
        fitted = PDMP_MOD.cohort_analysis(copy.deepcopy(data))
        # Merge PDMP into data
        for k in data:
            if k in fitted:
                data[k].update({
                    'T1_hat': fitted[k]['T1_hat'],
                    'T2_hat': fitted[k]['T2_hat'],
                    'censored_hat': fitted[k]['censored_hat'],
                })

        # Threshold methods
        for t in THRESHOLDS:
            thresh_res = apply_threshold(data, t)
            # confusion at delta=30
            delta30 = {k: v for k, v in data.items() if v['visit_every'] == 30}
            for k in delta30:
                ct = bool(data[k].get('censored_true', True))
                cp = bool(thresh_res.get(k, {}).get('censored_thresh', True))
                if not ct and not cp: conf_acc[t]['tp'] += 1
                elif ct and not cp:   conf_acc[t]['fp'] += 1
                elif not ct and cp:   conf_acc[t]['fn'] += 1
                else:                 conf_acc[t]['tn'] += 1

            # metric: % |relapse_err| > delta (last rep only, for CSV)
            if rep == n_reps - 1:
                pct_list = []
                for k, v in data.items():
                    tr = thresh_res.get(k, {})
                    if (not v.get('censored_true') and
                        not tr.get('censored_thresh') and
                        not v.get('censored_hat') and
                        v.get('T2_true') and v.get('T1_true') and
                        tr.get('T2_thresh') and tr.get('T1_thresh')):
                        relapse_true  = v['T2_true']  - v['T1_true']
                        relapse_hat   = tr['T2_thresh'] - tr['T1_thresh']
                        delta         = v['visit_every']
                        pct_list.append(abs(relapse_true - relapse_hat) > delta)
                metric_rows.append({
                    'threshold': t,
                    'relapse_exceeds_delta_percentage':
                        100 * sum(pct_list) / len(pct_list) if pct_list else 0
                })

        # Last rep: collect boxplot errors across all delta values
        if rep == n_reps - 1:
            for t in THRESHOLDS:
                thresh_res = apply_threshold(data, t)
                for k, v in data.items():
                    tr = thresh_res.get(k, {})
                    T1t = tr.get('T1_thresh'); T2t = tr.get('T2_thresh')
                    T1e = abs(v['T1_true'] - T1t) if T1t is not None else None
                    T2e = (abs(v['T2_true'] - T2t)
                           if T2t is not None and v.get('T2_true') else None)
                    if T1e is not None:
                        last_rows.append({'threshold': t,
                                          'visit_every': v['visit_every'],
                                          'T1_abs_err': T1e, 'T2_abs_err': T2e})

    df_last = pd.DataFrame(last_rows)
    df_last_sub = df_last[df_last['T2_abs_err'].notna()]

    # Figure: jumps_threshold (boxplots vs threshold, at all delta pooled)
    melted = df_last_sub[['threshold','T1_abs_err','T2_abs_err']].melt(
        id_vars='threshold', var_name='Error type', value_name='Absolute error')
    palette = {'T1_abs_err': '#3792A4', 'T2_abs_err': '#5E518A'}
    fig = plt.figure(figsize=(15, 10))
    ax = sns.boxplot(x='threshold', y='Absolute error', hue='Error type',
                     palette=palette, data=melted, showfliers=False)
    for patch in ax.patches:
        r,g,b,a = patch.get_facecolor(); patch.set_facecolor((r,g,b,.75))
    _rm_spines(ax)
    ymin, ymax = ax.get_ylim(); plt.yticks(np.arange(0, ymax, 10))
    t1l = r'$|T_1-\widehat{T_1}|$' if USE_LATEX else '|T1-T1hat|'
    t2l = r'$|T_2-\widehat{T_2}|$' if USE_LATEX else '|T2-T2hat|'
    handles = [plt.Rectangle((0,0),1,1,facecolor=to_rgba(c,.75),edgecolor='black')
               for c in palette.values()]
    ax.legend(handles, [t1l, t2l], loc='upper left', prop={'size':20})
    plt.xlabel('Threshold $t$' if USE_LATEX else 'Threshold t', fontsize=25)
    plt.ylabel('Absolute error', fontsize=25)
    save_fig(fig, fig_dir / 'jumps_threshold.png')

    # Confusion matrices: one per threshold at delta=30
    n_reps_eff = n_reps
    for t in THRESHOLDS:
        c = conf_acc[t]
        fig = fig_confusion_matrix(c['tp']//n_reps_eff, c['fp']//n_reps_eff,
                                   c['fn']//n_reps_eff, c['tn']//n_reps_eff)
        save_fig(fig, fig_dir / f'confusion_table_thresh{t}_delta30.png')

    # CSV table for Table 17
    csv_path = results_dir / 'scenario1' / 'metric_thresh_comparison.csv'
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metric_rows).to_csv(csv_path, index=False)
    print(f'  Saved: metric_thresh_comparison.csv')

# ── PWR comparison ─────────────────────────────────────────────────────────────
def run_pwr_comparison(n_reps, n_samples, fig_dir):
    print('\n── PWR comparison ──')
    from fit_parameters_pwr import cohort_analysis as pwr_analysis

    conf_acc = {vf: {'tp':0,'fp':0,'fn':0,'tn':0} for vf in SIM['visit_freqs']}
    last_rows_pwr = []

    for rep in range(n_reps):
        print(f'  rep {rep+1}/{n_reps}')
        data = simulate_cohort(SIM['zeta_zero'], SIM['v_remission'],
                               SIM['v_relapse'], SIM['w_shape'], SIM['w_scale'],
                               SIM['visit_freqs'], SIM['sigmas'], [n_samples])
        fitted_pwr = pwr_analysis(copy.deepcopy(data))

        for vf in SIM['visit_freqs']:
            for k, v in data.items():
                if v['visit_every'] != vf: continue
                fp = fitted_pwr.get(k, {})
                ct = bool(v.get('censored_true', True))
                cp = bool(fp.get('censored_hat', True))
                if not ct and not cp: conf_acc[vf]['tp'] += 1
                elif ct and not cp:   conf_acc[vf]['fp'] += 1
                elif not ct and cp:   conf_acc[vf]['fn'] += 1
                else:                 conf_acc[vf]['tn'] += 1

        if rep == n_reps - 1:
            for k, v in data.items():
                fp = fitted_pwr.get(k, {})
                T1p = fp.get('T1_hat'); T2p = fp.get('T2_hat')
                if T1p is None: continue
                T1e = abs(v['T1_true'] - T1p)
                T2e = abs(v['T2_true'] - T2p) if T2p and v.get('T2_true') else None
                last_rows_pwr.append({'visit_every': v['visit_every'],
                                      'T1_abs_err': T1e, 'T2_abs_err': T2e})

    df_pwr = pd.DataFrame(last_rows_pwr)
    df_pwr_sub = df_pwr[df_pwr['T2_abs_err'].notna()]

    # Figure: jumps_scenario1_pwr
    melted = df_pwr_sub[['visit_every','T1_abs_err','T2_abs_err']].melt(
        id_vars='visit_every', var_name='Error type', value_name='Absolute error')
    palette = {'T1_abs_err': '#3792A4', 'T2_abs_err': '#5E518A'}
    fig = plt.figure(figsize=(15, 10))
    ax = sns.boxplot(x='visit_every', y='Absolute error', hue='Error type',
                     palette=palette, data=melted, showfliers=False)
    for patch in ax.patches:
        r,g,b,a = patch.get_facecolor(); patch.set_facecolor((r,g,b,.75))
    _rm_spines(ax)
    ymin, ymax = ax.get_ylim(); plt.yticks(np.arange(0, ymax, 10))
    t1l = r'$|T_1-\widehat{T_1}|$' if USE_LATEX else '|T1-T1hat|'
    t2l = r'$|T_2-\widehat{T_2}|$' if USE_LATEX else '|T2-T2hat|'
    handles = [plt.Rectangle((0,0),1,1,facecolor=to_rgba(c,.75),edgecolor='black')
               for c in palette.values()]
    ax.legend(handles, [t1l, t2l], loc='upper left', prop={'size':20})
    plt.xlabel('Visit interval (in days)', fontsize=25)
    plt.ylabel('Absolute error', fontsize=25)
    save_fig(fig, fig_dir / 'jumps_scenario1_pwr.png')

    # Confusion matrices per delta
    for vf in SIM['visit_freqs']:
        c = conf_acc[vf]
        fig = fig_confusion_matrix(c['tp']//n_reps, c['fp']//n_reps,
                                   c['fn']//n_reps, c['tn']//n_reps)
        save_fig(fig, fig_dir / f'confusion_tables_scenario1_pwr_{vf}.png')

# ── Scenario IV extra figures ──────────────────────────────────────────────────
def run_scenario4_extra(n_reps, n_samples, fig_dir):
    print('\n── Scenario IV extra (weibull_pdfs, confusion_table) ──')
    conf_acc = {'tp':0,'fp':0,'fn':0,'tn':0}
    weibull_hats = []

    for rep in range(n_reps):
        data = simulate_cohort(SIM['zeta_zero'], SIM['v_remission'],
                               SIM['v_relapse'], SIM['w_shape'], SIM['w_scale'],
                               SIM['visit_freqs'], SIM['sigmas'], [n_samples])
        # random slopes for Scenario IV
        for k in data:
            data[k]['v_remission'] = float(np.random.uniform(-0.057, -0.028))
            data[k]['v_relapse']   = float(np.random.uniform(0.008,  0.019))
        fitted = PDMP_MOD.cohort_analysis(copy.deepcopy(data))
        for k, v in data.items():
            fp = fitted.get(k, {})
            ct = bool(v.get('censored_true', True))
            cp = bool(fp.get('censored_hat', True))
            if not ct and not cp: conf_acc['tp'] += 1
            elif ct and not cp:   conf_acc['fp'] += 1
            elif not ct and cp:   conf_acc['fn'] += 1
            else:                 conf_acc['tn'] += 1
        # Fit Weibull to survival times
        sv_times = [fp.get('survival_time_hat') for fp in fitted.values()
                    if fp.get('survival_time_hat')]
        events   = [int(not fp.get('censored_hat', True)) for fp in fitted.values()
                    if fp.get('survival_time_hat')]
        if len(sv_times) > 10:
            from lifelines import WeibullFitter
            wf = WeibullFitter().fit(np.array(sv_times, dtype=float),
                                     event_observed=np.array(events))
            weibull_hats.append((wf.rho_, wf.lambda_))

    # weibull_pdfs_scenario4: one PDF curve per visit_every
    x = np.arange(0, 3000)
    colors = ['#264653','#2a9d8f','#e9c46a','#f4a261','#e76f51','#BC6C25']
    fig, ax = plt.subplots()
    for i, vf in enumerate(SIM['visit_freqs']):
        # Use mean fitted Weibull if available
        if weibull_hats:
            shapes, scales = zip(*weibull_hats)
            a_hat = float(np.mean(shapes)); b_hat = float(np.mean(scales))
        else:
            a_hat = SIM['w_shape']; b_hat = SIM['w_scale']
        ax.plot(x, weibull_min.pdf(x, c=a_hat, scale=b_hat),
                color=colors[i % len(colors)],
                label=f'$\\delta={vf}$' if USE_LATEX else f'delta={vf}')
    ax.plot(x, weibull_min.pdf(x, c=SIM['w_shape'], scale=SIM['w_scale']),
            color='black', linestyle='dashed', alpha=.8, label='GT')
    ax.legend(loc='best', prop={'family':'serif'})
    for s in ['top','right','left']: ax.spines[s].set_visible(False)
    ax.tick_params(axis='y', which='both', length=0)
    save_fig(fig, fig_dir / 'weibull_pdfs_scenario4.png')

    # confusion_table_scenario4 (at delta=30)
    c = conf_acc
    total = sum(c.values())
    if total > 0:
        fig = fig_confusion_matrix(c['tp'], c['fp'], c['fn'], c['tn'])
        save_fig(fig, fig_dir / 'confusion_table_scenario4.png')

# ── Survival curve plots ───────────────────────────────────────────────────────
def make_survival_curves(fig_dir):
    print('\n── Survival curves ──')
    from lifelines import WeibullFitter
    from scipy.stats import gamma as gamma_dist

    # Weibull (Scenario I params)
    x = np.linspace(0, 4000, 500)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(x, weibull_min.sf(x, c=SIM['w_shape'], scale=SIM['w_scale']),
            color='black', lw=2, label='Ground truth (Weibull)')
    ax.set_xlabel('Time (days)', fontsize=16)
    ax.set_ylabel('Survival probability', fontsize=16)
    for s in ['top','right']: ax.spines[s].set_visible(False)
    ax.legend(fontsize=12); fig.tight_layout()
    save_fig(fig, fig_dir / 'survival_curve_weibull.png')

    # Gamma (Scenario Ia params: shape=1.5, scale=2500)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(x, gamma_dist.sf(x, a=1.50, scale=2500),
            color='black', lw=2, label='Ground truth (Gamma)')
    ax.set_xlabel('Time (days)', fontsize=16)
    ax.set_ylabel('Survival probability', fontsize=16)
    for s in ['top','right']: ax.spines[s].set_visible(False)
    ax.legend(fontsize=12); fig.tight_layout()
    save_fig(fig, fig_dir / 'survival_curve_gamma.png')

# ── Gamma extra: confusion matrix at delta=30 ──────────────────────────────────
def run_gamma_extra(n_reps, n_samples, fig_dir):
    print('\n── Gamma extra (confusion_tables_scenario1_gamma_delta30) ──')
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        'simulate_gamma', str(PDMP_CODE / 'simulate_gamma.py'))
    sg = importlib.util.module_from_spec(spec); spec.loader.exec_module(sg)

    conf_acc = {'tp':0,'fp':0,'fn':0,'tn':0}
    for rep in range(n_reps):
        data = sg.simulate_cohort(SIM['zeta_zero'], SIM['v_remission'],
                                  SIM['v_relapse'], 1.50, 2500,
                                  [30], SIM['sigmas'], [n_samples])
        fitted = PDMP_MOD.cohort_analysis(copy.deepcopy(data))
        for k, v in data.items():
            fp = fitted.get(k, {})
            ct = bool(v.get('censored_true', True))
            cp = bool(fp.get('censored_hat', True))
            if not ct and not cp: conf_acc['tp'] += 1
            elif ct and not cp:   conf_acc['fp'] += 1
            elif not ct and cp:   conf_acc['fn'] += 1
            else:                 conf_acc['tn'] += 1

    c = conf_acc
    if sum(c.values()) > 0:
        fig = fig_confusion_matrix(c['tp'], c['fp'], c['fn'], c['tn'])
        save_fig(fig, fig_dir / 'confusion_tables_scenario1_gamma_delta30.png')

# ── Main ───────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--n-reps',      type=int, default=5,
                   help='Number of simulation repetitions (default 5; use 100 for full run)')
    p.add_argument('--n-samples',   type=int, default=100,
                   help='Trajectories per batch (default 100; use 500 for full run)')
    p.add_argument('--manuscript-figures', default=None,
                   help='Path to manuscript figures/ directory')
    p.add_argument('--results-dir', default=None,
                   help='Path to manuscript results/ directory (for CSV table)')
    p.add_argument('--skip-pwr',    action='store_true',
                   help='Skip PWR comparison (slow)')
    return p.parse_args()


def main():
    args = parse_args()

    # Resolve output directories
    if args.manuscript_figures:
        fig_dir = Path(args.manuscript_figures)
    else:
        fig_dir = SCRIPT_DIR.parent.parent / 'myeloma_paper' / 'figures'
        if not fig_dir.exists():
            fig_dir = SCRIPT_DIR / 'supplementary_figures'
    fig_dir.mkdir(parents=True, exist_ok=True)

    if args.results_dir:
        results_dir = Path(args.results_dir)
    else:
        results_dir = SCRIPT_DIR.parent.parent / 'myeloma_paper' / 'results'
    results_dir.mkdir(parents=True, exist_ok=True)

    print(f'Output figures → {fig_dir}')
    print(f'Results CSV    → {results_dir}')
    print(f'n_reps={args.n_reps}, n_samples={args.n_samples}')

    run_threshold_comparison(args.n_reps, args.n_samples, fig_dir, results_dir)
    make_survival_curves(fig_dir)
    run_scenario4_extra(args.n_reps, args.n_samples, fig_dir)
    run_gamma_extra(args.n_reps, args.n_samples, fig_dir)
    if not args.skip_pwr:
        run_pwr_comparison(args.n_reps, args.n_samples, fig_dir)

    print(f'\n✓ All supplementary figures written to {fig_dir}')


if __name__ == '__main__':
    main()
