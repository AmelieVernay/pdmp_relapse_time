#!/usr/bin/env python3
"""
run_full_comparison.py
Unified comparison of all relapse-detection methods.

Quick test  : n_samples=[100], visit_freqs=[30], n_reps=2   (set in CFG below)
Full study  : n_samples=[500], visit_freqs=[10,20,30,40,50,60], n_reps=100

All methods run on the same simulated trajectories per batch.

Outputs (in results_dir):
  summary_table.csv          mean sensitivity, specificity, ARI, L1 dist, compute time per method
  all_reps_metrics.csv       same metrics per rep (for std computation)
  km_comparison.pdf          KM curves all methods + true Weibull (last rep)
  error_hist_T1_delta{d}.pdf T1 absolute error histograms per visit interval
  error_hist_T2_delta{d}.pdf T2 error histograms with sentinel bars per visit interval
"""
import sys, time, copy, json, os
from pathlib import Path

# Number of parallel jobs for HMM, changepoint, and piecewise regression.
# Set N_JOBS env variable to override (e.g. N_JOBS=16 on Gadi).
# -1 = use all available cores.
N_JOBS = int(os.environ.get('N_JOBS', -1))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import weibull_min
from lifelines import KaplanMeierFitter
from sklearn.metrics.cluster import adjusted_rand_score

CODE_DIR = Path(__file__).resolve().parent.parent / 'pdmp_relapse_time' / 'code'
sys.path.insert(0, str(CODE_DIR))

# ── Top-level worker functions (must be picklable for joblib) ─────────────────

def _fit_pwr_single(item):
    """Fit piecewise regression to one subject. Returns (key, result_dict | None)."""
    import io, contextlib
    _add_code_dir()
    from fit_parameters_pwr import Trajectory
    k, subj = item
    traj = Trajectory(data=subj, x_key='cum_day_diff', y_key='spike',
                      remission_key='remission_thresh')
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        T1, T2 = traj.get_jump_time_pwr()
    if T1 is None:
        return k, None
    last_visit = float(subj.get('last_visit') or subj['cum_day_diff'][-1])
    return k, dict(T1_hat=T1, T2_hat=T2,
                   relapse_time_hat=T2 - T1 if T2 is not None else None,
                   survival_time_hat=T2 - T1 if T2 is not None else last_visit - T1,
                   censored_hat=T2 is None, event_hat=int(T2 is not None))


def _fit_hmm_single(item):
    """Fit constrained HMM to one subject. Returns (key, result_dict)."""
    import os as _os, io, contextlib
    _add_code_dir()
    # Prevent MKL over-subscription inside each worker
    _os.environ.setdefault('OMP_NUM_THREADS', '1')
    from comparison_hmm import constrained_hmm, order_states
    from utils import shifted_differences
    import numpy as _np
    k, subj = item
    signal = shifted_differences(subj['spike'])
    try:
        sink = io.StringIO()
        with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            _, states = constrained_hmm(signal)
        states = order_states(states)
        times  = _np.array(subj['cum_day_diff'][1:])
        trans  = _np.where(_np.diff(states) != 0)[0]
        T1 = float(times[trans[0]]) if len(trans) >= 1 else None
        T2 = float(times[trans[1]]) if len(trans) >= 2 else None
    except Exception:
        T1 = T2 = None
    last_visit = float(subj.get('last_visit') or subj['cum_day_diff'][-1])
    return k, dict(T1_hat=T1, T2_hat=T2, censored_hat=T2 is None,
                   survival_time_hat=(T2 - T1) if (T1 and T2) else
                                     (last_visit - T1) if T1 else None,
                   event_hat=int(T2 is not None))


def _fit_changepoint_single(item):
    """Run ruptures changepoint on one subject. Returns (key, result_dict)."""
    _add_code_dir()
    from utils import shifted_differences
    import ruptures as rpt, numpy as _np
    k, subj = item
    signal = shifted_differences(subj['spike'])
    try:
        bkps  = rpt.Dynp(model='l2').fit(_np.array(signal)).predict(n_bkps=2)
        times = _np.array(subj['cum_day_diff'][1:])
        T1 = float(times[min(bkps[0] - 1, len(times) - 1)])
        T2 = float(times[min(bkps[1] - 1, len(times) - 1)])
    except Exception:
        T1 = T2 = None
    return k, dict(T1_hat=T1, T2_hat=T2, censored_hat=False,
                   survival_time_hat=(T2 - T1) if (T1 and T2) else None,
                   event_hat=1)


def _add_code_dir():
    """Ensure the existing codebase is importable inside worker processes."""
    code_dir = str(Path(__file__).resolve().parent.parent / 'pdmp_relapse_time' / 'code')
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)

from simulate import simulate_cohort
from fit_parameters import cohort_analysis as pdmp_analysis   # default (thresh=5)
from fit_parameters_pwr import cohort_analysis as pwr_analysis
from utils import shifted_differences

def _load_pdmp(thresh):
    """Return cohort_analysis with not_exceeding_thresh patched to use thresh."""
    if thresh == 5:
        return pdmp_analysis   # no patching needed for the original default
    import types
    with open(CODE_DIR / 'fit_parameters.py') as f:
        src = f.read()
    src = src.replace(
        'def not_exceeding_thresh(y, thresh=5, up_to_idx=5):',
        f'def not_exceeding_thresh(y, thresh={thresh}, up_to_idx=5):')
    mod = types.ModuleType(f'fit_parameters_thresh{thresh}')
    mod.__file__ = str(CODE_DIR / 'fit_parameters.py')
    exec(compile(src, str(CODE_DIR / 'fit_parameters.py'), 'exec'), mod.__dict__)
    return mod.cohort_analysis

# ── CONFIGURATION ─────────────────────────────────────────────────────────────
CFG = dict(
    zeta_r      = 1.0,
    v_remission = -0.046,
    v_relapse   = 0.012,
    w_shape     = 4.69,
    w_scale     = 1650.0,
    n_samples   = [500],              # change to [500] for full study
    visit_freqs = [10,30,60],               # change to [10,20,30,40,50,60] for full study
    sigmas      = [1.0],
    n_reps      = 20,                  # change to 100 for full study
    thresholds  = [2, 5, 10],
    run_pwr     = True,               # set False to skip slow piecewise regression
    sentinel    = 200,                # days; used in T2 error histograms for misclassifications
    pdmp_thresh = 3,                  # not_exceeding_thresh value (5=original; sensitivity analysis suggests 3)
    results_dir = Path(__file__).resolve().parent / 'results' / 'test',
)

METHOD_COLORS = {
    'PDMP':         '#2196F3',
    'PWR':          '#FF9800',
    'Threshold-2':  '#9C27B0',
    'Threshold-5':  '#E91E63',
    'Threshold-10': '#795548',
    'HMM':          '#4CAF50',
    'Changepoint':  '#607D8B',
}

# ── HELPERS ───────────────────────────────────────────────────────────────────

def true_survival(t, alpha, beta):
    """Weibull survival function S(t) = exp(-(t/beta)^alpha)."""
    return weibull_min.sf(t, c=alpha, scale=beta)


def compute_states(times, T1_hat, T2_hat):
    """State sequence: 0 before T1, 1 between T1 and T2, 2 after T2."""
    times = np.array(times)
    s = np.zeros(len(times), dtype=int)
    if T1_hat is not None:
        s[times >= T1_hat] = 1
    if T2_hat is not None:
        s[times >= T2_hat] = 2
    return s


def run_threshold_method(data, threshold):
    """
    Estimate T1, T2 and censoring indicator using a fixed threshold.
    Replicates the logic of comparison_threshold.py as a proper function.
    """
    results = {}
    for k, subj in data.items():
        spike = np.array(subj['spike'])
        t     = np.array(subj['cum_day_diff'])
        below = np.where(spike < threshold)[0]
        if len(below) == 0:
            results[k] = dict(T1_hat=None, T2_hat=None, censored_hat=True,
                              survival_time_hat=None, event_hat=0)
            continue
        # T1: midpoint after first below-threshold observation
        # (replicates existing comparison_threshold.py formula exactly)
        i1 = below[0]
        prev = max(0, i1 - 1)
        T1 = float(t[i1] + 0.5 * (t[i1] - t[prev]))

        # T2: censored if last spike still below threshold
        censored = bool(spike[-1] < threshold)
        T2 = None
        if not censored:
            i2 = below[-1]
            if i2 + 1 < len(t):
                T2 = float(t[i2] + 0.5 * (t[i2 + 1] - t[i2]))
            else:
                censored = True

        surv = (T2 - T1) if T2 is not None else (float(subj['last_visit']) - T1)
        results[k] = dict(T1_hat=T1, T2_hat=T2, censored_hat=censored,
                          survival_time_hat=surv, event_hat=int(not censored))
    return results


def sensitivity_specificity(data, method_res):
    tp = fp = fn = tn = 0
    for k in data:
        if k not in method_res:
            continue
        tr = not data[k]['censored_true']
        pr = not method_res[k]['censored_hat']
        if tr and pr:       tp += 1
        elif not tr and pr: fp += 1
        elif tr and not pr: fn += 1
        else:               tn += 1
    sens = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    spec = tn / (tn + fp) if (tn + fp) > 0 else np.nan
    return sens, spec


def compute_ari_for_method(data, method_res):
    """ARI on ALL trajectories (censored and relapsed)."""
    aris = []
    for k in data:
        if k not in method_res:
            continue
        times = data[k]['cum_day_diff']
        st = compute_states(times, data[k]['T1_true'], data[k]['T2_true'])
        sp = compute_states(times, method_res[k].get('T1_hat'), method_res[k].get('T2_hat'))
        aris.append(adjusted_rand_score(st, sp))
    return float(np.mean(aris)) if aris else np.nan


def run_hmm_all(data):
    """Run HMM on ALL trajectories in parallel."""
    from joblib import Parallel, delayed
    print(f'    HMM ({len(data)} subjects, n_jobs={N_JOBS})...')
    results_list = Parallel(n_jobs=N_JOBS, backend='loky', verbose=0)(
        delayed(_fit_hmm_single)(item) for item in data.items())
    return {k: v for k, v in results_list}


def run_changepoint_all(data):
    """Run changepoint on ALL trajectories in parallel."""
    from joblib import Parallel, delayed
    print(f'    Changepoint ({len(data)} subjects, n_jobs={N_JOBS})...')
    results_list = Parallel(n_jobs=N_JOBS, backend='loky', verbose=0)(
        delayed(_fit_changepoint_single)(item) for item in data.items())
    return {k: v for k, v in results_list}


def integrated_l1(survival_times, events, alpha, beta):
    """Integrated |KM(t) - S_true(t)| dt (goodness-of-fit measure)."""
    pairs = [(float(t), int(e)) for t, e in zip(survival_times, events)
             if t is not None and not np.isnan(float(t))]
    if len(pairs) < 5:
        return np.nan
    T = np.array([p[0] for p in pairs])
    E = np.array([p[1] for p in pairs])
    kmf = KaplanMeierFitter()
    kmf.fit(T, event_observed=E)
    t_grid   = np.linspace(0, T.max(), 1000)
    km_vals  = kmf.predict(t_grid).values
    true_vals = true_survival(t_grid, alpha, beta)
    return float(np.trapezoid(np.abs(km_vals - true_vals), t_grid))


def t1_t2_errors(data, method_res, sentinel):
    """
    Per-subject T1 and T2 signed errors (hat - true).
    Positive = estimated too late; negative = estimated too early.
    Misclassifications get sentinel values:
      - False censoring (missed T2):  T2_err = -sentinel  (far left bar)
      - False relapse   (spurious T2): T2_err = +sentinel  (far right bar)
    """
    rows = []
    for k in data:
        if k not in method_res:
            continue
        d, r = data[k], method_res[k]
        # signed T1 error: positive means estimated remission later than true
        t1_err = (r['T1_hat'] - d['T1_true']) if r['T1_hat'] is not None else np.nan
        tr = not d['censored_true']
        pr = not r['censored_hat']
        if tr and pr and r['T2_hat'] is not None:
            t2_err, t2_type = r['T2_hat'] - d['T2_true'], 'correct'
        elif tr and not pr:
            t2_err, t2_type = -sentinel, 'false_censoring'
        elif not tr and pr:
            t2_err, t2_type = +sentinel, 'false_relapse'
        else:
            t2_err, t2_type = np.nan, 'true_censoring'
        rows.append(dict(subject=k, T1_err=t1_err, T2_err=t2_err,
                         T2_type=t2_type, visit_every=d['visit_every'],
                         rep=d.get('rep', 0)))
    return pd.DataFrame(rows)

# ── PLOTS ─────────────────────────────────────────────────────────────────────

def plot_km_comparison(km_data, alpha, beta, out_path, true_km_data=None):
    """KM curves for survival-capable methods only (HMM/Changepoint excluded —
    their estimates are biased by the absence of a censoring mechanism)."""
    km_data = {k: v for k, v in km_data.items()
               if k not in ('HMM', 'Changepoint')}
    fig, ax = plt.subplots(figsize=(8, 5))
    t_max = max(np.nanmax([float(x) for x in T if x is not None])
                for T, _ in km_data.values())
    t_grid = np.linspace(0, t_max, 1000)
    ax.plot(t_grid, true_survival(t_grid, alpha, beta),
            color='black', lw=2, ls='--', label='True (Weibull)', zorder=10)
    for mname, (T_raw, E_raw) in km_data.items():
        pairs = [(float(t), int(e)) for t, e in zip(T_raw, E_raw)
                 if t is not None and not np.isnan(float(t))]
        if len(pairs) < 5:
            continue
        T = np.array([p[0] for p in pairs])
        E = np.array([p[1] for p in pairs])
        kmf = KaplanMeierFitter()
        kmf.fit(T, event_observed=E)
        kmf.plot_survival_function(ax=ax, color=METHOD_COLORS.get(mname),
                                   label=mname, ci_show=False, lw=1.5)
    ax.set_xlabel('Time (days)'); ax.set_ylabel('Survival probability')
    ax.legend(fontsize=8, loc='upper right'); ax.set_ylim(0, 1.05)
    fig.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)


def plot_error_histograms(error_dfs, sentinel, out_prefix):
    """
    Signed error histograms for T1 and T2.
    Methods are split into two groups that share a y-axis scale:
      Group A: PDMP, PWR, Threshold-2/5/10  (survival-capable methods)
      Group B: HMM, Changepoint              (ARI/partition methods)
    Sentinel bars for misclassified T2:
      Missed T2  (false censoring) → crimson bar at far left
      False T2   (false relapse)   → indigo  bar at far right
    Histograms are pooled across all stored replicates.
    """
    GROUP_A = [m for m in ['PDMP', 'PWR', 'Threshold-2', 'Threshold-5', 'Threshold-10']
               if m in error_dfs]
    GROUP_B = [m for m in ['HMM', 'Changepoint'] if m in error_dfs]

    all_df  = pd.concat([df.assign(method=n) for n, df in error_dfs.items()])

    for v in sorted(all_df['visit_every'].unique()):
        sub = all_df[all_df['visit_every'] == v]
        for err_col, title_tag in [('T1_err', 'T1'), ('T2_err', 'T2')]:
            for grp_label, grp_methods in [('survival_methods', GROUP_A),
                                           ('ari_methods',      GROUP_B)]:
                if not grp_methods:
                    continue
                n_m = len(grp_methods)
                fig, axes = plt.subplots(1, n_m, figsize=(3 * n_m, 4), sharey=True)
                if n_m == 1:
                    axes = [axes]

                # Determine shared x-range from regular (non-sentinel) errors
                # across all methods in the group
                regular_vals = sub[
                    (sub['method'].isin(grp_methods)) &
                    (sub[err_col].abs() < sentinel)
                ][err_col].dropna()
                if len(regular_vals) == 0:
                    plt.close(fig)
                    continue
                x_lo = regular_vals.quantile(0.01)
                x_hi = regular_vals.quantile(0.99)
                bins = np.linspace(x_lo, x_hi, 30)
                bw   = bins[1] - bins[0] if len(bins) > 1 else 10

                max_count = 0  # for y-axis sharing
                bar_patches = []  # collect to set ylim after

                for ax, mn in zip(axes, grp_methods):
                    s = sub[sub['method'] == mn]
                    ok_vals = s[s[err_col].abs() < sentinel][err_col].dropna()

                    n, _, p = ax.hist(ok_vals, bins=bins,
                                      color=METHOD_COLORS.get(mn, 'steelblue'),
                                      edgecolor='white', label='Correct')
                    max_count = max(max_count, n.max() if len(n) > 0 else 0)

                    if err_col == 'T2_err':
                        nfc = (s['T2_type'] == 'false_censoring').sum()
                        nfr = (s['T2_type'] == 'false_relapse').sum()
                        if nfc > 0:
                            bar = ax.bar(x_lo - 2 * bw, nfc, width=bw * 1.5,
                                         color='#C62828', edgecolor='white',
                                         label=f'Missed T2 (n={nfc})')
                            max_count = max(max_count, nfc)
                        if nfr > 0:
                            bar = ax.bar(x_hi + 2 * bw, nfr, width=bw * 1.5,
                                         color='#4527A0', edgecolor='white',
                                         label=f'False T2 (n={nfr})')
                            max_count = max(max_count, nfr)

                    ax.axvline(0, color='black', lw=0.8, ls='--', alpha=0.5)
                    ax.set_title(mn, fontsize=9)
                    ax.set_xlabel(f'Signed {err_col.replace("_err","")} error (days)\n'
                                  f'(+= estimated late)', fontsize=8)
                    ax.legend(fontsize=6)

                # Apply shared y-scale within the group
                for ax in axes:
                    ax.set_ylim(0, max_count * 1.15)
                axes[0].set_ylabel('Count (all reps pooled)')
                fig.suptitle(f'{err_col.replace("_err","")} signed error  |  δ={v}  '
                             f'|  {grp_label.replace("_"," ")}', fontsize=10)
                fig.tight_layout()
                fig.savefig(f'{out_prefix}_{err_col}_delta{v}_{grp_label}.pdf')
                plt.close(fig)

# ── MAIN ──────────────────────────────────────────────────────────────────────

def run_one_rep(cfg):
    alpha, beta = cfg['w_shape'], cfg['w_scale']
    data_raw = simulate_cohort(
        cfg['zeta_r'], cfg['v_remission'], cfg['v_relapse'],
        alpha, beta, cfg['visit_freqs'], cfg['sigmas'], cfg['n_samples'],
    )

    # Index subjects by visit frequency — used throughout to compute per-freq metrics
    freq_keys = {}
    for k, v in data_raw.items():
        vf = int(v['visit_every'])
        freq_keys.setdefault(vf, []).append(k)
    visit_freqs_found = sorted(freq_keys.keys())

    all_metrics, all_errors, all_km = [], {}, {}

    # True KM: keyed by visit_freq
    true_km = {}
    for vf, keys in freq_keys.items():
        true_km[vf] = {
            'T': [float(data_raw[k]['T2_true'] - data_raw[k]['T1_true'])
                  if not data_raw[k]['censored_true']
                  else float(data_raw[k]['last_visit'] - data_raw[k]['T1_true'])
                  for k in keys],
            'E': [int(not data_raw[k]['censored_true']) for k in keys],
        }

    def _process(name, res, t_elapsed):
        """Compute metrics separately for each visit frequency."""
        n_freqs = len(visit_freqs_found)
        for vf in visit_freqs_found:
            vf_keys = freq_keys[vf]
            fd = {k: data_raw[k] for k in vf_keys}                # original data
            fr = {k: res[k] for k in vf_keys if k in res}         # method results

            sens, spec = sensitivity_specificity(fd, fr)
            ari  = compute_ari_for_method(fd, fr)
            T_sv = [v.get('survival_time_hat') for v in fr.values()]
            E_sv = [v.get('event_hat', 0) for v in fr.values()]
            l1   = integrated_l1(T_sv, E_sv, alpha, beta)
            errs = t1_t2_errors(fd, fr, cfg['sentinel'])

            all_metrics.append(dict(method=name, visit_every=vf,
                                    sensitivity=sens, specificity=spec,
                                    ari=ari, l1_distance=l1,
                                    compute_time=t_elapsed / n_freqs))
            all_errors.setdefault(name, []).append(errs)
            km_key = f'{name}__d{vf}'
            all_km[km_key] = (T_sv, E_sv)

    def _process_ari_only(name, res, t_elapsed):
        """Metrics for HMM/Changepoint which don't produce valid survival curves."""
        n_freqs = len(visit_freqs_found)
        for vf in visit_freqs_found:
            vf_keys = freq_keys[vf]
            fd = {k: data_raw[k] for k in vf_keys}
            fr = {k: res[k] for k in vf_keys if k in res}

            sens, spec = sensitivity_specificity(fd, fr)
            ari  = compute_ari_for_method(fd, fr)
            T_sv = [v.get('survival_time_hat') for v in fr.values()]
            E_sv = [v.get('event_hat', 0) for v in fr.values()]
            l1   = integrated_l1(T_sv, E_sv, alpha, beta)
            errs = t1_t2_errors(fd, fr, cfg['sentinel'])

            all_metrics.append(dict(method=name, visit_every=vf,
                                    sensitivity=sens, specificity=spec,
                                    ari=ari, l1_distance=l1,
                                    compute_time=t_elapsed / n_freqs))
            all_errors.setdefault(name, []).append(errs)

    # PDMP
    print(f'  PDMP (not_exceeding_thresh={cfg["pdmp_thresh"]})...')
    _pdmp = _load_pdmp(cfg['pdmp_thresh'])
    d = copy.deepcopy(data_raw); t0 = time.perf_counter()
    res = _pdmp(d); elapsed = time.perf_counter() - t0
    res = {k: dict(T1_hat=v['T1_hat'], T2_hat=v['T2_hat'],
                   censored_hat=v['censored_hat'],
                   survival_time_hat=v['survival_time_hat'],
                   event_hat=int(not v['censored_hat'])) for k, v in res.items()}
    _process('PDMP', res, elapsed)

    # Piecewise regression
    if cfg['run_pwr']:
        from joblib import Parallel, delayed
        print(f'  Piecewise regression (parallel, n_jobs={N_JOBS})...')
        t0 = time.perf_counter()
        results_list = Parallel(n_jobs=N_JOBS, backend='loky', verbose=0)(
            delayed(_fit_pwr_single)(item) for item in data_raw.items())
        elapsed = time.perf_counter() - t0
        res = {k: v for k, v in results_list if v is not None}
        _process('PWR', res, elapsed)

    # Threshold methods
    for thr in cfg['thresholds']:
        name = f'Threshold-{thr}'
        print(f'  {name}...')
        t0 = time.perf_counter()
        res = run_threshold_method(data_raw, thr); elapsed = time.perf_counter() - t0
        _process(name, res, elapsed)

    # HMM
    print('  HMM...')
    t0 = time.perf_counter(); res = run_hmm_all(data_raw); elapsed = time.perf_counter() - t0
    _process_ari_only('HMM', res, elapsed)

    # Changepoint
    print('  Changepoint...')
    t0 = time.perf_counter(); res = run_changepoint_all(data_raw); elapsed = time.perf_counter() - t0
    _process_ari_only('Changepoint', res, elapsed)

    # Concatenate per-visit-freq error DataFrames into one per method
    all_errors_out = {m: pd.concat(dfs, ignore_index=True)
                      for m, dfs in all_errors.items()}
    return all_metrics, all_errors_out, all_km, true_km


def main(cfg=CFG):
    out = Path(cfg['results_dir']); out.mkdir(parents=True, exist_ok=True)

    # ── Load any existing results to accumulate ───────────────────────────────
    existing_metrics  = []
    existing_errors   = {}   # method -> DataFrame
    existing_km       = {}   # method -> (T_list, E_list)
    existing_true_km  = None
    existing_reps     = 0

    metrics_path = out / 'all_reps_metrics.csv'
    errors_path  = out / 'pooled_errors.csv'
    km_path      = out / 'km_data.json'
    true_km_path = out / 'true_km_data.json'

    if metrics_path.exists():
        prev = pd.read_csv(metrics_path)
        existing_reps = int(prev['rep'].max()) if 'rep' in prev.columns else 0
        if 'visit_every' not in prev.columns:
            prev['visit_every'] = 30   # backward compat: old runs used δ=30
        existing_metrics = prev.to_dict('records')
        print(f'  Found {existing_reps} existing replicates — will append.')

    if errors_path.exists():
        prev_err = pd.read_csv(errors_path)
        for mn, grp in prev_err.groupby('method'):
            existing_errors[mn] = grp.reset_index(drop=True)

    if km_path.exists():
        with open(km_path) as f:
            km_raw = json.load(f)
        # Only load keys that are properly tagged with visit frequency (__d{freq}).
        # Old-format keys (no __d) cannot be reliably attributed to a visit
        # frequency and are discarded — re-run those replicates to regenerate.
        old_keys = [k for k in km_raw if '__d' not in k]
        if old_keys:
            print(f'  WARNING: discarding {len(old_keys)} old-format km keys '
                  f'(no visit-frequency tag): {old_keys[:4]}... '
                  f'Re-run replicates to regenerate properly tagged km data.')
        existing_km = {k: (v['T'], v['E'])
                       for k, v in km_raw.items() if '__d' in k}

    if true_km_path.exists():
        with open(true_km_path) as f:
            raw = json.load(f)
        # Detect format: old = {'T': [...], 'E': [...]}  vs  new = {'30': {...}}
        if 'T' in raw:
            existing_true_km = {30: raw}   # backward compat: old runs used δ=30
        else:
            existing_true_km = {int(k): v for k, v in raw.items()}

    # ── Run new replicates ────────────────────────────────────────────────────
    all_metrics = list(existing_metrics)
    all_errors_pooled: dict[str, list] = {m: [df] for m, df in existing_errors.items()}
    all_km_pooled: dict[str, tuple] = {
        m: (list(v[0]), list(v[1])) for m, v in existing_km.items()
    }
    last_true_km = existing_true_km

    for rep in range(cfg['n_reps']):
        abs_rep = existing_reps + rep + 1   # global replicate number
        print(f'\n── Rep {abs_rep} (new {rep+1}/{cfg["n_reps"]}) ──')
        metrics, errors, km, true_km = run_one_rep(cfg)
        for m in metrics:
            m['rep'] = abs_rep
        all_metrics.extend(metrics)
        for method, df in errors.items():
            df = df.assign(rep=abs_rep)
            all_errors_pooled.setdefault(method, []).append(df)
        for method, (T, E) in km.items():
            existing_T, existing_E = all_km_pooled.get(method, ([], []))
            all_km_pooled[method] = (
                list(existing_T) + [t for t in T if t is not None],
                list(existing_E) + [e for t, e in zip(T, E) if t is not None],
            )
        last_true_km = true_km

    # Pool per-rep error DataFrames
    pooled_errors = {m: pd.concat(dfs, ignore_index=True)
                     for m, dfs in all_errors_pooled.items()}

    summary = pd.DataFrame(all_metrics)
    summary.to_csv(out / 'all_reps_metrics.csv', index=False)

    # Aggregate per method AND visit frequency
    agg = (summary.groupby(['method', 'visit_every'])
           .agg(sensitivity_mean=('sensitivity', 'mean'),
                sensitivity_std =('sensitivity', 'std'),
                specificity_mean=('specificity', 'mean'),
                specificity_std =('specificity', 'std'),
                ari_mean        =('ari',          'mean'),
                ari_std         =('ari',          'std'),
                l1_mean         =('l1_distance',  'mean'),
                l1_std          =('l1_distance',  'std'),
                compute_time_s  =('compute_time', 'mean'))
           .reset_index())
    agg.to_csv(out / 'summary_table.csv', index=False)

    print('\n\n── Summary ──')
    for vf in sorted(agg['visit_every'].unique()):
        print(f'\n  δ = {vf} days')
        print(agg[agg['visit_every'] == vf].drop(columns='visit_every').to_string(index=False))

    # KM plot: one per visit frequency, using all pooled replicates
    for vf in sorted(set(int(k.split('__d')[1]) for k in all_km_pooled
                         if '__d' in k)):
        km_for_freq = {k.split('__d')[0]: v
                       for k, v in all_km_pooled.items()
                       if k.endswith(f'__d{vf}')}
        tkm = last_true_km.get(vf, last_true_km.get(str(vf), {})) if last_true_km else {}
        plot_km_comparison(km_for_freq, cfg['w_shape'], cfg['w_scale'],
                           out / f'km_comparison_delta{vf}.pdf',
                           true_km_data=tkm)
    plot_error_histograms(pooled_errors, cfg['sentinel'],
                          str(out / 'error_hist'))


    # ── Save / overwrite all data files ──────────────────────────────────────
    combined_errors = pd.concat(
        [df.assign(method=m) for m, dfs in all_errors_pooled.items()
         for df in (dfs if isinstance(dfs, list) else [dfs])],
        ignore_index=True)
    combined_errors.to_csv(out / 'pooled_errors.csv', index=False)

    km_save = {m: {'T': [float(x) for x in T], 'E': [int(e) for e in E]}
               for m, (T, E) in all_km_pooled.items()}
    with open(out / 'km_data.json', 'w') as f:
        json.dump(km_save, f)

    if last_true_km:
        if existing_true_km:
            for vf, tkm in last_true_km.items():
                key = str(vf)
                if key in existing_true_km:
                    last_true_km[vf] = {
                        'T': existing_true_km[key]['T'] + tkm['T'],
                        'E': existing_true_km[key]['E'] + tkm['E'],
                    }
        # Save with string keys for JSON compatibility
        with open(out / 'true_km_data.json', 'w') as f:
            json.dump({str(k): v for k, v in last_true_km.items()}, f)

    total_reps = existing_reps + cfg['n_reps']
    print(f'\nAll results saved to {out}  ({total_reps} total replicates)')

    total_reps = existing_reps + cfg['n_reps']
    print(f'\nAll results saved to {out}  ({total_reps} total replicates)')


if __name__ == '__main__':
    main()
