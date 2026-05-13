import json

import numpy as np
import pandas as pd
pd.options.mode.chained_assignment = None  # default='warn'
from scipy.optimize import curve_fit

import piecewise_regression


class Trajectory:
    def __init__(self, data, x_key, y_key, remission_key):
        self.x = np.asarray(data[x_key])
        self.y = np.asarray(data[y_key])
        self.remission_threshold = data[remission_key]
        self.xmax = self.x[-1]
    
    def reverse_trajectory(self, start_idx):
        self.x = self.x[int(start_idx):]
        self.x = -(self.x - self.xmax)[::-1]
        self.y = self.y[int(start_idx):][::-1]
    
    @staticmethod
    def not_exceeding_thresh(y, thresh=5, up_to_idx=5):
        return np.all(y[:up_to_idx] < thresh)
    
    def fit_flow_curve(self, x, y, flow, **kwargs):
        try:
            popt, _ = curve_fit(flow, x, np.log(y + 1), **kwargs)
            self._a = np.exp(popt[0])
            self._b = popt[1]
        except RuntimeError as e:
            print(e)

    def intersect_remission(self):
        self._jump_time = np.log(self._a / self.remission_threshold) / self._b
        self._pts_before_jump  = np.sum(self.x <= self._jump_time)

    def compute_fit_error(self):
        self.error_before_jump = np.linalg.norm(
            self.y[0:self._pts_before_jump]
              - self._a*np.exp(-self.x[0:self._pts_before_jump]*self._b),
            ord=2
        )**2
        self.error_after_jump  = np.linalg.norm(
            self.y[self._pts_before_jump:] - self.remission_threshold,
            ord=2
        )**2
        self.fit_error = self.error_before_jump + self.error_after_jump

    @staticmethod
    def linear_flow(x, a, b):
        return a - b*x  # linearization of a' * np.exp(-x*b)

    def get_jump_time(self, start_idx=None):

        if start_idx is not None:
            self.reverse_trajectory(start_idx)
        
        if self.not_exceeding_thresh(self.y):
            return None, None, None, None, None

        delta_opt = np.inf
        idx_opt = self.a = self.b = None
        for idx in range(3, len(self.x)):
            xdata = self.x[0:idx]
            ydata = self.y[0:idx]
            
            self.fit_flow_curve(xdata, ydata, self.linear_flow)
            self.intersect_remission()
            self.compute_fit_error()
            
            # update parameters if fitting error decreases
            if (self.fit_error < delta_opt and self._jump_time > 0 and self._jump_time < self.xmax):  # added last condition on bug fix when x_0 is very low
                self.jump_time = self._jump_time
                delta_opt = self.fit_error
                idx_opt = idx  # number of points used to fit the best curve
                self.a = self._a
                self.b = self._b
            
            # stop loop if fitting error stops decreasing anymore
            # and at least 15 points have been visited
            if (self.fit_error > delta_opt and self._jump_time > 0 and idx > 15):
                break
        
        self.pts_before_jump = np.sum(self.x <= self.jump_time)
        # get jump time relative to reversed and truncated trajectory
        if start_idx is not None:
            self.jump_time = -self.jump_time + self.xmax
            self.pts_before_jump = np.sum(self.x >= self.jump_time)
        
        if self.b is not None and self.b < 0.005:  # could have used bounds in curve_fit() but leads to bad estimates at the boundary and is very slow
            return None, None, None, None, None
        
        return self.jump_time, idx_opt, self.pts_before_jump, self.a, self.b
    
    def get_jump_time_pwr(self):
        mod = None
        if self.not_exceeding_thresh(self.y):
            return None, None
        time = self.x
        spike = np.log(self.y + 1)
        ms = piecewise_regression.ModelSelection(time, spike, max_breakpoints=2)
        best_bic = min((bic for bic in [ms.model_summaries[k]['bic'] for k in [1, 2]] if bic is not None), default=None)
        print(best_bic)
        for mod_k in ms.model_summaries:
            if mod_k['bic'] == best_bic:
                mod = mod_k
                print(mod)
            else:
                continue
        try:
            T1_hat = mod['estimates']['breakpoint1']['estimate']
            print(T1_hat)
        except:
            T1_hat = None
        T2_hat = None
        if (mod['n_breakpoints'] == 2) and (mod['converged']):
            T2_hat = mod['estimates']['breakpoint2']['estimate']
        return T1_hat, T2_hat



def cohort_analysis(data):
    subjects = data.keys()

    for i, s in enumerate(list(subjects)):
        print(f'Fitting trajectories: {(i + 1)/len(subjects):2.0%}', end='\r')
        trajectory = Trajectory(data=data[s], x_key='cum_day_diff', y_key='spike', remission_key='remission_thresh')
        popped = 0
        T1, T2 = trajectory.get_jump_time_pwr()
        if T1 is None:
            data.pop(s)
            popped += 1
            continue
        
        data[s].update({
            'T1_hat': T1, 'T2_hat': T2,
            'relapse_time_hat':  T2 - T1 if T2 is not None else None,
            'survival_time_hat': T2 - T1 if T2 is not None else data[s]['last_visit'] - T1,
            'censored_hat': T2 is None,
        })
    
    print()
    print(f'{popped} model(s) popped.')
    return data


def get_survival_times(data, path, variable=None):
    keys_to_extract = ['subject', 'T1_true', 'T1_hat', 'T2_true', 'T2_hat', 'weibull_shape_true', 'weibull_scale_true', 'censored_true', 'censored_hat', 'relapse_time_hat', 'survival_time_hat', 'visit_every', 'sigma', 'n_samples']
    results = {subject: {key: data[subject].get(key) for key in keys_to_extract} for subject in data}
    results = pd.DataFrame.from_dict(results, orient='index').convert_dtypes(convert_boolean=False)
    results['event_hat'] = 1 - results['censored_hat']
    results['variable_parameter'] = variable
    results.to_csv(path, index=False)


# ADAPT EVENT VS CENSONRED FOR APPLICATION
def get_survival_times_application(data, path):
    keys_to_extract = ['subject', 'T1_hat', 'T2_hat', 'censored_hat', 'relapse_time_hat', 'survival_time_hat', 'v_remission_hat', 'v_relapse_hat', 'arm']
    results = {subject: {key: data[subject].get(key) for key in keys_to_extract} for subject in data}
    results = pd.DataFrame.from_dict(results, orient='index').convert_dtypes(convert_boolean=False)
    results['event_hat'] = 1 - results['censored_hat']
    results.to_csv(path, index=False)
    return results
