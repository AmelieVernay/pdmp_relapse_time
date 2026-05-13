import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix


with open('fitted_parameters.json', 'r') as f:
    data = json.load(f)
    

threshold = 10

for k in data.keys():
    spike = np.array(data[k]['spike'])
    time = np.array(data[k]['cum_day_diff'])
    # estimate T1 and T2 with threshold method
    T1_idx = np.where(spike < threshold)[0][0]
    T1 = time[T1_idx] + 0.5*(time[T1_idx] - time[T1_idx - 1])
    censored = spike[-1] < threshold
    if censored:
        T2 = None
    else:
        T2_idx = np.where(spike < threshold)[0][-1]
        T2 = time[T2_idx] + 0.5*(time[T2_idx + 1] - time[T2_idx])

    data[k].update({'T1_thresh': T1, 'T2_thresh': T2, 'censored_thresh': censored})
    
    T1_true = data[k]['T1_true']
    T2_true = data[k]['T2_true']
    # compute metric
    if not censored and not data[k]['censored_hat'] and not data[k]['censored_true']:
        relapse_true = T2_true - T1_true
        relapse_thresh_hat = T2 - T1
        relapse_pdmp_hat = data[k]['T2_hat'] - data[k]['T1_hat']
        thresh_metric = np.abs(relapse_true - relapse_thresh_hat) > data[k]['visit_every']
        pdmp_metric = np.abs(relapse_true - relapse_pdmp_hat) > data[k]['visit_every']
    else:
        thresh_metric = None
        pdmp_metric = None
    
    data[k].update({'thresh_metric': thresh_metric, 'pdmp_metric': pdmp_metric})
    


keys_to_extract = ['subject', 'thresh_metric', 'pdmp_metric', 'censored_true', 'censored_hat', 'censored_thresh', 'censored_true', 'censored_hat', 'visit_every', 'T1_true', 'T2_true', 'T1_thresh', 'T2_thresh']
results = {subject: {key: data[subject].get(key) for key in keys_to_extract} for subject in data}
results = pd.DataFrame.from_dict(results, orient='index').convert_dtypes(convert_boolean=False)
results['T1_abs_err'] = (results['T1_true'] - results['T1_thresh']).abs()
results['T2_abs_err'] = (results['T2_true'] - results['T2_thresh']).abs()
results['threshold'] = np.repeat(threshold, len(results))
results.to_csv('res10.csv', index=False)


# custom pandas aggregate method
percentage = lambda x: x.sum()*100 / len([i for i in x if i is not None])
percentage.__name__ = 'percentage'

def get_statistics(data, variable):
    result = data.groupby(variable).agg(
        {
            'thresh_metric': percentage,
        }
    ).reset_index()
    #result.columns = result.columns.map('_'.join).str.strip('_')
    return result

#stat = get_statistics(results, 'visit_every')
#print(stat)
#stat.to_csv('stat10.csv', index=False)



def get_confusion_matrix(data, variable):
    names = ['true_relapse', 'false_censoring', 'false_relapse', 'true_censoring']
    variable_range = list(pd.unique(data[variable]))
    cms_array = {v: confusion_matrix(data[data[variable] == v].censored_true.to_numpy(dtype=int)
, data[data[variable] == v].censored_thresh.to_numpy(dtype=int)
) for v in variable_range}
    cms_dict  = {key: dict(zip(names, [i for i in value.ravel()])) for key, value in cms_array.items()}
    return pd.DataFrame(cms_dict).T.reset_index().rename(columns={'index': variable})


#cm = get_confusion_matrix(results, 'visit_every')
#print(cm)
#cm.to_csv('cm_thresh10.csv', index=False)
