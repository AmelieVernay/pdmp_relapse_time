import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from matplotlib import colors
from matplotlib.colors import LinearSegmentedColormap
from sklearn.neighbors import KernelDensity


# --------------- plt global parameters ---------------
plt.rc('text', usetex = True)

params = {
      'axes.titlesize': 30,
      'axes.labelsize': 20,
      'xtick.labelsize' :15,
      'ytick.labelsize': 15,
      'text.latex.preamble' : [r'\usepackage{amsmath}'],
      'font.family': 'serif',
      'font.serif': 'Latin Modern Roman',
      'axes.grid': True,
      'axes.grid.axis': 'y',
      'axes.labelpad': 30.0,
      'grid.linestyle': '-',
      'grid.alpha': 0.4,
      'figure.autolayout': True, # tight_layout()
      'patch.edgecolor': 'w',
     }
plt.rcParams.update(params)



with open('fitted_parameters_real_data.json', 'r') as f:
    data = json.load(f)


keys_to_extract = ['subject', 'v_remission_hat', 'v_relapse_hat', 'T1_hat', 'T2_hat', 'relapse_time_hat']
results = {subject: {key: data[subject].get(key) for key in keys_to_extract} for subject in data}
results = pd.DataFrame.from_dict(results, orient='index').convert_dtypes(convert_boolean=False)


## v_{-1}
#plt.figure(figsize=(12, 8))
#ax = sns.histplot(-results['v_remission_hat'], color='#0E172A', stat='probability', binwidth=0.01)
## change boxes transparency
#for patch in ax.patches:
#    r, g, b, a = patch.get_facecolor()
#    patch.set_facecolor((r, g, b, .75))
## remove borders except left & bottom ones
#for s in ['top', 'left', 'right']:
#    ax.spines[s].set_visible(False)
## Remove y ticks but not y labels
#ax.tick_params(axis='y', which=u'both',length=0)

#plt.xlabel(r'$\widehat{v_{-1}}$', fontsize=25)
#plt.ylabel('Density')
#image_format = 'png' # e.g .png, .svg, etc.
#image_name = 'v_remission_hat.png'
#plt.savefig(f'../figures/{image_name}', format=image_format, dpi=250)

## v_{1}
#plt.figure(figsize=(12, 8))
#ax = sns.histplot(results['v_relapse_hat'][results['v_relapse_hat'].notna()], color='#0E172A', stat='probability', binwidth=0.01)
## change boxes transparency
#for patch in ax.patches:
#    r, g, b, a = patch.get_facecolor()
#    patch.set_facecolor((r, g, b, .75))
## remove borders except left & bottom ones
#for s in ['top', 'left', 'right']:
#    ax.spines[s].set_visible(False)
## Remove y ticks but not y labels
#ax.tick_params(axis='y', which=u'both',length=0)

#plt.xlabel(r'$\widehat{v_{1}}$', fontsize=25)
#plt.ylabel('Density')
#image_format = 'png' # e.g .png, .svg, etc.
#image_name = 'v_relapse_hat.png'
#plt.savefig(f'../figures/{image_name}', format=image_format, dpi=250)

res_relapse = results[results['v_relapse_hat'].notna()]
df = pd.DataFrame({'T1': res_relapse['T1_hat'].to_numpy(), 'T2minusT1': res_relapse['relapse_time_hat'].to_numpy()})

custom_colors = [
    '#E5E4E2', # frst color
    '#0E172A', # last color
]
custom_cmap = LinearSegmentedColormap.from_list("custom_gradient", custom_colors)

## 2D hist
#dist1 = df['T1']
#dist2 = df['T2minusT1']
#plt.hist2d(dist1, dist2, bins=(10, 10), density=True, norm=colors.LogNorm(), cmap=custom_cmap)
#plt.colorbar()
#plt.xlim(-10, 900)
#plt.ylim(-10, 2000)
#plt.show()

## 2D hist
#plt.figure(figsize=(12, 12))
#H, xedges, yedges = np.histogram2d(dist1, dist2, density=True)
## H_normalized = H/float(az1.shape[0]) # the integral over the histogrm is 1
#H_normalized = H/H.max((0, 1)) # the max value of the histogrm is 1
#extent = [xedges[0], xedges[-1], yedges[0], yedges[-1]]
#plt.imshow(H_normalized, extent=extent, cmap=custom_cmap, interpolation='none', origin ='lower')
#plt.colorbar()
#plt.xlim(-10, 900)
#plt.ylim(-10, 2000)
#plt.show()

# Joint plot + marginals
sns.jointplot(data=df, x='T1', y='T2minusT1', kind='kde', color='#0E172A')
plt.xlabel(r'$\widehat{T_1}$', fontsize=25)
plt.ylabel(r'$\widehat{T_2} - \widehat{T_1}$', fontsize=25)
image_format = 'png' # e.g .png, .svg, etc.
image_name = 'jointdist.png'
plt.savefig(f'../figures/{image_name}', format=image_format, dpi=250)


T1 = df['T1']
T2mT1 = df['T2minusT1']
kdeT1 = KernelDensity(bandwidth=0.1).fit(T1.to_numpy().reshape(-1, 1))
kdeT2mT1 = KernelDensity(bandwidth=0.1).fit(T2mT1.to_numpy().reshape(-1, 1))
X = kdeT1.sample(1000)
Y = kdeT2mT1.sample(1000)
dfsampled = pd.DataFrame({'T1': X.ravel(), 'T2minusT1': Y.ravel()})

p = sns.jointplot(data=dfsampled, x='T1', y='T2minusT1', kind='kde', color='#0E172A')
p.ax_marg_x.remove()
p.ax_marg_y.remove()
plt.xlabel(r'$X$', fontsize=25)
plt.ylabel(r'$Y$', fontsize=25)
image_format = 'png' # e.g .png, .svg, etc.
image_name = 'jointdistsampled.png'
plt.savefig(f'../figures/{image_name}', format=image_format, dpi=250)



