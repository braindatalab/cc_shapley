# %%
import numpy as np
import pickle
import os
import matplotlib.pyplot as plt

fontsize=30
ticksize=16

# %%
# setup
modification_links = ['H_B','H_Y','G_Y','G_H']
features = ['B','H','G'] # in topological order
modification_values = [-1.0, -0.75, -0.5, -0.25, -0.1, 0.0, 0.1, 0.25, 0.5, 0.75, 1.0]
results_path = os.path.join('results','diabetes')
def filename(
        modification_link: str,
        modification_value: float,
    ) -> str:
    return f'deviation_cc_shapley_values_{modification_link}_{modification_value}.pkl'

# %%
# load files
deviations = {}
for modification_link in modification_links:
    deviations[modification_link] = {}
    for modification_value in modification_values:
        deviations[modification_link][modification_value] = None
        file_path = os.path.join(results_path, filename(modification_link, modification_value))
        with open(file_path, 'rb') as f:
            results = pickle.load(f)
        for i, feature in enumerate(features):
            sum_of_shapley_values = np.abs(np.stack(results['cc_shapley_values'], axis=1)).sum(axis=1)
            deviations[modification_link][modification_value] = (
                results['modified_cc_shapley_values'][i] 
                - results['cc_shapley_values'][i]
            ) / sum_of_shapley_values

# %%
def deviation_key_to_label(key: str, as_alpha: bool=False) -> str:
    effect, cause = key.split('_')
    if not as_alpha:
        return rf'{cause} $\rightarrow$ {effect}'
    else:
        return rf'$\alpha_{{{cause} \rightarrow {effect}}}$'



# %%
# plot deviations in rows according to features and columns according to modification links
fig, axes = plt.subplots(len(features), len(modification_links), figsize=(27,22))
# set title
for i, feature in enumerate(features):
    for j, modification_link in enumerate(modification_links):
        ax = axes[i,j]
        for modification_value in modification_values:
            y_values = deviations[modification_link][modification_value]
            y_values_mean = np.mean(y_values)
            y_values_std = np.std(y_values) # / np.sqrt(len(y_values))    
            # plot mean and std as error bars
            ax.errorbar(
                modification_value,
                y_values_mean,
                yerr=y_values_std,
                fmt='o',
                color='k',
                markersize=8,
            )
        # set title and labels
        ax.set_title(deviation_key_to_label(modification_link),fontsize=fontsize)
        ax.set_xlabel(r'$\Delta_{{rel}}$'+deviation_key_to_label(modification_link, as_alpha=True),fontsize=fontsize)
        ax.set_ylabel(fr'$\Delta_{{norm}} \phi_{{cc}}({feature})$',fontsize=fontsize)
        # set tick size
        ax.tick_params(axis='both', which='major', labelsize=ticksize)
        # set x and y limits to [-1.0,1.0]
        ax.set_xlim(-1.05, 1.05)
        ax.set_ylim(-1.05, 1.05)
plt.subplots_adjust(hspace=0.3, wspace=0.3)
plt.tight_layout()
plt.savefig(os.path.join(results_path, 'cc_shapley_robustness_diabetes.png'), dpi=300)



        
# %%
