import importlib
import os
from itertools import combinations
from copy import deepcopy
import math
from typing import List, Any, Tuple, Callable, Optional, Tuple

import hydra
from hydra.utils import get_original_cwd
from omegaconf import DictConfig
import numpy as np
from xgboost import XGBClassifier, XGBRegressor
from tqdm import tqdm
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import matplotlib.cm as cm
import matplotlib
import shap

from SCM.generic_scms import GenericSCM
from utils import (freq,
                   int_expectation,
                   remove_from_tuple,
                   list_is_strictly_increasing,
)


def subfeatures_as_tuples(features: Tuple[str]) -> List[Tuple]:
    return [
        tuple(c)
        for r in range(len(features) + 1)
        for c in combinations(features, r)
    ]

def do_split_list_of_tuples(list_of_tuples: List[Tuple],
                            feature_subset: Optional[Tuple[str]]=None):
    def do_split(t: Tuple):
        result = []
        for el in t:
            if feature_subset is not None:
                if el not in feature_subset:
                    continue
            result.append((el, remove_from_tuple(t, el)))
        return result
    result = []
    for i in range(len(list_of_tuples)): 
        result += do_split(list_of_tuples[i])
    return result

@hydra.main(config_path='config', config_name='config')
def run_main(cfg: DictConfig) -> None:
    print(f'Computing Shapley values for dataset {cfg.data.name} with target {cfg.data.fit_kwargs.target}')
    fontsize = cfg.plotting.shapley_fontsize
    ticksize = cfg.plotting.shapley_ticksize
    results_path = os.path.join(
        get_original_cwd(),
        cfg.results_folder,
        cfg.data.results_subfolder
    )
    os.makedirs(results_path, exist_ok=True)

    data_module = importlib.import_module(cfg.data.data_module)
    dataset_loader = getattr(data_module, cfg.data.dataset_loader)
    scm = dataset_loader()
    n_train = int(cfg.data.fit_kwargs.n_train)
    n_test = int(cfg.data.fit_kwargs.n_test)
    alpha = cfg.data.plot_kwargs.get('shapley_alpha', 0.05)

    if cfg.data.problem_type == 'classification':
        classification = True
    else:
        classification = False

    if classification:
        create_model = lambda: XGBClassifier()
    else:
        create_model = lambda: XGBRegressor()


    target = cfg.data.fit_kwargs.target
    features = tuple(deepcopy(scm.labels.feature_names))
    features =  remove_from_tuple(features,target)
    feature_subset = cfg.data.plot_kwargs.get('shapley_feature_subset', None)
    if feature_subset is not None:
        subset = True
        # sort according to order in features 
        # which are expected to be in topoligical order
        feature_subset_ordered = tuple(
            [f for f in features if f in set(feature_subset)]
        )
        print(f'Using the subset of features {feature_subset_ordered}')
    else:
        subset = False
        feature_subset_ordered = features
        print(f'Using all features {feature_subset_ordered}')
    
    # create all scenarios
    # observational
    all_subfeatures = subfeatures_as_tuples(features)
    # interventional
    if not subset:
        do_subfeature_combinations = do_split_list_of_tuples(all_subfeatures,None)
    else:
        do_subfeature_combinations = do_split_list_of_tuples(
            all_subfeatures,
            feature_subset_ordered,
        )




    # create observational models
    obs_models = {sf: create_model() for sf in all_subfeatures}

    # replace trivial functions by constant
    # fit the rest to the training data
    print('Fitting observational models...')
    for sf, model in tqdm(obs_models.items()):
        if len(sf) == 0:
            # replace do_model by constant
            marginal_samples = scm.marginal(target,n_train).T
            if not classification:
                # multivariate regression case not implemented currently
                assert marginal_samples.shape[1] == 1,\
                    "Multivariate regression not implemented currently"
                obs_models[sf] = marginal_samples.mean().item()
            else:
                red_ind = cfg.data.plot_kwargs.get(
                    'multivariate_reduction',
                    -1,
                )
                freq_in_data = freq(marginal_samples)
                if red_ind is not None:
                    obs_models[sf] = freq_in_data[red_ind].item()
                else:
                    obs_models[sf] = int_expectation(freq_in_data, axis=-1).item()

            continue

        assert list_is_strictly_increasing(
            [scm.labels(f) for f in sf]
        )
        train_sample = scm.marginal(list(sf) +[target,],n_train).T 
        model.fit(train_sample[:,:-1], train_sample[:,-1])



    # %%
    # create interventional models
    # First model: observation + do(remaining variables)
    # Second model: do(remaining variables)
    int_models = {key: [create_model(), create_model()] for key in do_subfeature_combinations}
    # fit / replace by constants
    print('Fitting interventional models...')
    for key, (obs_do_model, do_model) in tqdm(int_models.items()):
        sf_obs, sf_do = key
        scm_do = scm.do_marginal(variables=sf_do)
        train_sample = scm_do.marginal([sf_obs,] + list(sf_do)+[target,],n_train).T
        if len(key[1]) == 0:
            # replace do_model by constant
            marginal_samples = scm_do.marginal(target,n_train).T
            if not classification:
                # multivariate regression case not implemented currently
                assert marginal_samples.shape[1] == 1,\
                    "Multivariate regression not implemented currently"
                int_models[key][1] = marginal_samples.mean().item()
            else:
                red_ind = cfg.data.plot_kwargs.get(
                    'multivariate_reduction',
                    -1,
                )
                freq_in_data = freq(marginal_samples)
                if red_ind is not None:
                    int_models[key][1] = freq_in_data[red_ind].item()
                else:
                    int_models[key][1] = int_expectation(freq_in_data, axis=-1).item()

        else:
            do_model.fit(train_sample[:,1:-1], train_sample[:,-1])
        obs_do_model.fit(train_sample[:,:-1], train_sample[:,-1])

    # function for computing classical Shapley value
    def shapley_value(
        variable: str,
        x: np.ndarray,
    ) -> np.ndarray:
        result = np.zeros(x.shape[0])
        for sf in all_subfeatures:
            if variable not in sf:
                continue
            S = remove_from_tuple(sf, variable)
            coeff = math.factorial(len(S)) * \
                    math.factorial(len(features)-len(S)-1) / \
                    math.factorial(len(features))
            sf_ind = [scm.labels(f) for f in sf]
            S_ind = [scm.labels(f) for f in S]
            assert list_is_strictly_increasing(sf_ind), "Indexing problem"
            assert list_is_strictly_increasing(S_ind), "Indexing problem"
            if classification:
                # use specified class - by default last class
                red_ind = cfg.data.plot_kwargs.get('multivariate_reduction',-1)
                if len(S) == 0:
                    assert type(obs_models[S]) is float
                    f_S = obs_models[S] * np.ones(result.shape)
                else:
                    assert type(obs_models[S]) is XGBClassifier
                    if red_ind is not None:
                        f_S = obs_models[S].predict_proba(x[:,S_ind])[:,red_ind]
                    else:
                        f_S = int_expectation(obs_models[S].predict_proba(x[:,S_ind]), axis=1)
                if red_ind is not None:
                    f_sf = obs_models[sf].predict_proba(x[:, sf_ind])[:,red_ind]
                else:
                    f_sf = int_expectation(obs_models[sf].predict_proba(x[:, sf_ind]), axis=1)
            else:
                if len(S) == 0:
                    assert type(obs_models[S]) is float
                    f_S = obs_models[S] * np.ones(result.shape)
                else:
                    assert type(obs_models[S]) is XGBRegressor
                    f_S = obs_models[S].predict(x[:,S_ind]).squeeze()
                f_sf = obs_models[sf].predict(x[:, sf_ind]).squeeze()
            assert f_sf.shape == result.shape and f_S.shape == result.shape
            result += coeff * (f_sf - f_S)
        return result


        
        


    # function for computing Shapley values with intervention
    def shapley_value_cc(
            variable: str,
            x: np.ndarray,
            int_models=int_models
    ):
        result = np.zeros(x.shape[0])
        for (sf_obs,sf_do),(model_obs_do, model_do) in int_models.items():
            if variable != sf_obs:
                continue
            coeff = math.factorial(len(sf_do)) * \
                    math.factorial(len(features)-len(sf_do)-1) / \
                    math.factorial(len(features))
            sf_obs_ind = scm.labels(sf_obs)
            sf_do_ind = [scm.labels(f) for f  in sf_do]
            assert list_is_strictly_increasing(sf_do_ind)
            if classification:
                # use specified class - by default last class
                red_ind = cfg.data.plot_kwargs.get('multivariate_reduction',-1)
                if len(sf_do) == 0:
                    assert type(model_do) is float
                    f_do = model_do * np.ones(result.shape)
                else:
                    assert type(model_do) is XGBClassifier
                    if red_ind is not None:
                        f_do = model_do.predict_proba(x[:,sf_do_ind])[:,red_ind]
                    else:
                        f_do = int_expectation(model_do.predict_proba(x[:,sf_do_ind]), axis=1)
                if red_ind is not None:
                    f_obs_do = model_obs_do.predict_proba(x[:, [sf_obs_ind,]+sf_do_ind])[:,red_ind]
                else:
                    f_obs_do = int_expectation(
                        model_obs_do.predict_proba(x[:, [sf_obs_ind,]+sf_do_ind]),
                        axis=1
                    )
            else:
                if len(sf_do) == 0:
                    assert type(model_do) is float
                    f_do = model_do * np.ones(result.shape)
                else:
                    assert type(model_do) is XGBRegressor
                    f_do = model_do.predict(x[:,sf_do_ind]).squeeze()
                f_obs_do = model_obs_do.predict(x[:, [sf_obs_ind,]+sf_do_ind]).squeeze()
            assert f_obs_do.shape == result.shape and f_do.shape == result.shape
            result += coeff * (f_obs_do - f_do)
        return result


    # compute Shapley values
    x_test = scm(n_test).T
    shap_collection = []
    shap_collection_do = []
    print('Computing Shapley values...')
    for variable in tqdm(feature_subset_ordered):
        shap_collection.append(shapley_value(variable=variable,x=x_test))
        shap_collection_do.append(shapley_value_cc(variable=variable,x=x_test))

    shap_collection = np.stack(shap_collection, axis=0)
    shap_collection_do = np.stack(shap_collection_do, axis=0)






    # restrict to features_subset_ordered
    feature_subset_ordered_ind = [scm.labels(f) for f in feature_subset_ordered]
    x_test_features = x_test[:,feature_subset_ordered_ind]




    plt.figure()
    _, axs = plt.subplots(
        nrows=1,
        ncols=2,
        figsize=(12, 4),
        sharey=True,
    )
    plt.sca(axs[0])
    expl = shap.Explanation(
        values=shap_collection.T,
        data=x_test_features,
        feature_names=feature_subset_ordered,
    )

    if feature_subset is not None:
        plotting_order = np.arange(len(feature_subset_ordered))
    else:
        plotting_order = expl.abs.mean(0)



    shap_ax = shap.plots.beeswarm(expl,
                      alpha=alpha,
                      color_bar=False,
                      show=False,
                      order=plotting_order,
    )
    shap_ax.set_xlim(cfg.data.plot_kwargs.shapley_xlim)
    shap_ax.set_xlabel("Shapley values", fontsize=fontsize)   
    shap_ax.set_ylabel(shap_ax.get_ylabel(), fontsize=fontsize)  
    shap_ax.tick_params(axis='x', labelsize=ticksize)
    shap_ax.tick_params(axis='y', labelsize=fontsize)

    plt.sca(axs[1])
    expl_do = shap.Explanation(
        values=shap_collection_do.T,
        data=x_test_features,
        feature_names=feature_subset_ordered,
    )
    
    shap_ax = shap.plots.beeswarm(expl_do,
                      alpha=alpha,
                      color_bar=True,
                      show=False,
                      order=plotting_order, # same order as above
    )
    shap_ax.set_xlim(cfg.data.plot_kwargs.shapley_xlim)
    shap_ax.tick_params(axis='x', labelsize=ticksize)
    shap_ax.tick_params(axis='y', labelsize=fontsize)
    shap_ax.set_xlabel("cc-Shapley values", fontsize=fontsize)  
    shap_ax.set_ylabel(shap_ax.get_ylabel(), fontsize=fontsize)  


    if not subset:
        filename = f'Shapley_values_{cfg.data.name}_{cfg.data.fit_kwargs.target}.png'
    else:
        feature_string_list = feature_subset_ordered[0]
        for feature in feature_subset_ordered[1:]:
            feature_string_list += f'_{feature}'
        filename = f'Shapley_values_{cfg.data.name}'\
            f'_{cfg.data.fit_kwargs.target}_subset_{feature_string_list}.png'
    plt.tight_layout()
    print('Saving plot to', os.path.join(results_path,filename))
    plt.savefig(os.path.join(results_path,filename))
    plt.close()

if __name__ == "__main__":
    run_main()

