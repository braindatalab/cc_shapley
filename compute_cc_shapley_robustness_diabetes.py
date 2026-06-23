import importlib
import os
from itertools import combinations
from copy import deepcopy
import math
from typing import List, Any, Tuple, Callable, Optional, Tuple
import pickle 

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
                   list_is_strictly_increasing, sigmoid,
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
    results_path = os.path.join(get_original_cwd(), cfg.results_folder)
    assert cfg.data.name == 'diabetes_risk', "This script is only for the diabetes risk dataset"
    modification_link = cfg.get('modification_link',None)
    assert modification_link in ['H_B', 'H_Y', 'G_Y','G_H'],\
        "Invalid modification link"
    relative_modification = cfg.get('relative_modification', None)
    assert relative_modification is not None, "Please specify a modification value"


    data_module = importlib.import_module(cfg.data.data_module)
    dataset_loader = getattr(data_module, cfg.data.dataset_loader)
    scm = dataset_loader()
    modified_scm = deepcopy(scm)
    # modify the SCM according to the specified modification link and value
    if modification_link.startswith('H'):
        if modification_link.endswith('B'):
            def modified_f_H(B,Y,U):
                default_value = 0.01
                modification_value = default_value + default_value * relative_modification
                return 5 + 10 * Y + modification_value * B**2 + U
        elif modification_link.endswith('Y'):
            def modified_f_H(B,Y,U):
                default_value = 10
                modification_value = default_value + default_value * relative_modification
                return 5 + modification_value * Y + 0.01 * B**2 + U
        else:
            raise ValueError("Invalid modification link")
        modified_scm.functions_dict['H'] = {
            'parents': scm.functions_dict['H']['parents'],
            'function': modified_f_H,
            'noise': scm.functions_dict['H']['noise'],
        }
    if modification_link.startswith('G'):
        if modification_link.endswith('Y'):
            def modified_f_G(B,Y,H,U):
                default_value = 20
                modification_value = default_value + default_value * relative_modification  
                return 90 + modification_value * Y + 30 * sigmoid(-0.5 * (H-5)) + B  + U
        elif modification_link.endswith('H'):
            def modified_f_G(B,Y,H,U):
                default_value = 0.5
                modification_value = default_value + default_value * relative_modification
                return 90 + 20 * Y + 30 * sigmoid(-modification_value * (H-5)) + B  + U
        else:
            raise ValueError("Invalid modification link")
        modified_scm.functions_dict['G'] = {
            'parents': scm.functions_dict['G']['parents'],
            'function': modified_f_G,
            'noise': scm.functions_dict['G']['noise'],
        }
    elif modification_link is not None:
        print('Considering no modification')
    else:
        raise ValueError("Invalid modification link")
    
    n_train = int(cfg.data.fit_kwargs.n_train)
    n_test = int(cfg.data.fit_kwargs.n_test)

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
    all_subfeatures = subfeatures_as_tuples(features)
    if not subset:
        do_subfeature_combinations = do_split_list_of_tuples(all_subfeatures,None)
    else:
        do_subfeature_combinations = do_split_list_of_tuples(
            all_subfeatures,
            feature_subset_ordered,
        )






    # %%
    # create correct interventional models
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

    # create modified interventional models
    # First model: observation + do(remaining variables)
    # Second model: do(remaining variables)
    modified_int_models = {key: [create_model(), create_model()] for key in do_subfeature_combinations}
    # fit / replace by constants
    print('Fitting modified interventional models...')
    for key, (obs_do_model, do_model) in tqdm(modified_int_models.items()):
        sf_obs, sf_do = key
        modified_scm_do = modified_scm.do_marginal(variables=sf_do)
        train_sample = modified_scm_do.marginal([sf_obs,] + list(sf_do)+[target,],n_train).T
        if len(key[1]) == 0:
            # replace do_model by constant
            marginal_samples = modified_scm_do.marginal(target,n_train).T
            if not classification:
                # multivariate regression case not implemented currently
                assert marginal_samples.shape[1] == 1,\
                    "Multivariate regression not implemented currently"
                modified_int_models[key][1] = marginal_samples.mean().item()
            else:
                red_ind = cfg.data.plot_kwargs.get(
                    'multivariate_reduction',
                    -1,
                )
                freq_in_data = freq(marginal_samples)
                if red_ind is not None:
                    modified_int_models[key][1] = freq_in_data[red_ind].item()
                else:
                    modified_int_models[key][1] = int_expectation(freq_in_data, axis=-1).item()

        else:
            do_model.fit(train_sample[:,1:-1], train_sample[:,-1])
        obs_do_model.fit(train_sample[:,:-1], train_sample[:,-1])

    # function for computing cc-Shapley values
    def shapley_value_do(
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


    # compute cc-Shapley values with correct and modified model
    x_test = scm(n_test).T
    shap_collection_do = []
    modified_shap_collection_do = []
    print('Computing Shapley values...')
    for variable in tqdm(feature_subset_ordered):
        shap_collection_do.append(shapley_value_do(variable=variable,x=x_test,int_models=int_models))
        modified_shap_collection_do.append(shapley_value_do(variable=variable,x=x_test,int_models=modified_int_models))

    # save with pickle
    filename = f'deviation_cc_shapley_values_{modification_link}_{relative_modification}.pkl'
    filepath = os.path.join(results_path,'diabetes')
    os.makedirs(filepath, exist_ok=True)
    results_file = os.path.join(filepath, filename)
    print(f'Saving results in {results_file}')
    with open(results_file, 'wb') as f:
        pickle.dump({
            'features': feature_subset_ordered,
            'cc_shapley_values': shap_collection_do,
            'modified_cc_shapley_values': modified_shap_collection_do,
        }, f)
        



if __name__ == "__main__":
    run_main()

