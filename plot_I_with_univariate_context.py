import importlib
from typing import Literal
import os
from copy import deepcopy

import hydra
from hydra.utils import get_original_cwd
from omegaconf import DictConfig
import numpy as np
from xgboost import XGBClassifier, XGBRegressor
from interpret.glassbox import (
    ExplainableBoostingRegressor,
)
import matplotlib
import matplotlib.pyplot as plt
from tqdm import tqdm

from utils import heatmap_values, binary_setting_evaluation
from SCM.generic_scms import GenericSCM



@hydra.main(config_path="config", config_name="config")
def run_main(cfg: DictConfig) -> None:
    fontsize = cfg.plotting.importance_fontsize
    matplotlib.rcParams.update({
        "font.size": fontsize,          # base font size
        "axes.labelsize": fontsize,     # x and y labels
        "xtick.labelsize": fontsize,    # x tick labels
        "ytick.labelsize": fontsize,    # y tick labels
        "legend.fontsize": fontsize,   # legend
    })
    results_path = os.path.join(get_original_cwd(), cfg.results_folder, cfg.data.results_subfolder)
    os.makedirs(results_path, exist_ok=True)

    data_module = importlib.import_module(cfg.data.data_module)
    dataset_loader = getattr(data_module, cfg.data.dataset_loader)
    scm = dataset_loader()
    assert type(scm) is GenericSCM, "Used wrong data, needs to be GenericSCM"
    target = cfg.data.fit_kwargs.target
    features = deepcopy(scm.labels.feature_names)
    features.remove(target)

    n_train = int(cfg.data.fit_kwargs.n_train)
    if cfg.data.problem_type == 'classification':
        classification = True
    else:
        classification = False
    resolution = cfg.data.plot_kwargs.resolution

    for setting in tqdm(features):
        for observable in features:
            if observable == setting:
                continue
            target=target

            # fitting...
            # actual model
            bivariate_train_sample = scm.marginal(
                [observable,setting,target],
                num_samples=n_train
            ).T

            if np.unique(bivariate_train_sample[:,0]).size == 2:
                binary_observable = True
            else:
                binary_observable = False
            if np.unique(bivariate_train_sample[:,1]).size == 2:
                binary_setting = True
            else:
                binary_setting = False

            bivariate_model_corrections = []
            if classification:
                create_model = lambda: XGBClassifier(objective='binary:logistic')
            else:
                create_model = lambda: XGBRegressor()
            bivariate_model = create_model()
            bivariate_model.fit(bivariate_train_sample[:,:-1],bivariate_train_sample[:,-1])
            if cfg.data.plot_kwargs.subtract_univariate_observable:
                if cfg.data.plot_kwargs.center_univariate_observable:
                    univariate_observable_correction = np.mean(bivariate_train_sample[:,-1]).item()
                else:
                    univariate_observable_correction = 0.0
                univariate_model_observable = create_model()
                univariate_model_observable.fit(
                    bivariate_train_sample[:,0:1],
                    bivariate_train_sample[:,-1],
                )
                if classification:
                    bivariate_model_corrections.append(
                        lambda X: univariate_model_observable.predict_proba(X[:,0:1])[:,-1] - \
                        univariate_observable_correction
                    )
                else:
                    bivariate_model_corrections.append(
                        lambda X: univariate_model_observable.predict(X[:,0:1]) - \
                        univariate_observable_correction
                    )
            if cfg.data.plot_kwargs.subtract_univariate_setting:
                univariate_model_setting = create_model()
                univariate_model_setting.fit(
                    bivariate_train_sample[:,1:2],
                    bivariate_train_sample[:,-1],
                )
                if classification:
                    bivariate_model_corrections.append(
                        lambda X: univariate_model_setting.predict_proba(X[:,1:2])[:,-1]
                    )
                else:
                    bivariate_model_corrections.append(
                        lambda X: univariate_model_setting.predict(X[:,1:2])
                    )



            # intervened model
            scm_do = scm.do_marginal(setting)

            bivariate_train_sample_do = scm_do.marginal(
                [observable,setting,target],
                num_samples=n_train
            ).T

            bivariate_model_do = create_model()
            bivariate_model_do.fit(
                bivariate_train_sample_do[:,:-1],
                bivariate_train_sample_do[:,-1])

            bivariate_model_corrections_do = []
            if cfg.data.plot_kwargs.subtract_univariate_observable:
                if classification:
                    # take model trained on non-intervened data
                    univariate_model_observable_do = deepcopy(univariate_model_observable)
                if classification:
                    bivariate_model_corrections_do.append(
                        lambda X: univariate_model_observable_do.predict_proba(X[:,0:1])[:,-1] - \
                        univariate_observable_correction
                    )
                else:
                    bivariate_model_corrections_do.append(
                        lambda X: univariate_model_observable_do.predict(X[:,0:1]) - \
                        univariate_observable_correction
                    )
            if cfg.data.plot_kwargs.subtract_univariate_setting:
                # fit model
                univariate_model_setting_do = create_model()
                univariate_model_setting_do.fit(
                    bivariate_train_sample_do[:,1:2],
                    bivariate_train_sample_do[:,-1],
                )
                if classification:
                    bivariate_model_corrections_do.append(
                        lambda X: univariate_model_setting_do.predict_proba(X[:,1:2])[:,-1]
                    )
                else:
                    bivariate_model_corrections_do.append(
                        lambda X: univariate_model_setting_do.predict(X[:,1:2])
                    )


            # Generalised addtivive model (GAM)
            if cfg.data.fit_kwargs.consider_gam:
                # always use regression here
                # to avoid link function
                gam = ExplainableBoostingRegressor()
                gam.fit(
                    bivariate_train_sample[:,:-1],
                    bivariate_train_sample[:,-1])
                def plotting_function_gam(X: np.ndarray) -> np.ndarray:
                    out = gam.eval_terms(X)
                    assert out.shape[1] == 3 # feature 0, 1 and 0&1
                    return out[:,-1]





            
            # plotting ...
            plotting_range = [
                np.quantile(bivariate_train_sample, 0.05, axis=0)[:-1],
                np.quantile(bivariate_train_sample, 0.95, axis=0)[:-1]
            ]

            if classification:
                plotting_function = lambda X: \
                    bivariate_model.predict_proba(X)[:,-1] - \
                    sum([correction(X) for correction in bivariate_model_corrections])
                plotting_function_do = lambda X: \
                    bivariate_model_do.predict_proba(X)[:,-1] - \
                    sum([correction(X) for correction in bivariate_model_corrections_do])
            else:
                plotting_function = lambda X: \
                    bivariate_model.predict(X) - \
                    sum([correction(X) for correction in bivariate_model_corrections])
                plotting_function_do = lambda X: \
                    bivariate_model_do.predict(X) - \
                    sum([correction(X) for correction in bivariate_model_corrections_do])


            def file(function_type: Literal['OBS', 'INT', 'GAM'],
                    path: str=results_path) -> str:
                if cfg.data.plot_kwargs.subtract_univariate_observable and\
                      cfg.data.plot_kwargs.subtract_univariate_setting:
                        object_name = 'IG'
                elif cfg.data.plot_kwargs.subtract_univariate_setting:
                    object_name = 'I'
                elif cfg.data.plot_kwargs.subtract_univariate_observable:
                    object_name = 'Ireversed'
                else:
                    object_name = 'E'
                    
                name = f'{cfg.data.name}_{object_name}_'\
                    f'{function_type}_{target}_{observable}_{setting}.png'
                return os.path.join(path, name)



            if not binary_setting and not binary_observable:
                Z, extent = heatmap_values(
                    plotting_function=plotting_function,
                    plotting_range=plotting_range,
                    resolution=resolution
                )

                Z_do, extent_do = heatmap_values(
                    plotting_function=plotting_function_do,
                    plotting_range=plotting_range,
                    resolution=resolution
                )
                if cfg.data.fit_kwargs.consider_gam:
                    Z_gam, extent_gam = heatmap_values(
                        plotting_function=plotting_function_gam,
                        plotting_range=plotting_range,
                        resolution=resolution
                    )
                    vmin = min(Z.min(), Z_do.min(), Z_gam.min())
                    vmax = max(Z.max(), Z_do.max(), Z_gam.max())
                else:
                    vmin = min(Z.min(), Z_do.min())
                    vmax = max(Z.max(), Z_do.max())

                
                # observational
                fig = plt.figure(1)
                ax = plt.gca()
                im = ax.imshow(
                    Z,
                    extent=extent,
                    origin="lower",
                    aspect="auto",
                    cmap='viridis'
                )
                im.set_clim(vmin, vmax)
                ax.set_xlabel(observable)
                ax.set_ylabel(setting)
                cbar = fig.colorbar(im, ax=ax, orientation='vertical')  
                plt.tight_layout()
                plt.savefig(file('OBS'))
                plt.close()

                # interventional
                fig = plt.figure(2)
                ax = plt.gca()
                im = ax.imshow(
                    Z_do,
                    extent=extent_do,
                    origin="lower",
                    aspect="auto",
                    cmap='viridis'
                )
                im.set_clim(vmin, vmax)
                ax.set_xlabel(observable)
                ax.set_ylabel(f'do({setting})')
                cbar = fig.colorbar(im, ax=ax, orientation='vertical')  
                plt.tight_layout()
                # cbar.set_label('IG or Interaction term')
                plt.savefig(file('INT'))
                plt.close()

                if cfg.data.fit_kwargs.consider_gam:
                    # GAM
                    fig = plt.figure(3)
                    ax = plt.gca()
                    im = ax.imshow(
                        Z_gam,
                        extent=extent_gam,
                        origin="lower",
                        aspect="auto",
                        cmap='viridis'
                    )
                    im.set_clim(vmin, vmax)
                    ax.set_xlabel(observable)
                    ax.set_ylabel(setting)
                    cbar = fig.colorbar(im, ax=ax, orientation='vertical')  
                    plt.tight_layout()
                    plt.savefig(file('GAM'))
                    plt.close()

                

            else:
                if binary_observable and binary_setting:
                    # don't produce plots for this
                    continue
                elif binary_observable:
                    binary_variable_position = 0
                    float_x_range = [lim[1] for lim in plotting_range]
                else:
                    binary_variable_position = 1
                    float_x_range = [lim[0] for lim in plotting_range]
                # observation
                x, (Z_0, Z_1) = binary_setting_evaluation(
                    plotting_function=plotting_function,
                    float_x_range=float_x_range,
                    binary_variable_position=binary_variable_position,
                    resolution=resolution,
                )

                # interventional 
                _, (Z_0_do, Z_1_do) = binary_setting_evaluation(
                    plotting_function=plotting_function_do,
                    float_x_range=float_x_range,
                    binary_variable_position=binary_variable_position,
                    resolution=resolution,
                )
                if cfg.data.fit_kwargs.consider_gam:
                    _, (Z_0_gam, Z_1_gam) = binary_setting_evaluation(
                        plotting_function=plotting_function_gam,
                        float_x_range=float_x_range,
                        binary_variable_position=binary_variable_position,
                        resolution=resolution,
                    )
                # create plots
                if binary_setting:
                    # observational
                    fig = plt.figure(1)
                    ax = plt.gca()
                    ax.plot(x, Z_0, color='k', label=f'{setting}=0')
                    ax.plot(x, Z_1, color='r', label=f'{setting}=1')
                    ax.set_xlabel(observable)
                    ax.set_ylabel('IG')
                    ax.legend()
                    plt.savefig(file('OBS'))
                    plt.close()

                    # interventional
                    fig = plt.figure(2)
                    ax = plt.gca()
                    ax.plot(x, Z_0_do, color='k', label=f'do({setting})=0')
                    ax.plot(x, Z_1_do, color='r', label=f'do({setting})=1')
                    ax.set_xlabel(observable)
                    ax.set_ylabel('IG')
                    ax.legend()
                    plt.savefig(file('INT'))
                    plt.close()

                    # GAM
                    if cfg.data.fit_kwargs.consider_gam:
                        fig = plt.figure(3)
                        ax = plt.gca()
                        ax.plot(x, Z_0_gam, color='k', label=f'{setting}=0')
                        ax.plot(x, Z_1_gam, color='r', label=f'{setting}=1')
                        ax.set_xlabel(observable)
                        ax.set_ylabel('IG')
                        ax.legend()
                        plt.savefig(file('GAM'))
                        plt.close()
                else:
                    # observational
                    fig = plt.figure(1)
                    ax = plt.gca()
                    ax.plot(x, Z_0, color='k', label=f'{observable}=0')
                    ax.plot(x, Z_1, color='r', label=f'{observable}=1')
                    ax.set_xlabel(setting)
                    ax.set_ylabel('IG')
                    ax.legend()
                    plt.savefig(file('OBS'))
                    plt.close()

                    # interventional
                    plt.figure(2)
                    ax = plt.gca()
                    ax.plot(x, Z_0_do, color='k', label=f'{observable}=0')
                    ax.plot(x, Z_1_do, color='r', label=f'{observable}=1')
                    ax.set_xlabel(f'do({setting})')
                    ax.set_ylabel('IG')
                    ax.legend()
                    ax.legend()
                    plt.savefig(file('INT'))
                    plt.close()

                    if cfg.data.fit_kwargs.consider_gam:
                        plt.figure(3)
                        ax = plt.gca()
                        ax.plot(x, Z_0_gam, color='k', label=f'{observable}=0')
                        ax.plot(x, Z_1_gam, color='r', label=f'{observable}=1')
                        ax.set_xlabel(setting)
                        ax.set_ylabel('IG')
                        ax.legend()
                        plt.savefig(file('GAM'))
                        plt.close()



            





if __name__ == "__main__":
    run_main()