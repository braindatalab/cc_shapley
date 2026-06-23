from copy import deepcopy

import numpy as np

from utils import (sub_array,
                   list_is_strictly_increasing,
                   find_sublist_indices,
                   freq,
                   sample_from_probs,
)
from data.loaded_data import sachs_interventional_data
from SCM.generic_scms import GenericSCM
from SCM.SCM_noise import  uniform_noise
from models.learn_scm_link_functions import learn_xgb


def sachs_interventional() -> GenericSCM:
    """
    SCM structure taken from Sachs et al. 2005
    Functions and noise distributions are illustrative
    """
    print('Fit Sachs (interventional) SCM link functions using XGBoost...')
    # no test data needed below
    # use test data also for training

    # obtain feature nams
    _, feature_names = sachs_interventional_data('Erk')

    # routine for extracting data for link training
    def train_pair(feature, parents):
        # take data on which feature was NOT intervened on
        (X_train, X_test), _ = sachs_interventional_data(feature)
        # merge X_train and X_test
        X = np.concatenate((X_train, X_test), axis=0)
        # use feature parents (if any) as input and feature as output
        if parents is not None:
            input = sub_array(X, feature_names, sub_features=parents)
        else:
            input = None
        output = sub_array(X, feature_names, sub_features=[feature]).squeeze()

        return input, output




    # PKC
    _, PKC_output = train_pair('PKC', parents=None)
    PKC_probs = freq(PKC_output)
    def f_PKC(U):
        N = U.shape[0]
        return sample_from_probs(
            np.tile(PKC_probs, (N,1)),
            U
        )
    noise_PKC = uniform_noise(0,1)

    # PKA
    parents_PKA = ['PKC']
    input_PKA, output_PKA = train_pair('PKA', parents=parents_PKA)
    predict_fn_PKA = learn_xgb(
        X_train=input_PKA,
        y_train=output_PKA,
        classification=True,
    )
    def f_PKA(PKC, U):
        return sample_from_probs(predict_fn_PKA(PKC), U)
    noise_PKA = uniform_noise(0,1)

    # P38
    parents_P38 = ['PKC','PKA']
    input_P38, output_P38 = train_pair('P38', parents=parents_P38)
    predict_fn_P38 = learn_xgb(
        X_train=input_P38,
        y_train=output_P38,
        classification=True,
    )
    def f_P38(PKC, PKA, U):
        assert list_is_strictly_increasing(
             find_sublist_indices(feature_names.feature_names,
                                  ['PKC', 'PKA'])
        ), "Input features are not in the topological order"
        X = np.column_stack((PKC, PKA))
        return sample_from_probs(predict_fn_P38(X), U)
    noise_P38 = uniform_noise(0,1)

    # Jnk
    parents_Jnk = ['PKC','PKA']
    input_Jnk, output_Jnk = train_pair('Jnk', parents=parents_Jnk)
    predict_fn_Jnk = learn_xgb(
        X_train=input_Jnk,
        y_train=output_Jnk,
        classification=True,
    )
    def f_Jnk(PKC, PKA, U):
        assert list_is_strictly_increasing(
             find_sublist_indices(feature_names.feature_names,
                                  ['PKC', 'PKA'])
        ), "Input features are not in the topological order"
        X = np.column_stack((PKC, PKA))
        return sample_from_probs(predict_fn_Jnk(X), U)
    noise_Jnk = uniform_noise(0,1)
    

    # Raf
    parents_Raf = ['PKC','PKA']
    input_Raf, output_Raf = train_pair('Raf', parents=parents_Raf)
    predict_fn_Raf = learn_xgb(
        X_train=input_Raf,
        y_train=output_Raf,
        classification=True,
    )
    def f_Raf(PKC, PKA, U):
        assert list_is_strictly_increasing(
             find_sublist_indices(feature_names.feature_names,
                                  ['PKC', 'PKA'])
        ), "Input features are not in the topological order"
        X = np.column_stack((PKC, PKA))
        return sample_from_probs(predict_fn_Raf(X), U)
    noise_Raf = uniform_noise(0,1)

    
    
    # Mek
    parents_Mek = ['PKC','PKA','Raf']
    input_Mek, output_Mek = train_pair('Mek', parents=parents_Mek)
    predict_fn_Mek = learn_xgb(
        X_train=input_Mek,
        y_train=output_Mek,
        classification=True,
    )
    def f_Mek(PKC, PKA, Raf, U):
        assert list_is_strictly_increasing(
             find_sublist_indices(feature_names.feature_names,
                                  ['PKC', 'PKA', 'Raf'])
        ), "Input features are not in the topological order"
        X = np.column_stack((PKC, PKA, Raf))
        return sample_from_probs(predict_fn_Mek(X), U)
    noise_Mek = uniform_noise(0,1)

    # Erk
    parents_Erk = ['PKA','Mek']
    input_Erk, output_Erk = train_pair('Erk', parents=parents_Erk)
    predict_fn_Erk = learn_xgb(
        X_train=input_Erk,
        y_train=output_Erk,
        classification=True,
    )
    def f_Erk(PKA, Mek, U):
        assert list_is_strictly_increasing(
             find_sublist_indices(feature_names.feature_names,
                                  ['PKA', 'Mek'])
        ), "Input features are not in the topological order"
        X = np.column_stack((PKA, Mek))
        return sample_from_probs(predict_fn_Erk(X), U)
    noise_Erk = uniform_noise(0,1)

    # Akt
    parents_Akt = ['PKA','Erk']
    input_Akt, output_Akt = train_pair('Akt', parents=parents_Akt)
    predict_fn_Akt = learn_xgb(
        X_train=input_Akt,
        y_train=output_Akt,
        classification=True,
    )
    def f_Akt(PKA, Erk, U):
        assert list_is_strictly_increasing(
             find_sublist_indices(feature_names.feature_names,
                                  ['PKA', 'Erk'])
        ), "Input features are not in the topological order"
        X = np.column_stack((PKA, Erk))
        return sample_from_probs(predict_fn_Akt(X), U)
    noise_Akt = uniform_noise(0,1)
    print('Done!')

    scm = GenericSCM(
         variables_in_topological_order=[
            'PKC','PKA','P38','Jnk','Raf','Mek','Erk','Akt'
         ],
         relations=[
            ['PKC', [], f_PKC, noise_PKC],
            ['PKA', ['PKC'], f_PKA, noise_PKA],
            ['P38', ['PKC','PKA'], f_P38, noise_P38],
            ['Jnk', ['PKC','PKA'], f_Jnk, noise_Jnk],
            ['Raf', ['PKC','PKA'], f_Raf, noise_Raf],
            ['Mek', ['PKC','PKA','Raf'], f_Mek, noise_Mek],
            ['Erk', ['PKA','Mek'], f_Erk, noise_Erk],
            ['Akt', ['PKA','Erk'], f_Akt, noise_Akt],
         ])

    return scm


# modified sachs SCMs
def sachs_interventional_without_PKA_Jnk() -> GenericSCM:
    scm = sachs_interventional()
    modified_scm = deepcopy(scm)
    def modified_f_Jnk(PKC, PKA, U):
        old_f_Jnk = scm.functions_dict['Jnk']['function']
        PKA_modified = np.ones_like(PKA) 
        return old_f_Jnk(PKC, PKA_modified, U)

    modified_scm.add_relation(
        variable='Jnk',
        function=modified_f_Jnk,
        parents=scm.functions_dict['Jnk']['parents'],
        noise=scm.functions_dict['Jnk']['noise'],
    )
    return modified_scm



def sachs_interventional_without_PKA_Mek() -> GenericSCM:
    scm = sachs_interventional()
    modified_scm = deepcopy(scm)
    def modified_f_Mek(PKC, PKA, Raf, U):
        old_f_Mek = scm.functions_dict['Mek']['function']
        PKA_modified = np.ones_like(PKA) 
        return old_f_Mek(PKC, PKA_modified, Raf, U)

    modified_scm.add_relation(
        variable='Mek',
        function=modified_f_Mek,
        parents=scm.functions_dict['Mek']['parents'],
        noise=scm.functions_dict['Mek']['noise'],
    )
    return modified_scm


def sachs_interventional_without_Mek_Erk() -> GenericSCM:
    scm = sachs_interventional()
    modified_scm = deepcopy(scm)
    def modified_f_Erk(PKA, Mek, U):
        old_f_Erk = scm.functions_dict['Erk']['function']
        Mek_modified = np.ones_like(Mek) 
        return old_f_Erk(PKA, Mek_modified, U)

    modified_scm.add_relation(
        variable='Erk',
        function=modified_f_Erk,
        parents=scm.functions_dict['Erk']['parents'],
        noise=scm.functions_dict['Erk']['noise'],
    )
    return modified_scm

def sachs_interventional_without_PKA_P38() -> GenericSCM:
    scm = sachs_interventional()
    modified_scm = deepcopy(scm)
    def modified_f_P38(PKC, PKA, U):
        old_f_P38 = scm.functions_dict['P38']['function']
        PKA_modified = np.ones_like(PKA) 
        return old_f_P38(PKC, PKA_modified, U)

    modified_scm.add_relation(
        variable='P38',
        function=modified_f_P38,
        parents=scm.functions_dict['P38']['parents'],
        noise=scm.functions_dict['P38']['noise'],
    )
    return modified_scm

def sachs_interventional_without_PKC_P38() -> GenericSCM:
    scm = sachs_interventional()
    modified_scm = deepcopy(scm)
    def modified_f_P38(PKC, PKA, U):
        old_f_P38 = scm.functions_dict['P38']['function']
        PKC_modified = np.ones_like(PKC) 
        return old_f_P38(PKC_modified, PKA, U)

    modified_scm.add_relation(
        variable='P38',
        function=modified_f_P38,
        parents=scm.functions_dict['P38']['parents'],
        noise=scm.functions_dict['P38']['noise'],
    )
    return modified_scm

def sachs_interventional_without_PKC_Jnk() -> GenericSCM:
    scm = sachs_interventional()
    modified_scm = deepcopy(scm)
    def modified_f_Jnk(PKC, PKA, U):
        old_f_Jnk = scm.functions_dict['Jnk']['function']
        PKC_modified = np.ones_like(PKC) 
        return old_f_Jnk(PKC_modified, PKA, U)

    modified_scm.add_relation(
        variable='Jnk',
        function=modified_f_Jnk,
        parents=scm.functions_dict['Jnk']['parents'],
        noise=scm.functions_dict['Jnk']['noise'],
    )
    return modified_scm

def sachs_interventional_without_PKC_Raf() -> GenericSCM:
    scm = sachs_interventional()
    modified_scm = deepcopy(scm)
    def modified_f_Raf(PKC, PKA, U):
        old_f_Raf = scm.functions_dict['Raf']['function']
        PKC_modified = np.ones_like(PKC) 
        return old_f_Raf(PKC_modified, PKA, U)

    modified_scm.add_relation(
        variable='Raf',
        function=modified_f_Raf,
        parents=scm.functions_dict['Raf']['parents'],
        noise=scm.functions_dict['Raf']['noise'],
    )
    return modified_scm