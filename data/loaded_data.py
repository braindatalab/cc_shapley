import os
from typing import Tuple, Optional, List

import numpy as np
import torch

from utils import (
    extract_data_from_csv,
    FeatureIndex,
    get_project_root,
    find_element_in_list,
    find_sublist_indices,
)
from core.types import TrainTestDataTuple, DataTuple

def sachs_interventional_data(
        remove_intervention: str,
        path='datasets/sachs',
        test_split=0.15,
        split_seed=0,
        variables_in_topological_order: Optional[List[str]]=[
            'PKC','PKA','P38','Jnk','Raf','Mek','Erk','Akt'
         ],
        data_file: str= 'sachs.interventional.txt',
        delimiter: str = ' ',
        subtract_ones: bool = True,
    ) -> Tuple[DataTuple,FeatureIndex]:
    """
    Data taken from https://www.pywhy.org/dodiscover/dev/auto_examples/plot_psifci_alg.html
    Alternative source (without binning): https://github.com/felixleopoldo/benchpress/tree/master/resources/data/mydatasets
    """

    path = os.path.join(get_project_root(), path)
    X, feature_names = extract_data_from_csv(
        file_path=os.path.join(path, data_file),
        delimiter=delimiter,
    )


    # remove specified intervention
    # column index of INT
    intervention_column = find_element_in_list('INT', feature_names)
    # column index for the specified intervention
    intervened_node = find_element_in_list(
        remove_intervention,
        feature_names,
    )
    # delete rows where INT == intervened_node
    X = X[X[:, intervention_column] != intervened_node]

    # convert to floats
    X = X.astype(np.float32)

    # return (subset of) variables in topological order
    if variables_in_topological_order is not None:
        indices_in_order = find_sublist_indices(
            superlist=feature_names,
            sublist=variables_in_topological_order,
        )
        X = X[:, indices_in_order]
        feature_names = variables_in_topological_order

    # subtract ones
    if subtract_ones:
        X = X - 1.0
    
    # split X, y into train and test
    n_samples = X.shape[0]
    n_test = int(n_samples * test_split)
    torch.manual_seed(split_seed)
    perm = torch.randperm(n_samples)
    test_indices = perm[:n_test]
    train_indices = perm[n_test:]
    X_train = X[train_indices]
    X_test = X[test_indices]
    train_test_data = (X_train, X_test)

    # create FeatureIndex
    feature_index = FeatureIndex(
        feature_names=feature_names,
    )

    return train_test_data, feature_index
