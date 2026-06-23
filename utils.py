from pathlib import Path
from typing import Tuple, Optional, List, Any, Iterable
import inspect
import random
import bisect

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from hydra.utils import get_original_cwd

from core.types import ArrayLike, FeatureNames

def zero_if_constant_first_argument(scalar_output: bool=True):
    """
    Returns a decorator that returns a zero scalar (`np.ndarray` or `torch.Tensor`)
    if the first argument (expected to be`np.ndarray` or `torch.Tensor`) has
    zero standard deviation, otherwise calls the function normally.
    """
    def decorator(func):
        sig = inspect.signature(func)
        first_param_name = next(iter(sig.parameters))  # get the first parameter name

        def wrapper(*args, **kwargs):
            # Bind args and kwargs to the function’s signature to get full mapping
            bound = sig.bind_partial(*args, **kwargs)
            first_arg = bound.arguments.get(first_param_name, None)

            assert type(first_arg) in [np.ndarray, torch.Tensor], \
                "First argument must be np.ndarray or torch.Tensor"

            if first_arg.std().item() == 0.0:
                if not scalar_output:
                    return first_arg * 0.0
                else:
                    return 0.0
            else:
                return func(*args, **kwargs)

        return wrapper
    return decorator



@zero_if_constant_first_argument(scalar_output=False)
def standardize(x: ArrayLike) -> ArrayLike:
    """Standardize a tensor or numpy array to have mean 0 and std 1."""
    return (x - x.mean()) / x.std()

def standardize_columns(x: ArrayLike):
    """ Standardize a 2D tensor or numpy array along the second dimension.
    """
    assert len(x.shape) == 2, "2D object expected"
    stds = x.std(0, keepdims=True)

    # dummy value for constant variables
    stds[stds == 0] = 1.0

    return (x-x.mean(0, keepdims=True)) / stds


def to_tensor(x: ArrayLike, device: Optional[torch.device]=None) -> torch.Tensor:
    """Convert a numpy array to a torch tensor."""
    if type(x) is np.ndarray:
        x = torch.from_numpy(x)
    else:
        assert type(x) is torch.Tensor, \
              """Type must be either numpy.ndarray or torch.Tensor"""
    if device is not None:
        x = x.to(device)
    return x

def to_numpy(x: ArrayLike) -> np.ndarray:
    """Convert a torch tensor to a numpy array."""
    if type(x) is torch.Tensor:
        return x.cpu().numpy()
    else:
        assert type(x) is np.ndarray, \
              """Type must be either numpy.ndarray or torch.Tensor"""
        return x

def pearson_correlation(x: ArrayLike, y: ArrayLike) -> float:
    """Compute the Pearson correlation coefficient between two variables."""
    x, y = to_numpy(x), to_numpy(y)
    if x.ndim != 1 or y.ndim != 1:
        raise ValueError("Inputs must be one-dimensional arrays")
    if len(x) != len(y):
        raise ValueError("Inputs must have the same length")
    if x.std() == 0 or y.std() == 0:
        return 0.0
    else:
       return np.corrcoef(x, y)[0, 1].item()



def sampler_abs_normal(n_samples: int, intercept: float=1.0) -> torch.Tensor:
    """Sample from the distribution of the suppressor variable."""
    return intercept + torch.abs(torch.randn((n_samples,)))

def sampler_mixture_uniform(n_samples: int,
                              bounds: List=[-2.0,-1.0,1.0,2.0],
                              mix_p:float=0.5) -> torch.Tensor:
    
    mix_indicator = torch.rand(n_samples) < mix_p

    # Sample from both distributions
    low1, high1, low2, high2 = bounds
    samples1 = torch.empty(n_samples).uniform_(low1, high1)
    samples2 = torch.empty(n_samples).uniform_(low2, high2)

    # Mix according to the indicator
    samples = torch.where(mix_indicator, samples1, samples2)

    return samples



def load_csv_as_tensors(csv_path: str,
                        target_column: str,
                        delimiter:str=','):
    """
    Load a CSV file, select one column as target, and output:
      - covariates as torch.tensor (X)
      - target as torch.tensor (y)
      - list of covariate column names
    """
    # Load the CSV
    df = pd.read_csv(csv_path, delimiter=delimiter)

    # Ensure the target column exists
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in CSV.")

    # Separate features and target
    y = df[target_column]
    X = df.drop(columns=[target_column])

    # Convert to tensors
    X_tensor = torch.tensor(X.values, dtype=torch.float32)
    y_tensor = torch.tensor(y.values, dtype=torch.float32)

    # Get list of covariate names
    feature_names = list(X.columns)

    return X_tensor, y_tensor, feature_names

class FeatureIndex():
    """ Simple class to map feature names to their indices and vice versa. """
    def __init__(self,
                 feature_names: FeatureNames,
                 alternative_feature_names: Optional[dict]=None):
        self.feature_names = feature_names
        self._name_to_index = {name: idx for idx, name in enumerate(feature_names)}
        if alternative_feature_names:
            self._alternative_feature_names = alternative_feature_names
        else:
            self._alternative_feature_names = {}


    @property
    def names(self) -> FeatureNames:
        return self.feature_names

    def __repr__(self) -> str:
        return f"FeatureIndex({self.feature_names})"

    def __str__(self) -> str:
        return f"FeatureIndex({self.feature_names})"

    def add_alternative_feature_names(self, alternative_feature_names):
        self._alternative_feature_names |= alternative_feature_names

    @property
    def modified_names(self) -> FeatureNames:
        modified_names = []
        for name in self.feature_names:
            if name in self._alternative_feature_names:
                modified_names.append(self._alternative_feature_names[name])
            else:
                modified_names.append(name)
        return modified_names

    @property
    def name_to_idx(self) -> dict:
        return self._name_to_index

    @property
    def idx_to_name(self) -> dict:
        return {i: self.name(index=i) for i in range(len(self.feature_names))}

    @property
    def idx_to_modified_name(self) -> dict:
        modified_names = self.modified_names
        return {i: name for i, name in enumerate(modified_names)}

    @property
    def _modified_name_to_idx(self) -> dict:
        return {name: idx for idx, name in enumerate(self.modified_names)}

    def modify(self, feature_name: str) -> str:
        return self.modified_names[self.name_to_idx[feature_name]]


    def __call__(self, feature_name: str) -> int:
        return self._name_to_index[feature_name]


    def __getitem__(self, i: int) -> str:
        return self.idx_to_name[i]

    def __len__(self) -> int:
        return len(self.feature_names)


    def name(self, index: int) -> str:
        return self.feature_names[index]

    def __iter__(self) -> Iterable:
        for idx, mod_name in self.idx_to_modified_name.items():
            yield idx, mod_name



def find_element_in_list(element: Any, lst: list, negative_outcome=None):
    index = next(
                 (i for i, x in enumerate(lst) if x == element),
                 negative_outcome
            )
    return index


def replace_spaces(text: str, replacement: str='-') -> str:
    """Replace all spaces in the input string with underscores."""
    return text.replace(" ", replacement)


    from pathlib import Path

def get_project_root() -> str:
    """Return the original working directory if Hydra is initialized, else the
    current working directory."""
    try:
        return get_original_cwd()
    except ValueError:
        return str(Path.cwd())

def sort_tuple(ind1: int, ind2: int) -> Tuple[int,int]:
    """Return the inputs sorted in ascending order."""
    if ind1 <= ind2:
        return ind1, ind2
    else:
        return ind2, ind1


def one_hot(
    x: ArrayLike,
    n_classes: int=2,
) -> torch.Tensor:
    """One-hot encode a tensor of integer class labels."""
    x_type = type(x)
    x = to_tensor(x) 
    one_hot = torch.zeros((x.size(0), n_classes), device=x.device)
    one_hot.scatter_(1, x.unsqueeze(1), 1)
    if x_type is np.ndarray:
        return to_numpy(one_hot)
    else:
        return one_hot

def regression_coefficients_ols(
        regressors: list[ArrayLike],
        target: ArrayLike,
        add_intercept: bool = True,
    ) -> List[float]:
    # convert to numpy arrays
    regressors = [to_numpy(r) for r in regressors]
    target = to_numpy(target)

    # check whether all arrays in regressors are 1D
    if not all(np.ndim(x) == 1 for x in regressors):
        raise ValueError("All regressors must be 1D arrays.")
    # check whether target is 1D
    if np.ndim(target) != 1:
        raise ValueError("Target must be a 1D array.")  

    # create design matrix
    X = np.column_stack([x for x in regressors])

    if add_intercept:
        X = np.column_stack([np.ones(X.shape[0]), X])
    
    model_coefficients = np.linalg.lstsq(X, target, rcond=None)[0]

    return model_coefficients.tolist()

def nan_array(shape: Tuple) -> np.ndarray:
    empty = np.empty(shape)
    empty[:] = np.nan
    return empty

def heatmap_values(
    plotting_function,
    plotting_range,
    resolution=200,
) -> Tuple[np.ndarray, list[float]]:
    """
    """

    # Unpack ranges
    (x1_min, x2_min), (x1_max, x2_max) = plotting_range

    # Create grid
    x1 = np.linspace(x1_min, x1_max, resolution)
    x2 = np.linspace(x2_min, x2_max, resolution)
    X1, X2 = np.meshgrid(x1, x2)

    # Stack grid points into (n, 2)
    grid_points = np.column_stack([X1.ravel(), X2.ravel()])

    # Evaluate function
    Z = plotting_function(grid_points)
    Z = Z.reshape(resolution, resolution)

    # extent for plotting Z
    extent=[x1_min, x1_max, x2_min, x2_max]

    return Z, extent

def binary_setting_evaluation(
    plotting_function,
    float_x_range: Tuple[float,float],
    binary_variable_position: int=1,
    resolution=200,
) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """
    """

    # Unpack range
    float_x_min, float_x_max = float_x_range

    # create values for evaluation
    float_x = np.linspace(float_x_min, float_x_max, resolution)
    binary_x_0 = np.zeros(float_x.shape)
    binary_x_1 = np.ones(float_x.shape)
    
    if binary_variable_position == 0:
        x_0 = np.stack((binary_x_0, float_x), axis=1)
        x_1 = np.stack((binary_x_1, float_x), axis=1)
    else:
        assert binary_variable_position == 1
        x_0 = np.stack((float_x, binary_x_0), axis=1)
        x_1 = np.stack((float_x, binary_x_1), axis=1)



    # evaluate
    Z_0 = plotting_function(x_0)
    Z_1 = plotting_function(x_1)

    return float_x, (Z_0,Z_1)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0/(1.0+np.exp(-x))

def normalize(x: np.ndarray, axis: int=0, eps=1e-10) -> np.ndarray:
    return (x-np.mean(x, axis=axis)) / (np.std(x, axis=axis) + eps)

def remove_from_tuple(x: tuple, el: Any):
    return tuple(x_i for x_i in x if x_i != el)
    
def list_is_strictly_increasing(lst: List):
        for i in range(1, len(lst)):
            if lst[i] <= lst[i - 1]:
                return False
        return True


def find_sublist_indices(superlist, sublist):
    result = []
    for el in sublist:
        if el not in superlist:
            raise ValueError(f"Element {el} from sublist not found in superlist.")
        result.append(find_element_in_list(el, superlist))
    return result
    

def sub_array(
        X: ArrayLike,
        feature_names: FeatureIndex,
        sub_features: List[str]) -> np.ndarray:
    """ Return a sub-array of X containing only the columns
    corresponding to sub_features.
    """
    sub_feature_indices = [feature_names(f) for f in sub_features]
    return X[:, sub_feature_indices]
    

def extract_data_from_csv(
        file_path,
        delimiter: str = ',',
    ) -> Tuple[np.ndarray, List[str]]:
    # Read the CSV file
    df = pd.read_csv(file_path, delimiter=delimiter)
    
    # Extract the feature names (header)
    feature_names = df.columns.tolist()
    
    # Extract the values (data rows)
    X = df.values
    
    return X, feature_names



def sample_from_probs(probs, U):
    """
    Sample class indices using provided uniform random variables.

    Args:
        probs: numpy array of shape (N, C), rows sum to 1
        U: numpy array of shape (N,), values in [0, 1)

    Returns:
        samples: numpy array of shape (N,), sampled class indices in [0, C-1]
    """
    # sanity checks
    assert U.ndim == 1, "U must be a 1D array"
    assert probs.shape[0] == U.shape[0], "Number of samples in U must match number of rows in probs"
    if probs.ndim == 1:
        # convert binary probs to multiclass format
        probs = np.stack([1-probs, probs], axis=1)
    assert np.allclose(probs.sum(axis=1), 1.0), "Rows of probs must sum to 1"
    
    # Compute cumulative distribution along classes
    cdf = np.cumsum(probs, axis=1)

    # For numerical stability, ensure last entry is exactly 1
    cdf[:, -1] = 1.0

    # Find first index where CDF >= U
    samples = (U[:, None] <= cdf).argmax(axis=1)

    return samples

def random_guess_accuracy_empirical(labels, N=None):
    """
    Expected accuracy of random guessing using empirical class frequencies.

    Args:
        labels: array-like of ints in {0,...,N}
        N: optional, max label. If None, inferred from data.

    Returns:
        expected accuracy
    """
    labels = np.asarray(labels)


    counts = np.bincount(labels, minlength=N+1)
    probs = counts / counts.sum()

    return float(np.sum(probs ** 2))

def freq(x: np.ndarray) -> np.ndarray:
    """ Compute the frequency of each unique value in a 1D numpy array. """
    x = x.squeeze()
    assert x.ndim == 1, "1D array expected"
    return np.bincount(x.astype(int))/len(x)

def int_expectation(probs: np.ndarray, axis: int=-1) -> np.ndarray:
    """ Compute the expectation of a distribution over integers. """
    n_classes = probs.shape[axis]
    values = np.arange(n_classes)

    # Create a shape like (1, 1, ..., n_classes, ..., 1)
    shape = [1] * probs.ndim
    shape[axis] = n_classes
    values = values.reshape(shape)

    return np.sum(probs * values, axis=axis)

def bin_2d_array(x: np.ndarray, n_bins: int) -> np.ndarray:
    """ Bin the columns of a 2D array"""
    x_binned = np.empty_like(x, dtype=int)
    for i in range(x.shape[1]):
        edges = np.linspace(np.min(x[:,i]), np.max(x[:,i]), n_bins+1)
        x_binned[:,i] = np.digitize(x[:,i], edges) - 1
    return x_binned