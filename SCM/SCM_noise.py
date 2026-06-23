from copy import deepcopy
from typing import Optional, Callable, Union, Tuple
import numpy as np
from core.types import SCMNoiseSampler

def gaussian_noise(
        noise_scale: float=1.0,
        seed: Optional[int]=None,
    ) -> SCMNoiseSampler:
    """
    Generate Gaussian noise for each variable in the SCM.
    """
    rng = np.random.default_rng(seed)
    def sampler(num_variables: Union[int, Tuple[int, int]]) -> np.ndarray:
        noise = rng.normal(loc=0.0, scale=noise_scale, size=num_variables)
        return noise
    return sampler

def uniform_noise(
        a: float = 0.0,
        b: float = 1.0,
        seed: Optional[int]=None,
    ) -> SCMNoiseSampler:
    """
    Generate Gaussian noise for each variable in the SCM.
    """
    rng = np.random.default_rng(seed)
    def sampler(num_variables: Union[int, Tuple[int, int]]) -> np.ndarray:
        noise = (a + rng.random(size=num_variables) * (b-a))
        return noise
    return sampler

def laplace_noise(
        noise_scale: float=1.0,
        seed: Optional[int]=None,
    ) -> SCMNoiseSampler:
    """
    Generate Gaussian noise for each variable in the SCM.
    """
    rng = np.random.default_rng(seed)
    def sampler(num_variables: Union[int, Tuple[int, int]]) -> np.ndarray:
        noise = rng.laplace(loc=0.0, scale=noise_scale, size=num_variables)
        return noise
    return sampler

def bernoulli_noise(p: float=.5, seed: Optional[int]=None) -> SCMNoiseSampler:
    def sampler(num_variables: Union[int, Tuple[int, int]]):
        rng = np.random.default_rng(seed=seed)
        return rng.binomial(n=1,p=p, size=num_variables)
    return sampler
        
def gamma_noise(shape: float, scale: float, seed: Optional[int]=None) -> SCMNoiseSampler:
    def sampler(num_variables: Union[int, Tuple[int, int]]):
        rng = np.random.default_rng(seed=seed)
        return rng.gamma(
            shape=shape,
            scale=scale,
            size=num_variables,
        )
    return sampler

def no_noise() -> SCMNoiseSampler:
    """
    Generate zero noise for each variable in the SCM.
    """
    def sampler(num_variables: Union[int, Tuple[int, int]]) -> np.ndarray:
        return np.zeros(num_variables)
        
    return sampler


def gaussian_mixture(means, stds, weights=None):
    """
    Create a sampler for the mixture of two Gaussians.
    
    Parameters:
    - means: array-like, the means of the two Gaussian components.
    - stds: array-like, the standard deviations of the two Gaussian components.
    - weights: array-like, the mixing weights of the two components (default: equal weights).
    
    Returns:
    - sampler: a function that takes an integer or tuple (shape) and returns iid samples
    """
    if weights is None:
        weights = [0.5, 0.5]  # Default to equal weights if none are provided
    
    def sampler(size):
        # Draw component indices according to the weights
        components = np.random.choice(len(means), size=size, p=weights)
        # Allocate space for samples
        samples = np.empty(size, dtype=np.float32)
        
        # Draw samples for each component
        for i, (mean, std) in enumerate(zip(means, stds)):
            component_mask = components == i  # Mask for current component
            num_samples = np.sum(component_mask)
            samples[component_mask] = np.random.normal(loc=mean, scale=std, size=num_samples)
        
        return samples

    return sampler

class SampleExtractor:
    """
    Creates a joint noise sampler that generates noise for all variables in the
    SCM at once, ensuring that each sample is only used once before creating a
    new sample array.
    """
    def __init__(self,
                 noise_array_sampler: Callable[[int], np.ndarray],
                 features_as_rows: bool = True) -> None:
        self.noise_array_sampler = noise_array_sampler
        self.sample_array = None
        self.features_as_rows = features_as_rows

    def __call__(self, num_samples: int, index: int) -> np.ndarray:
        """Read out the noise sample for the given index. If the sample array
        has not been generated yet, create it first."""
        if self.sample_array is None:
            self._create_sample_array(num_samples)
        else:
            assert self.sample_array.shape[1] == num_samples,\
                "Number of samples does not match the shape of the sample array."
        return self._read_out_sample_array(index)

    @property
    def number_of_features(self) -> int:
        if self.sample_array is None:
            raise ValueError("Generate a fresh sample array first")
        return self.sample_array.shape[0]

    def _create_sample_array(self, num_samples: int) -> None:
        assert self.sample_array is None, "Sample array already exists. Cannot create a new one without resetting."
        self.sample_array = self.noise_array_sampler(num_samples)
        if not self.features_as_rows:
            self.sample_array = self.sample_array.T
        if not np.issubdtype(self.sample_array.dtype, np.floating):
            self.array_type = self.sample_array.dtype
            self.sample_array = self.sample_array.astype(np.float32)
        else:
            self.array_type = None



    def _read_out_sample_array(self, index: int) -> np.ndarray:
        if self.sample_array is None:
            raise ValueError("Sample array has not been generated yet.")
        return_value = deepcopy(self.sample_array[index, :])
        # check if the row contains nans
        if np.isnan(return_value).any():
            raise ValueError(f"Sample already read out for index {index}.")
        # cast back to original type if necessary
        if self.array_type is not None:
            return_value = return_value.astype(self.array_type)
        # overwrite row with nans
        self.sample_array[index, :] = np.nan
        # if only nans left, delete sample
        if np.isnan(self.sample_array).all():
            self.sample_array = None
        return return_value
