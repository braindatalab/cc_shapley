from typing import Callable, Optional, Union, Tuple, List

import numpy as np
from numpy.typing import NDArray
import networkx

from dag import randomized_dag
from dag.plot_dag import plot_dag


from core.types import SCMNoiseSampler
from utils import to_numpy, FeatureIndex
from SCM.SCM_noise import gaussian_noise

class LinearSCM():
    def __init__(self,
                 A: np.ndarray,
                 labels: FeatureIndex,
                 noise_sampler: SCMNoiseSampler=gaussian_noise(1.0),
                 ):
        self.A = A
        self.labels = labels
        assert self.A.shape[0] == self.A.shape[1],\
            "Adjacency matrix must be square"
        self.noise_sampler = noise_sampler
        self.G = networkx.DiGraph(self.A.T)
        self._check_acyclicity()

    def noise(self, num_samples: Optional[int]) -> np.ndarray:
        if num_samples is not None:
            return to_numpy(
                self.noise_sampler((self.num_variables, num_samples))
            )
        else:
            return to_numpy(self.noise_sampler(self.num_variables))


    @property
    def num_variables(self) -> int:
        return self.A.shape[0]

    def _check_acyclicity(self) -> bool:
        return networkx.is_directed_acyclic_graph(self.G)



    def __call__(
            self,
            num_samples: Optional[int]=None,
            noise: Optional[np.ndarray]=None,
        ) -> np.ndarray:
        if noise is None:
            noise = self.noise(num_samples=num_samples)
        I = np.eye(self.A.shape[1])
        return np.linalg.solve(I - self.A, noise)

    def _index_converter(
        self,
        indices: Union[int,str,list[int],list[str]],
    ) -> NDArray[np.int_]:
        if type(indices) is str:
            return np.array([self.labels(indices),])
        if type(indices) is int:
            return np.array([indices,])
        if type(indices) is list:
            if type(indices[0]) is str:
                return np.array([self.labels(str(name)) for name in indices])
            else:
                return np.array(indices)
        else:
            raise ValueError("Invalid indices type")

    def do(self,
            do_indices: Union[int,str,list[int],list[str]],
            do_values: Union[
                Union[float, List[float]],
                SCMNoiseSampler
            ]
        ) -> 'LinearSCM':
        # convert scalars, lists or feature names to np.ndarray for do_indices
        do_indices_array = self._index_converter(do_indices)
            
        num_do_variables = do_indices_array.size

        # modify adjacency matrix
        A_do = self.A.copy()
        A_do[do_indices_array, :] = 0.0

        # modify noise sampler using do_values
        def noise_sampler_do(num_samples: Union[int, Tuple[int, int]]) -> np.ndarray:
            # enforce number of variables to be fixed
            # to ensure do is acting on the right variables
            if isinstance(num_samples, int):
                single_sample = True
                assert num_samples == self.num_variables,\
                "Incoherent noise size in inherited model"
            elif isinstance(num_samples, tuple):
                single_sample = False
                assert num_samples[0] == self.num_variables,\
                "Incoherent noise size in inherited model"

            noise = to_numpy(self.noise_sampler(num_samples))
            
            # obtain do values
            # deterministic case
            random_do_values = False
            if type(do_values) is np.ndarray:
                do_values_sample = do_values
            elif type(do_values) is float or type(do_values) is int:
                do_values_sample = np.array([float(do_values),])
            elif type(do_values) is list:
                if not callable(do_values[0]):
                    do_values_sample = np.array(do_values)
            # stochastic case
            else:
                assert callable(do_values), \
                      'do_values must be a scalar, np.ndarray, list or a callable'
                random_do_values = True
                if single_sample:
                    # shape 
                    do_values_sample = to_numpy(do_values(num_do_variables))
                else:
                    # shape: 1 x num_samples[1]
                    do_values_sample = to_numpy(
                        do_values( (num_do_variables, num_samples[1]) )
                    )



            if single_sample:
                assert do_values_sample.shape == (num_do_variables,)
                noise[do_indices_array] = do_values_sample
            else:
                if not random_do_values:
                    # add sample axis to do_values_sample
                    assert do_values_sample.shape == (num_do_variables,),\
                        "Shape mismatch"
                    noise[do_indices_array, :] = do_values_sample[:, np.newaxis]
                else:
                    # axis already present
                    assert do_values_sample.shape == (num_do_variables,num_samples[1]),\
                        "Shape mismatch"
                    noise[do_indices_array, :] = do_values_sample
            return noise

        # return new SCM
        return LinearSCM(
            A=A_do,
            labels=self.labels,
            noise_sampler=noise_sampler_do,
        )

    def marginal_sample(self, indices: Union[int,str,list[int],list[str]],
                 num_samples: int) -> np.ndarray:
        indices_array = self._index_converter(indices)
        return self.__call__(num_samples=num_samples)[indices_array, :]


    def do_marginal(
            self,
            indices: Union[int,str,list[int],list[str]]
    ) -> 'LinearSCM':
        def random_do_values_via_marginal(
                num_samples: Union[int, Tuple[int, int]]
        ) -> np.ndarray:
            num_do_variables = self._index_converter(indices).size 
            # enforce number of variables to 
            # coincide with variables being intervened on
            if isinstance(num_samples, int):
                assert num_samples == num_do_variables,\
                "Incoherent size"
                return self.marginal_sample(
                    indices=indices,
                    num_samples=1,
                ).flatten()
            elif isinstance(num_samples, tuple):
                assert num_samples[0] == num_do_variables,\
                "Incoherent size"
                return self.marginal_sample(
                    indices=indices,
                    num_samples=num_samples[1],
                )
            else:
                raise ValueError("Invalid num_samples type")
        return self.do(
            do_indices=indices,
            do_values=random_do_values_via_marginal,
        )


    def plot(self, **kwargs):
        plot_dag(
            self.A,
            labels=self.labels.modified_names,
            draw_kwargs=kwargs
        )


def generate_random_linear_scm(
        num_variables: int,
        edge_prob: float=.5,
        seed: Optional[int]=None,
        noise_sampler: SCMNoiseSampler=gaussian_noise(0.1),
    ) -> LinearSCM:
    binary_A = randomized_dag.random_adjacency_matrix(
        num_nodes=num_variables,
        edge_prob=edge_prob,
        seed=seed,
        permute=True,
    )
    labels = FeatureIndex(
        feature_names= ['Y'] + [f'X{i}' for i in range(1, num_variables)],
        alternative_feature_names={
                     f'X{i}': rf'$X_{i}$' for i in range(1, num_variables)
        }
    )


    rng = np.random.default_rng(seed)
    A = binary_A.astype(float) * rng.normal(
        loc=0.0,
        scale=1.0,
        size=binary_A.shape)


    scm = LinearSCM(
        A=A,
        labels=labels,
        noise_sampler=noise_sampler,
    )
    return scm


scm = generate_random_linear_scm(10, edge_prob=0.9, seed=0)
do_scm=scm.do(['X1','X4'],[2,4])
do_scm()
scm.do_marginal('X1')(100)