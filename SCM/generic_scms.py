import inspect
from typing import List, Generator, Callable, Optional, Union, Dict
from copy import deepcopy

import numpy as np
import networkx as nx

from utils import FeatureIndex, nan_array
from SCM.SCM_noise import gaussian_noise, no_noise, SampleExtractor
from core.types import SCMNoiseSampler
from dag.plot_dag import default_draw_kwargs

def not_initialized_function(U: np.ndarray) -> np.ndarray:
    return nan_array(U.shape)

class GenericSCM():
    def __init__(self,
                 variables_in_topological_order: List[str],
                 relations: List[Union[List,Dict]] = [],
    ):
        self._variables = variables_in_topological_order
        self._labels = FeatureIndex(self._variables)
        
        # create graph for visualization
        self.G = nx.DiGraph() 
        self.G.add_nodes_from(self.variables)

        # insert dummy relations
        self.functions_dict = {
            f'{v}': {
                'function': not_initialized_function,
                'parents': [],
                'noise': no_noise(),
            }
            for v in self.variables
        }

        for relation in relations:
            if type(relation) is list:
                self.add_relation(*relation)
            else:
                assert type(relation) is dict
                self.add_relation(**relation)

    def __len__(self):
        return len(self.variables)

    @property
    def variables(self):
        return self._variables

    @property
    def labels(self):
        return self._labels


    def plot(self, draw_kwargs = {}):
        for k, v in default_draw_kwargs.items():
            draw_kwargs.setdefault(k, v)
        pos = nx.spring_layout(self.G)
        nx.draw(
            self.G,
            pos,
            with_labels=True,
            **draw_kwargs,
        )

    def add_relation(
        self,
        variable: str,
        parents: list[str],
        function: Callable[..., np.ndarray],
        noise: Optional[SCMNoiseSampler]=None):

        # sanity check of function, parents and noise
        function_arguments = list(inspect.signature(function).parameters)
        number_of_arguments = len(function_arguments)
        if noise is None:
            assert number_of_arguments == len(parents),\
                "Inconsistent relation between function, parents and noise"
        else:
            assert number_of_arguments == len(parents) + 1,\
                "Inconsistent relation between function, parents and noise"
        if number_of_arguments == 0:
            assert noise is not None, "Root nodes should take noise as an input"
        # check that all arguments match variables or noise U
        assert set(function_arguments) <= set(self.variables + ['U'])



        # add function 
        self.functions_dict[variable] = {
            'function': function,
            'parents': parents,
            'noise': noise,
        }

        # add Graph arrow
        for p in parents:
            self.G.add_edge(p,variable)
        assert nx.is_directed_acyclic_graph(self.G),\
            "generated graph is not acyclic"


        
    
    def __call__(
            self,
            num_samples: int = 1,
            as_dict: bool = False
        ) -> Union[np.ndarray, Dict]:
        # initialize
        values = {
            v: nan_array((num_samples,)) for v in self.variables
        }

        # run through DAG
        for v, function_triple in self.functions_dict.items():
            args = {p: values[p] for p in function_triple['parents']}
            if function_triple['noise'] is not None:
                args['U'] = function_triple['noise'](num_samples)
            values[v] = function_triple['function'](**args)
            assert values[v].shape == (num_samples,),\
                f"Incorrect shape {values[v].shape} of {values[v]} detected"

        if as_dict:
            return values
        else:
            return np.stack(
                [values[v] for v in self.variables],
                axis=0
            )

    def marginal(
        self,
        variables: Union[str, List[str]],
        num_samples: int = 1,
        as_dict: bool = False
    ) -> Union[Dict,np.ndarray]:
        if type(variables) is str:
            variables = [variables,]
        samples = self.__call__(
            num_samples=num_samples,
            as_dict = True,
        )
        sub_sample = {v: samples[v] for v in variables}
        if as_dict:
            return sub_sample
        else:
            return np.stack(
                [sub_sample[v] for v in variables],
                axis=0,
            )

        
    def do(
        self,
        variables: Union[str,List[str]],
        do_values: Union[
            float,List[float],Callable[[int],np.ndarray],SampleExtractor
        ]
    ) -> 'GenericSCM':
        
        # preparation
        if type(variables) is str:
            variables = [variables,]
        num_variables = len(variables)

        if not callable(do_values):
            if type(do_values) is not list:
                do_values = [do_values,]
            random_do_values = False
        else:
            random_do_values = True

        # create model with interventions
        intervened_model = GenericSCM(
            variables_in_topological_order=self.variables,
        )

        # add non-modified relations
        for v in self.variables:
            if v not in variables:
                intervened_model.add_relation(
                        variable=v,
                        function=deepcopy(self.functions_dict[v]['function']),
                        parents=deepcopy(self.functions_dict[v]['parents']),
                        noise=deepcopy(self.functions_dict[v]['noise']),
                )


        # add modified relations
        for i, v_i in enumerate(variables):
            if not random_do_values:
                noise_i = no_noise() 
                def make_f_i(constant_value):
                    def f_i(U):
                        assert type(do_values) is list
                        return constant_value + U
                    return f_i
                f_i = make_f_i(do_values[i])
            else:
                if type(do_values) is not SampleExtractor:
                    def create_noise_i(i: int):
                        def noise_i(num_samples):
                            assert callable(do_values)
                            noise_value = do_values(num_samples)
                            if noise_value.ndim > 1:
                                assert noise_value.shape == (num_variables,num_samples)
                                noise_value = noise_value[i,:]
                            else:
                                assert noise_value.shape == (num_samples,)
                            return noise_value
                        return noise_i
                    noise_i = create_noise_i(i)
                else:
                    # extract noise_i from sample extractor
                    def create_noise_i(i: int):
                        def noise_i(num_samples):
                            return do_values(
                                num_samples=num_samples,
                                index=i)
                        return noise_i
                    noise_i = create_noise_i(i)

                def f_i(U):
                    return U
            
            intervened_model.add_relation(
                variable = v_i,
                parents=[],
                function=f_i,
                noise=noise_i,
            )

            # modify graph

        return intervened_model

    def do_marginal(
        self,
        variables: Union[str,List[str]],
        iid_marginal: bool = False,
    ) -> 'GenericSCM':

        if type(variables) is str:
            variables = [variables,]

        num_variables = len(variables)

        if iid_marginal:
            def noise_sampler(num_samples: int = 1):
                sample_collection = []
                for variable in variables:
                    sample_collection.append(
                        self.marginal(
                            variables=variable,
                            num_samples=num_samples,
                        )
                    )
                sample_collection = np.concatenate(
                    sample_collection,
                    axis=0
                )
                assert sample_collection.shape == (num_variables, num_samples)

                return sample_collection
        else:
            def marginal_sampler(num_samples):
                return self.marginal(
                    variables=variables,
                    num_samples=num_samples,
                )
            noise_sampler = SampleExtractor(noise_array_sampler=marginal_sampler)



        return self.do(
            variables,
            do_values=noise_sampler,
        )