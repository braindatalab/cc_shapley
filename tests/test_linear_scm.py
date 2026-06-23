from typing import Union, Tuple
from contextlib import contextmanager

import numpy as np
import networkx as nx
import pytest

from SCM.linear_scms import LinearSCM, generate_random_linear_scm

@contextmanager
def numpy_seed(seed):
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        yield
    finally:
        np.random.set_state(state)

# setup for testing
def random_do_values(
        num_samples: Union[int, Tuple[int, int]],
        seed: int = 0):
    rng = np.random.default_rng(seed)
    if type(num_samples) is int:
        return rng.normal(0,1,size=(num_samples,))
    else:
        return rng.normal(0,1,size=num_samples)

scm = generate_random_linear_scm(
    num_variables=10,
    seed=0,
    edge_prob=0.8,
)

deterministic_do_values = [1.3, 4.7]
do_scm_1_int=scm.do(
    1,
    deterministic_do_values[0],
)
do_scm_1_str=scm.do(
    'X1',
    deterministic_do_values[0],
)
do_scm_1_random=scm.do(
    'X1',
    random_do_values,
)
do_scm_1_marginal=scm.do_marginal('X1')
do_scm_2_int=scm.do(
    [1, 6],
    deterministic_do_values,
)
do_scm_2_str=scm.do(
    ['X1', 'X6'],
    deterministic_do_values,
)
do_scm_2_random=scm.do(
    ['X1', 'X6'],
    random_do_values,
)
do_scm_2_marginal=scm.do_marginal(['X1','X6'])


@pytest.mark.parametrize("scm_model", [scm,
                                       do_scm_1_int,
                                       do_scm_1_str,
                                       do_scm_2_random,
                                       do_scm_2_marginal])
def test_scm_call(scm_model: LinearSCM):
    noise = scm_model.noise(num_samples=5)
    G = scm_model.G

    topo_order = list(nx.topological_sort(G))

    # Forward propagation
    x = np.zeros(noise.shape)
    for j in topo_order:
        parents = np.where(scm_model.A[j,:] != 0)[0]
        x[j] = np.dot(scm_model.A[j,parents], x[parents]) + noise[j]

    assert np.allclose(scm_model(noise=noise), x)


def test_do_effect():
    ## str vs int
    # single do operation
    assert np.allclose(do_scm_1_int.A, do_scm_1_str.A)
    # multiple do operations
    assert np.allclose(do_scm_2_int.A, do_scm_2_str.A)
    ## deterministic check
    # single deterministic do operation
    assert np.isclose(do_scm_1_str()[1].item(), deterministic_do_values[0])
    assert np.allclose(do_scm_1_str(5)[1,:], deterministic_do_values[0])
    # multiple deterministic do operations
    assert np.isclose(do_scm_2_str()[1].item(), deterministic_do_values[0])
    assert np.isclose(do_scm_2_str()[6].item(), deterministic_do_values[1])
    assert np.allclose(do_scm_2_str(5)[1,:], deterministic_do_values[0])
    assert np.allclose(do_scm_2_str(5)[6,:], deterministic_do_values[1])


    ## stochastic checks

    # single variable case
    # single sample
    single_inserted_value  = random_do_values(1)
    np.allclose(do_scm_1_random()[1], single_inserted_value)
    # multiple samples
    mulitple_inserted_values = random_do_values((1,5))
    assert do_scm_1_random(5).shape == (10,5)
    assert np.allclose(do_scm_1_random(5)[1,:], mulitple_inserted_values.flatten())

    # multiple variable case
    # single sample
    single_inserted_value  = random_do_values(2)
    np.allclose(do_scm_2_random()[1], single_inserted_value)
    # multiple samples
    mulitple_inserted_values = random_do_values((2,5))
    assert do_scm_2_random(5).shape == (10,5)
    assert np.allclose(do_scm_2_random(5)[[1,6],:], mulitple_inserted_values)


def test_do_marginal():

    num_samples = int(1e4)

    def compare_moments(marginal_samples, intervened_samples):
        assert np.allclose(
            np.mean(marginal_samples),
            np.mean(intervened_samples),
            atol=1e-2)

        assert np.allclose(
            np.std(marginal_samples),
            np.std(intervened_samples),
            atol=1e-2)

        assert np.allclose(
            np.mean(np.abs(marginal_samples)**1.5),
            np.mean(np.abs(intervened_samples)**1.5),
            atol=1e-2)

        assert np.allclose(
            np.mean((1+np.abs(marginal_samples))**1.5),
            np.mean((1+np.abs(intervened_samples))**1.5),
            atol=1e-2)

    marginal_samples = scm.marginal_sample('X1',num_samples)
    intervened_samples = do_scm_1_marginal(num_samples)[1]
    compare_moments(marginal_samples, intervened_samples)
    
    marginal_samples = scm.marginal_sample(['X6'],num_samples)
    intervened_samples = do_scm_2_marginal(num_samples)[6]
    compare_moments(marginal_samples, intervened_samples)