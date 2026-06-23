import numpy as np

from SCM.generic_scms import GenericSCM
from SCM.SCM_noise import gaussian_noise
import pytest

def f_A(U):
    return U

def f_B(A,U):
    return np.log(1+np.abs(A)) + U

def f_C(U):
    return U

def f_D(A,B,C,U):
    return np.sqrt(np.abs(B)) * (1+A-C)**2 * U**2


scm = GenericSCM(
    variables_in_topological_order=['A','B','C','D'],
    relations=[
        ['A',[],f_A, gaussian_noise(1)],
        ['B',['A',],f_B, gaussian_noise(1)],
        ['C',[],f_C, gaussian_noise(1)],
        ['D',['A','B','C'],f_D, gaussian_noise(1)],
    ]
)

scm_do_A=scm.do_marginal('A')
scm_do_B=scm.do_marginal('B')
scm_do_A_B=scm.do_marginal(['A','B'])

deterministic_do_values = [6.1, -7.2]
scm_do_A_constant=scm.do('A',deterministic_do_values[0])
scm_do_B_constant=scm.do('B',deterministic_do_values[1])
scm_do_A_B_constant=scm.do(
    ['B','A'],
    [deterministic_do_values[1],deterministic_do_values[0]]
)

def test_do_constant_action():
   # check single components
   assert np.allclose(scm_do_A_constant(5)[0,:], deterministic_do_values[0])
   assert np.allclose(scm_do_B_constant(5)[1,:], deterministic_do_values[1])

   # check A and B components
   # add sample axis
   determinstic_array = np.array(deterministic_do_values)[:,None]
   assert not np.allclose(scm_do_A_constant(5)[:2,:], determinstic_array)
   assert not np.allclose(scm_do_B_constant(5)[:2,:], determinstic_array)
   assert np.allclose(scm_do_A_B_constant(5)[:2,:], determinstic_array)


def test_C_independence():
    sample = scm(int(1e5))
    sample_do_A = scm_do_A(int(1e5))
    sample_do_B = scm_do_B(int(1e5))
    sample_do_A_B = scm_do_A_B(int(1e5))
    sample_do_A_constant = scm_do_A_constant(int(1e5))
    sample_do_B_constant = scm_do_B_constant(int(1e5))
    r = np.corrcoef(sample**2)
    r_do_A = np.corrcoef(sample_do_A**2)
    r_do_B = np.corrcoef(sample_do_B**2)
    r_do_A_B = np.corrcoef(sample_do_A_B**2)
    r_do_A_constant = np.corrcoef(sample_do_A_constant**2)
    r_do_B_constant = np.corrcoef(sample_do_B_constant**2)
    assert np.allclose(r[:2,2], np.zeros(2,), atol=1e-2)
    assert np.allclose(r_do_A[:2,2], np.zeros(2,), atol=1e-2)
    assert np.allclose(r_do_B[:2,2], np.zeros(2,), atol=1e-2)
    assert np.allclose(r_do_A_B[:2,2], np.zeros(2,), atol=1e-2)
    assert np.allclose(r_do_A_constant[:2,2], np.zeros(2,), atol=1e-2)
    assert np.allclose(r_do_B_constant[:2,2], np.zeros(2,), atol=1e-2)


def test_do_B_marginal_indepedence():
    sample = scm(int(1e5))
    r = np.corrcoef(sample**2)
    do_sample = scm_do_B(int(1e5))
    do_r = np.corrcoef(do_sample**2)
    assert not np.allclose(r[0,1], np.array([0.0]), atol=1e-2)
    assert np.allclose(do_r[0,1], np.array([0.0]), atol=1e-2)

def test_do_B_marginal_moments():
    sample = scm(int(1e5))
    do_sample = scm_do_B(int(1e5))
    # match moments for A and B
    assert np.allclose(
        np.mean(np.abs(sample), axis=1)[1],
        np.mean(np.abs(do_sample), axis=1)[1],
        atol=1e-2,
    )
    assert np.allclose(
        np.mean(np.abs(sample)**.5, axis=1)[1],
        np.mean(np.abs(do_sample)**.5, axis=1)[1],
        atol=1e-2,
    )
    assert np.allclose(
        np.mean(np.abs(sample)**2, axis=1)[1],
        np.mean(np.abs(do_sample)**2, axis=1)[1],
        atol=5e-2,
    )
    

def test_do_A_B_marginal_indepedence():
    sample = scm(int(1e5))
    r = np.corrcoef(sample**2)
    do_sample = scm_do_A_B(int(1e5))
    do_r = np.corrcoef(do_sample**2)
    assert not np.allclose(r[0,1], np.array([0.0]), atol=1e-2)
    assert np.allclose(do_r[0,1], np.array([0.0]), atol=1e-2)

def test_do_A_B_marginal_moments():
    sample = scm(int(1e5))
    do_sample = scm_do_A_B(int(1e5))
    # match moments for A and B
    assert np.allclose(
        np.mean(np.abs(sample), axis=1)[:2],
        np.mean(np.abs(do_sample), axis=1)[:2],
        atol=1e-2,
    )
    assert np.allclose(
        np.mean(np.abs(sample)**.5, axis=1)[:2],
        np.mean(np.abs(do_sample)**.5, axis=1)[:2],
        atol=1e-2,
    )
    assert np.allclose(
        np.mean(np.abs(sample)**2, axis=1)[:2],
        np.mean(np.abs(do_sample)**2, axis=1)[:2],
        atol=5e-2,
    )
