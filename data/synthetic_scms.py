import numpy as np

from utils import sigmoid
from SCM.generic_scms import GenericSCM
from SCM.SCM_noise import (
    gaussian_noise,
    bernoulli_noise,
    gamma_noise,
    uniform_noise,
)



def diabetes_breakfast():
    """
    Describing the relation between G, C and Y
    """
    def f_Y(U):
        p=.15
        return (U < p).astype(int)
    noise_Y = uniform_noise(a=0.0, b=1.0)

    def f_C(U):
          return 60 + U
    noise_C = gaussian_noise(25)

    def f_G(Y,C,U):
         return 85 + 0.4 * C + 40 * Y + U
    noise_G = gaussian_noise(10)

    scm = GenericSCM(
        variables_in_topological_order=['Y','C','G'],
        relations=[
             ['Y',[],f_Y,noise_Y],
             ['C',[],f_C,noise_C],
             ['G',['Y','C'],f_G,noise_G],
        ]
    )

    return scm


def diabetes():
    """
    Describing the relation between BMI, H, G and diabetes
    """
    def f_B(U):
          return 25.0 + U
    noise_B = gaussian_noise(5)

    def f_Y(B, U):
        p = sigmoid(-2.0 + 0.1 * (B-25))
        return (U < p).astype(int)
    noise_Y = uniform_noise(a=0.0,b=1.0)

    def f_H(B,Y,U):
        return 5 + 10 * Y + 0.01 * B**2 + U
    noise_H = gaussian_noise(1.0)

    def f_G(B,Y,H,U):
         return 90 + 20 * Y + 30 * sigmoid(-0.5 * (H-5)) + B  + U
    noise_G = gaussian_noise(5)

    scm = GenericSCM(
         variables_in_topological_order=['B','Y','H','G'],
         relations=[
            ['B', [], f_B, noise_B],
            ['Y', ['B'], f_Y, noise_Y],
            ['H', ['B','Y'], f_H, noise_H],
            ['G',['B','Y','H'], f_G, noise_G]
         ])

    return scm