from typing import Union, Callable, Tuple, List, Literal
import torch
import numpy as np

ArrayLike = Union[torch.Tensor, np.ndarray]

DataTuple = Tuple[ArrayLike, ArrayLike]
TrainTestDataTuple = Tuple[DataTuple,DataTuple]
FeatureNames = List[str]

ProblemType = Literal['regression', 'classification'],
SCMNoiseSampler = Callable[[Union[int,Tuple[int,int]]], ArrayLike]

