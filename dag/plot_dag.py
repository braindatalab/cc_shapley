from typing import Optional, List
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx

from dag.randomized_dag import random_adjacency_matrix

default_draw_kwargs = {
    'node_color': '#ffffff',
    'edgecolors': '#000000',
    'linewidths': 1,
    'node_size': 700,
    'arrowsize': 15,
}

def plot_dag(
        A: np.ndarray,
        labels: Optional[List[str]]=None,
        default_y_pos: int=0,
        draw_kwargs: dict = {},
    ) -> None:
    """
    Draw a directed acyclic graph (DAG) from an adjacency matrix.

    Args:
        A (np.ndarray): Adjacency matrix of the DAG.
        labels (List[str]): List of node labels.

    Returns:
        None
    """
    # transfer default draw kwargs
    for k, v in default_draw_kwargs.items():
        draw_kwargs.setdefault(k, v)
    G = nx.DiGraph(A.T)
    pos = nx.spring_layout(G)
    if labels is None:
        labels = [rf'$X_{i}$' if i != default_y_pos else 'Y' for i in range(len(A))]
    nx.draw(
        G,
        pos,
        with_labels=True,
        labels={i: labels[i] for i in range(len(labels))},
        **draw_kwargs,
    )
    plt.show()

def draw_random_dag(
        num_nodes: int,
        edge_prob: float=.5,
        seed: Optional[int] = None,
        permute: bool = True,
        labels: Optional[List[str]]=None,
        default_y_pos: int=0,
        draw_kwargs: dict = {},
    ) -> None:
    """
    Draw a random directed acyclic graph (DAG).

    Args:
        num_nodes (int): Number of nodes in the DAG.
        edge_prob (float): Probability of edge creation.
        seed (Optional[int]): Random seed for reproducibility.
        permute (bool): Whether to permute the nodes.
        labels (List[str]): List of node labels.

    Returns:
        None
    """

    A = random_adjacency_matrix(
        num_nodes=num_nodes,
        edge_prob=edge_prob,
        seed=seed,
        permute=permute,
    )
    plot_dag(
        A=A,
        labels=labels,
        default_y_pos=default_y_pos,
        draw_kwargs=draw_kwargs,
    )