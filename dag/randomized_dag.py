from typing import Optional

import numpy as np

def random_adjacency_matrix(
        num_nodes: int,
        edge_prob: float=.5,
        seed: Optional[int] = None,
        permute: bool = True,
    ) -> np.ndarray:
    """
    Draws a random adjacency matrix for a DAG using the Erdos-Renyi model.
    """
    rng = np.random.default_rng(seed) 
    
    # Generate a random adjacency matrix
    adj_matrix = rng.random((num_nodes, num_nodes)) < edge_prob
    adj_matrix = np.triu(adj_matrix, k=1)  # Keep upper triangular to avoid cycles
    adj_matrix = adj_matrix.astype(int)

    if permute:
        perm = rng.permutation(num_nodes)
        adj_matrix = adj_matrix[perm][:, perm]
    
    return adj_matrix