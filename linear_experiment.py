
import os
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
import matplotlib
import lingam

from utils import regression_coefficients_ols, pearson_correlation
from SCM.SCM_noise import gaussian_noise, laplace_noise
from SCM.linear_scms import generate_random_linear_scm, LinearSCM
import matplotlib as mpl

import networkx as nx


noise_call = laplace_noise
noise_scale = 0.1
use_causal_discovery = True
if use_causal_discovery:
    assert noise_call != gaussian_noise, "LiNGAM assumes non-Gaussian noise"
noise = noise_call(noise_scale)
num_variables = 8
seed_range= 3000
num_samples = int(3e4)
edge_prob = 0.8
font_size = 26
matplotlib.rcParams.update({
    "font.size": font_size,          # base font size
    "axes.labelsize": font_size,     # x and y labels
    "xtick.labelsize": font_size,    # x tick labels
    "ytick.labelsize": font_size,    # y tick labels
    "legend.fontsize": font_size,   # legend
})

results_path = os.path.join('results','linear')
os.makedirs(results_path, exist_ok=True)


def collider_nodes_in_path(path):
    """
    Returns the set of collider nodes in a directed path representation.
    """
    colliders = set()

    for (u1, v1, d1), (u2, v2, d2) in zip(path[:-1], path[1:]):
        if d1 == "->" and d2 == "<-":
            colliders.add(v1)

    return colliders


def classify_paths_by_x2(G: nx.DiGraph, x1: int, y: int, x2: int):
    """
    Returns:
      1) All unblocked paths between x1 and y that contain x2
         (x2 is NOT a collider)
      2) All paths between x1 and y where x2 is a collider
         AND there are no other colliders
    """
    UG = G.to_undirected()

    unblocked_with_x2 = []
    x2_only_collider = []

    for path in nx.all_simple_paths(UG, source=x1, target=y):
        if x2 not in path:
            continue

        # reconstruct directions
        directed_path = []
        for u, v in zip(path[:-1], path[1:]):
            if G.has_edge(u, v):
                directed_path.append((u, v, "->"))
            elif G.has_edge(v, u):
                directed_path.append((u, v, "<-"))
            else:
                raise RuntimeError("Edge missing in DAG")

        colliders = collider_nodes_in_path(directed_path)

        # Case 1: unblocked paths containing x2 (x2 is chain or confounder)
        if len(colliders) == 0:
            unblocked_with_x2.append(directed_path)

        # Case 2: x2 is the ONLY collider
        elif colliders == {x2}:
            x2_only_collider.append(directed_path)

    return unblocked_with_x2, x2_only_collider


def path_coefficient_products(scm, paths):
    """
    Compute the product of edge coefficients for each path.

    Args:
        scm: Linear SCM
        paths: list of paths as returned by all_paths_with_directions
    Returns:
        List of floats, one per path, in the same order.
    """
    products = []
    A = scm.A

    for path in paths:
        prod = 1.0
        for u, v, direction in path:
            if direction == "->":
                prod *= A[v][u].item()
            elif direction == "<-":
                prod *= A[u][v].item()
            else:
                raise ValueError(f"Unknown direction {direction}")
        products.append(prod)

    return products


def all_paths_with_directions(G: nx.DiGraph, source: int, target: int):
    """
    Enumerate all simple paths between source and target ignoring edge
    direction, then annotate each path with edge directions from the DAG.

    Returns:
        List of paths, where each path is a list of tuples:
        (u, v, direction)

        direction is one of:
            '->'  if u -> v
            '<-'  if v -> u
    """
    if not isinstance(G, nx.DiGraph):
        raise TypeError("G must be a networkx.DiGraph")

    UG = G.to_undirected()
    paths = []

    for path in nx.all_simple_paths(UG, source=source, target=target):
        directed_path = []
        for u, v in zip(path[:-1], path[1:]):
            if G.has_edge(u, v):
                direction = "->"
            elif G.has_edge(v, u):
                direction = "<-"
            else:
                raise RuntimeError("Edge missing in original DAG")

            directed_path.append((u, v, direction))

        paths.append(directed_path)

    return paths

def paths_where_node_is_collider(paths, node: int):
    """
    Filter paths to those where `node` appears as a collider (a -> node <- b).

    Args:
        paths: output of all_paths_with_directions
        node: integer node id to test as collider

    Returns:
        List of paths (same format as input) where `node` is a collider.
    """
    collider_paths = []

    for path in paths:
        # path is a list of (u, v, direction)
        for (u1, v1, d1), (u2, v2, d2) in zip(path[:-1], path[1:]):
            # Ensure the shared node is the candidate collider
            if v1 == u2 == node:
                # Check: u1 -> node <- v2
                if d1 == "->" and d2 == "<-":
                    collider_paths.append(path)
                    break

    return collider_paths




# collect bivariate importance
b_collection = []
do_b_collection = []
b_uni_collection = []
x1_x2_correlation = []
x1_y_correlation = []
x2_y_correlation = []
collider_ratios = []
unblocked_x2_paths_summed_prods_collection = []
x2_collider_paths_summed_prods_collection = []
for seed in tqdm(range(seed_range)):
    # create models
    actual_scm = generate_random_linear_scm(
        num_variables=num_variables + 1, # include Y
        edge_prob=edge_prob,
        seed=seed,
        noise_sampler=noise,
    )
    scm_sample = actual_scm(num_samples=num_samples)
    if not use_causal_discovery:
        estimated_scm = actual_scm
    else:
        data = scm_sample
        model = lingam.DirectLiNGAM()
        model.fit(data.T)
        A_estimated = model.adjacency_matrix_
        assert type(A_estimated) == np.ndarray
        estimated_scm = LinearSCM(
            A=A_estimated,
            noise_sampler=noise,
            labels=actual_scm.labels,
        )

    do_scm = estimated_scm.do_marginal('X2')
    

    # sample
    do_scm_sample = do_scm(num_samples=num_samples)
    
    # compute correlation between X1 and X2
    x1_y_correlation.append(
        pearson_correlation(scm_sample[1,:], scm_sample[0,:])
    )
    x1_x2_correlation.append(
        pearson_correlation(scm_sample[1,:], scm_sample[2,:])
    )
    x2_y_correlation.append(
        pearson_correlation(scm_sample[2,:], scm_sample[0,:])
    )
    unblocked_x2_paths, x2_collider_paths = classify_paths_by_x2(
        actual_scm.G, x1=1, y=0, x2=2
    )
    unblocked_x2_paths_summed_prods = np.sum(path_coefficient_products(actual_scm, unblocked_x2_paths)).item()
    x2_collider_paths_summed_prods = np.sum(path_coefficient_products(actual_scm, x2_collider_paths)).item()
    unblocked_x2_paths_summed_prods_collection.append(unblocked_x2_paths_summed_prods)
    x2_collider_paths_summed_prods_collection.append(x2_collider_paths_summed_prods)

    # compute bivariate importance
    b_uni = regression_coefficients_ols(
        regressors=[scm_sample[1,:],],
        target=scm_sample[0,:],
        add_intercept=True)[1]
    b = regression_coefficients_ols(
        regressors=[scm_sample[1,:], scm_sample[2,:]],
        target=scm_sample[0,:],
        add_intercept=True)[1]
    do_b = regression_coefficients_ols(
        regressors=[do_scm_sample[1,:], do_scm_sample[2,:]],
        target=do_scm_sample[0,:],
        add_intercept=True)[1]


    # compute collider ratio
    paths = all_paths_with_directions(actual_scm.G, 1, 0)
    collider_paths = paths_where_node_is_collider(paths, 2)
    if len(paths) == 0:
        collider_ratio = 0.0
    else:
        collider_ratio = len(collider_paths) / len(paths)
    collider_ratios.append(collider_ratio)


    b_uni_collection.append(b_uni)
    b_collection.append(b)
    do_b_collection.append(do_b)



unblocked_x2_paths_summed_prods_collection = np.array(
    unblocked_x2_paths_summed_prods_collection
)
x2_collider_paths_summed_prods_collection = np.array(
    x2_collider_paths_summed_prods_collection
)
path_prod_ratio = x2_collider_paths_summed_prods_collection / (
    unblocked_x2_paths_summed_prods_collection 
    + x2_collider_paths_summed_prods_collection 
    + 1e-10
)
path_prod_ratio = np.abs(x2_collider_paths_summed_prods_collection) / (
    np.abs(unblocked_x2_paths_summed_prods_collection) 
    + np.abs(x2_collider_paths_summed_prods_collection)
    + 1e-10
)
b_collection = np.array(b_collection)
do_b_collection = np.array(do_b_collection)
b_uni_collection = np.array(b_uni_collection)

collider_ratios = np.array(collider_ratios)
ind = b_collection > -np.inf




fig, (ax1, ax2) = plt.subplots(1,2, figsize=(10,4))
ind = b_collection > -np.inf
ax1.scatter(np.abs(path_prod_ratio[ind]), b_collection[ind], color='b', alpha=.05)
ax2.scatter(np.abs(path_prod_ratio[ind]), do_b_collection[ind], color='r', alpha=.05)



# %%
fig, ax = plt.subplots(figsize=(7, 6))
ax.plot(np.linspace(-10, 10, 100), np.linspace(-10, 10, 100), '--', color='grey', lw=1.0)

# Scatter plot with colormap
sc = ax.scatter(
    b_uni_collection,
    b_collection,
    c=path_prod_ratio,
    norm=PowerNorm(gamma=0.5),
    cmap="viridis",        # professional, perceptually uniform colormap
    s=40,                  # marker size
    alpha=0.6,
    edgecolors="none"
)

# Colorbar
# cbar = plt.colorbar(sc, ax=ax, pad=0.02)
# cbar.set_label("Collider impact", fontsize=font_size)
# cbar.ax.tick_params(labelsize=font_size)

# Axes labels and styling
ax.set_xlabel(r"$b_{X_1}$", fontsize=font_size)
ax.set_ylabel(r"$b_{X_1|\,X_2}$", fontsize=font_size)

ax.tick_params(axis="both", labelsize=font_size)
ax.grid(True, linestyle="--", alpha=0.3)
ax.set_xlim(-10, 10)
ax.set_ylim(-10, 10)

plt.tight_layout()
plt.savefig(os.path.join(results_path, 'bivariate_importance_obs_scatter.png'))

fig, ax = plt.subplots(figsize=(7, 6))
ax.plot(np.linspace(-10, 10, 100), np.linspace(-10, 10, 100), '--', color='grey', lw=1.0)

# Scatter plot with colormap
sc = ax.scatter(
    b_uni_collection,
    do_b_collection,
    c=path_prod_ratio,
    cmap="viridis",        # professional, perceptually uniform colormap
    norm=PowerNorm(gamma=0.5),
    s=40,                  # marker size
    alpha=0.6,
    edgecolors="none"
)
# Axes labels and styling
ax.set_xlabel(r"$b_{X_1}$", fontsize=font_size)
ax.set_ylabel(r"$b_{X_1|\,do(X_2)}$", fontsize=font_size)

ax.tick_params(axis="both", labelsize=font_size)
ax.grid(True, linestyle="--", alpha=0.3)
ax.set_xlim(-10, 10)
ax.set_ylim(-10, 10)


plt.tight_layout()
plt.savefig(os.path.join(results_path, 'bivariate_importance_int_scatter.png'))
# save colorbar

fig_cb, cax = plt.subplots(figsize=(0.5, 7))

cb = mpl.colorbar.ColorbarBase(
    cax,
    cmap=sc.cmap,
    norm=sc.norm,
)
cb.set_label("Collider impact", fontsize=font_size)
cb.ax.tick_params(labelsize=int(font_size/1.2))


fig_cb.savefig(os.path.join(results_path, 'colorbar.png'), bbox_inches="tight",pad_inches=0)

# %%
