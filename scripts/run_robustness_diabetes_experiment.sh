#!/bin/bash

# Compute cc-Shapley values with actual and modified SCM
# to test robustness

for modification_link in H_B H_Y G_Y G_H; do
    for relative_modification in -1.0 -0.75 -0.5 -0.25 -0.1 0.0 0.1 0.25 0.5 0.75 1.0; do
        echo "Running experiment with modification_link=${modification_link} and relative_modification=${relative_modification}"
        python compute_cc_shapley_robustness_diabetes.py \
            data=diabetes \
            +modification_link=${modification_link} \
            +relative_modification=${relative_modification}
    done
done
