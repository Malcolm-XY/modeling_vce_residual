"""Compatibility for DMRC plots that use the original visualization interface."""

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from .utils_interaction import (
    draw_heatmap_1d,
    draw_projection,
    draw_projection_,
    end_program_actions,
    shutdown_with_countdown,
)


def draw_joint_heatmap_1d(data_dict, xticklabels=None, title="Heatmap of Channel Importances", cmap="viridis", xrot=60, yrot=0):
    # --- Validate input ---
    if not data_dict:
        raise ValueError("data_dict cannot be empty.")

    # --- Prepare data ---
    labels = list(data_dict.keys())
    data = np.vstack(list(data_dict.values()))

    # --- Plot ---
    plt.figure(figsize=(14, 6))
    sns.heatmap(
        data,
        cmap=cmap,
        cbar=True,
        xticklabels=xticklabels if xticklabels is not None else False,
        yticklabels=labels,
        linewidths=0.5,
        linecolor="gray"
    )

    # --- Rotation settings ---
    plt.xticks(rotation=xrot)
    plt.yticks(rotation=yrot)

    # --- Labels and layout ---
    plt.title(title, fontsize=14)
    plt.xlabel("Channel Index", fontsize=12)
    plt.ylabel("Model", fontsize=12)
    plt.tight_layout()
    plt.show()
