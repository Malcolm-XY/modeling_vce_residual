# -*- coding: utf-8 -*-
"""
Created on Wed Oct 14 13:42:17 2026

@author: 18307
"""

from utils import utils_basic_reading
from utils.utils_validation import Validation, PathDefinition

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

def compute_distance_matrix(df, metric="euclidean", normalize=True, return_df=True, radius=1.0):
    """
    Compute the distance matrix from 3D electrode coordinates.

    Parameters
    ----------
    df : pd.DataFrame
        Electrode information containing:
        ['order', 'channel', 'x', 'y', 'z'].
        Supports a header stored in the first row.

    metric : {'euclidean', 'spherical'}, default='euclidean'
        Distance metric:
        - euclidean: 3D Euclidean distance.
        - spherical: Great-circle distance on a sphere.

    normalize : bool, default=True
        Normalize the distance matrix to [0, 1].

    return_df : bool, default=False
        Return a DataFrame indexed by channel names.

    radius : float, default=1.0
        Sphere radius used for spherical distance.
        Ignored when normalize=True.

    Returns
    -------
    dm : np.ndarray or pd.DataFrame
        Symmetric distance matrix with shape (N, N).
    """

    df = df.copy()

    # Handle header stored in the first row
    if not {"x", "y", "z"}.issubset(df.columns):
        df.columns = df.iloc[0]
        df = df.iloc[1:].reset_index(drop=True)

    # Extract coordinates
    coords = df[["x", "y", "z"]].apply(
        pd.to_numeric, errors="raise"
    ).to_numpy(dtype=float)

    if metric == "euclidean":
        dm = cdist(coords, coords, metric="euclidean")

    elif metric == "spherical":
        if radius <= 0:
            raise ValueError("radius must be positive.")

        # Project coordinates onto the unit sphere
        norms = np.linalg.norm(coords, axis=1, keepdims=True)

        if np.any(norms == 0):
            raise ValueError(
                "Spherical distance requires nonzero coordinates."
            )

        unit_coords = coords / norms

        # Pairwise central angles
        cos_theta = unit_coords @ unit_coords.T
        cos_theta = np.clip(cos_theta, -1.0, 1.0)

        # Great-circle distance
        dm = radius * np.arccos(cos_theta)

    else:
        raise ValueError(
            "metric must be 'euclidean' or 'spherical'."
        )

    # Ensure zero diagonal
    np.fill_diagonal(dm, 0.0)

    # Normalize to [0, 1]
    if normalize and dm.max() > 0:
        dm = dm / dm.max()

    if return_df:
        return pd.DataFrame(
            dm,
            index=df["channel"].to_numpy(),
            columns=df["channel"].to_numpy()
        )

    return dm

def retrieve_distance_matrix(dataset, metric="euclidean", normalize=True, return_df=True, radius=1.0):
    # Validation
    dataset = Validation.validate_dataset(dataset)
    
    # Path
    read_path_folder = PathDefinition.ELECTRODE_DISTRIBUTION_FILE[dataset]
    _,read_path_file  = next(iter(read_path_folder.items()))
    ele_dist = utils_basic_reading.read_txt(read_path_file, header=True)
    
    # DM
    dm = compute_distance_matrix(ele_dist, metric, normalize, return_df, radius)
    
    return dm
    
# %% Usage
if __name__ == "__main__":
    dataset = "seed"

    read_path_folder = PathDefinition.ELECTRODE_DISTRIBUTION_FILE[dataset]
    
    _,read_path_file  = next(iter(read_path_folder.items()))
    
    ele_dist = utils_basic_reading.read_txt(read_path_file, header=True)
    
    # Euclidean distance
    dm_euclidean = compute_distance_matrix(
        ele_dist, metric="euclidean", 
    )
    
    # Spherical distance
    dm_spherical = compute_distance_matrix(
        ele_dist, metric="spherical"
    )
    
    # Spherical distance with physical radius (e.g. 90 mm)
    dm_spherical_mm = compute_distance_matrix(
        ele_dist,
        metric="spherical",
        radius=90,
        normalize=False
    )
    