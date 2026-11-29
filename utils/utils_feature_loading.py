# -*- coding: utf-8 -*-
"""
Created on Sat Mar  1 00:17:25 2025

@author: 18307
"""

import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from . import utils_basic_reading
from .utils_validation import Validation, PathDefinition

# %% Read Feature Functions
def read_features(dataset, identifier, feature, 
                  feature_type="functional_connectivity", band="joint", *, with_metadata=False):
    """
    dataset: str, "seed", "dreamer", "deap";
    identifier: str, "sub<number>ex<number>" for connectivity matrices;
    identifier: str, "avg_sub<number>ex<number>_sub<number>ex<number>" 
                for global averaged connectivity matrices;
    feature: str, functional connectivity or channel feature, "pcc", "plv", ......;
    """
    # Validation
    dataset = Validation.validate_dataset(dataset)
    feature = Validation.validate_feature(feature)
    band = Validation.validate_bands(band)
    identifier = Validation.validate_identifier(identifier)
    stage = Validation.validate_file_stages(feature_type)
    
    # Path
    path_read_folder = PathDefinition.retrieve_path(stage, dataset, feature)
    path_read_file = os.path.join(path_read_folder, f"{identifier}.h5")
    
    if with_metadata:
        with h5py.File(path_read_file, "r") as file:
            if band == "joint":
                data = {key: file[key][()] for key in file}
            else:
                data = file[band][()] if band in file else {}
            return data, dict(file.attrs)

    data = utils_basic_reading.load_file(path_read_file)
    return data if band == "joint" else data.get(band, {})

# %% Read Labels Functions
def labels_upsampling(labels, durations: int | list):
    is_df = isinstance(labels, pd.DataFrame)
    values = np.asarray(labels)

    if isinstance(durations, (int, np.integer)):
        durations = np.full(len(values), durations)
    else:
        durations = np.asarray(durations)

    if durations.ndim != 1 or len(durations) != len(values):
        raise ValueError("durations must have the same length as labels.")

    if (
        not np.issubdtype(durations.dtype, np.number)
        or not np.all(np.isfinite(durations))
        or np.any(durations < 0)
        or not np.all(durations == np.floor(durations))
    ):
        raise ValueError("durations must contain non-negative integers.")

    durations = durations.astype(int)
    result = np.repeat(values, durations, axis=0)

    if is_df:
        result = pd.DataFrame(
            result,
            index=labels.index.repeat(durations),
            columns=labels.columns
        )

        result["trial"] = np.repeat(
            np.arange(len(labels)),
            durations
        )

    return result

def _read_recording_labels(path):
    frame = utils_basic_reading.read_txt(path, header=True)
    if "label_type" in frame:
        types = frame.pop("label_type")
        if types.nunique(dropna=False) != 1 or types.iloc[0] not in ("class", "rating"):
            raise ValueError(f"Expected a single label_type of class or rating in {path}")
        label_type = types.iloc[0]
    else:
        # Older recording files used duration only for ratings.
        label_type = "rating" if "duration" in frame else "class"

    if label_type == "rating" and "duration" not in frame:
        raise ValueError(f"Rating labels require a duration column in {path}")
    if frame.drop(columns="duration", errors="ignore").empty:
        raise ValueError(f"No labels found in {path}")
    return label_type, frame


def read_recording_labels(dataset, identifier="sub1ex1", *,
                          global_average=False, per_trial=False):
    """Return raw labels with zero-based trial indices, expanded by duration by default."""
    dataset = Validation.validate_dataset(dataset)
    identifier = Validation.validate_identifier(identifier)
    folder = Path(PathDefinition.retrieve_path("labels", dataset))
    label_type, labels = _read_recording_labels(folder / f"{identifier}.txt")
    durations = labels.pop("duration") if "duration" in labels else None

    if global_average:
        recordings = [
            path for path in sorted(folder.glob("*.txt"))
            if Validation.IDENTIFIER_PATTERN.fullmatch(path.stem)
            or Validation.IDENTIFIER_PATTERN_1.fullmatch(path.stem)
        ]
        if not recordings:
            raise FileNotFoundError(f"No recording labels found in {folder}")
        ratings = []
        for path in recordings:
            other_type, other = _read_recording_labels(path)
            if other_type != label_type:
                raise ValueError(f"Inconsistent label_type in {path}")
            other = other.drop(columns="duration", errors="ignore")
            if label_type == "class":
                if not labels.equals(other):
                    raise ValueError(f"Global averaging requires identical class labels across recordings: {path}")
            else:
                if not other.columns.equals(labels.columns) or len(other) != len(labels):
                    raise ValueError(f"Inconsistent rating columns or row count in {path}")
                ratings.append(other.to_numpy(dtype=float))

        if label_type == "rating":
            labels = pd.DataFrame(np.mean(ratings, axis=0), index=labels.index, columns=labels.columns)

    if label_type == "rating":
        # Infer the scale from all trial ratings before selecting a column or expanding.
        scale_max = 9 if labels.to_numpy(dtype=float).max() > 5 else 5

    if per_trial or durations is None:
        result = labels.assign(trial=np.arange(len(labels)))
    else:
        result = labels_upsampling(labels, durations).reset_index(drop=True)
    result.attrs["label_type"] = label_type
    if label_type == "rating":
        result.attrs["scale_max"] = scale_max
    return result


# %% Read Distributions
def read_distribution(dataset, mapping_method='auto', header=True):
    """
    Read the electrode distribution file for a given EEG dataset and mapping method.

    Parameters:
    dataset (str): The EEG dataset name ('SEED' or 'DREAMER').
    mapping_method (str): The mapping method ('auto' for automatic mapping, 'manual' for manual mapping).
                          Default is 'auto'.

    Returns:
    list or pandas.DataFrame:
        - The parsed electrode distribution data, depending on how `utils_basic_reading.read_txt` processes it.

    Raises:
    ValueError: If the dataset or mapping method is invalid.
    FileNotFoundError: If the distribution file does not exist.
    """
    # Define valid parameters
    valid_datasets = ['SEED', 'DREAMER']
    valid_mapping_methods = ['auto', 'manual']

    # Normalize inputs
    dataset = dataset.upper()
    mapping_method = mapping_method.lower()

    # Validate inputs
    if dataset not in valid_datasets:
        raise ValueError(f"Invalid dataset: {dataset}. Choose from {', '.join(valid_datasets)}.")
    
    if mapping_method not in valid_mapping_methods:
        raise ValueError(f"Invalid mapping method: {mapping_method}. Choose from {', '.join(valid_mapping_methods)}.")

    # Define the base path
    base_path = os.path.abspath(os.path.join(os.getcwd(), "../../Research_Data", dataset, "electrode distribution"))

    # Determine the correct file based on dataset and mapping method
    file_map = {
        ('SEED', 'auto'): "biosemi64_62_channels_original_distribution.txt",
        ('SEED', 'manual'): "biosemi64_62_channels_manual_distribution.txt",
        ('DREAMER', 'auto'): "biosemi64_14_channels_original_distribution.txt",
        ('DREAMER', 'manual'): "biosemi64_14_channels_manual_distribution.txt",
    }

    path_distr = os.path.join(base_path, file_map[(dataset, mapping_method)])

    # Check if file exists before reading
    if not os.path.exists(path_distr):
        raise FileNotFoundError(f"Distribution file not found: {path_distr}. Check dataset and mapping method.")

    # Read and return the distribution file
    distribution = utils_basic_reading.read_txt(path_distr, header)
    
    return distribution
