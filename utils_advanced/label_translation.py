# -*- coding: utf-8 -*-
"""
Created on Fri Oct  9 20:30:23 2026

@author: 18307
"""

import os
import sys

import numpy as np
import pandas as pd

#
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)

if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from utils.utils_validation import Validation, PathDefinition
from utils import (
    utils_basic_reading,
    utils_eeg_loading,
)

def select_classification_task(dataset, features, label_frame, metadata, *, task=None, categories=None, bound="ceil"):
    """Apply the configured label column and class mapping to aligned windows."""
    dataset = Validation.validate_dataset(dataset)
    task = Validation.validate_classification_task(dataset, task)
    categories = Validation.validate_categories(dataset, categories)
    config = Validation.CLASSIFICATION_TASKS[dataset]
    column, mapping = config["tasks"][task]
    if column not in label_frame:
        raise ValueError(f"Missing label column {column!r} for {dataset}.")
    labels = np.asarray(label_frame[column])
    if (
        labels.ndim != 1 or labels.size == 0 or not features
        or not all(values.ndim == 3 and values.shape[0] == labels.size for values in features.values())
    ):
        raise ValueError("Expected one label per window in every frequency band.")
    saved_labels = metadata.get("labels")
    trial_ids = metadata.get("trial_ids")
    if Validation.DATASET_INFO[dataset].get("trial_seconds") and (saved_labels is None or trial_ids is None):
        raise ValueError("Trial-based datasets require HDF5 window labels and trial IDs.")
    if saved_labels is not None and not np.array_equal(labels, saved_labels):
        raise ValueError("Text labels do not match HDF5 labels.")
    if trial_ids is not None:
        trial_ids = np.asarray(trial_ids)
        if trial_ids.shape != labels.shape:
            raise ValueError("Expected one HDF5 trial ID per window.")

    if label_frame.attrs.get("label_type") == "rating":
        if not np.isfinite(labels).all():
            raise ValueError("Ratings must be finite.")
        labels = labels_encoding(labels, categories, bound, scale_max=label_frame.attrs["scale_max"])
        if categories == "ternary":
            labels = labels + 1
    if not np.isfinite(labels).all() or not np.equal(labels, np.floor(labels)).all():
        raise ValueError("Classification labels must be finite integers.")
    labels = labels.astype(np.int64, copy=False)

    if mapping is None:
        if categories is None:
            num_classes = config["num_classes"][task]
        else:
            num_classes = 2 if categories == "binary" else 3
        if np.any((labels < 0) | (labels >= num_classes)):
            raise ValueError(f"Classification labels must be in [0, {num_classes - 1}] for {task!r}.")
        return features, labels, trial_ids, num_classes

    rows = np.flatnonzero(np.isin(labels, list(mapping)))
    labels = np.array([mapping[label] for label in labels[rows]], dtype=np.int64)
    num_classes = len(set(mapping.values()))
    if rows.size == 0:
        raise ValueError(f"{dataset} record contains no labels for {task!r}.")
    selected = {band: values[rows] for band, values in features.items()}
    selected_trials = trial_ids[rows] if trial_ids is not None else None
    return selected, labels, selected_trials, num_classes


def labels_encoding(labels, obj_dimension="ternary", bound="ceil", *, scale_max=None):
    is_df = isinstance(labels, pd.DataFrame)
    values = np.asarray(labels, dtype=float)

    if obj_dimension not in ("binary", "ternary", "continuous"):
        raise ValueError(f"Invalid obj_dimension: {obj_dimension}")

    if bound not in ("ceil", "floor"):
        raise ValueError(f"Invalid bound: {bound}")

    # Infer rating scale
    if scale_max is None:
        scale_max = 9 if np.max(values) > 5 else 5
    midpoint = (1 + scale_max) / 2

    if obj_dimension == "continuous":
        result = (values - 1) / (scale_max - 1)

    elif obj_dimension == "binary":
        if bound == "ceil":
            result = (values >= midpoint).astype(int)
        else:
            result = (values > midpoint).astype(int)

    elif obj_dimension == "ternary":
        lower = midpoint - 1
        upper = midpoint + 1

        if bound == "ceil":
            result = np.where(
                values < lower, -1,
                np.where(values < upper, 0, 1)
            ).astype(int)
        else:
            result = np.where(
                values <= lower, -1,
                np.where(values <= upper, 0, 1)
            ).astype(int)

    if is_df:
        return pd.DataFrame(
            result,
            index=labels.index,
            columns=labels.columns
        )

    return result

def labels_encoding_save_batch(dataset, identifier_1, identifier_2):
    dataset = Validation.validate_dataset(dataset)
    identifier_1 = Validation.validate_identifier(identifier_1)
    identifier_2 = Validation.validate_identifier(identifier_2)
    
    subject_range = range(utils_basic_reading.get_first_number(identifier_1), 
                          utils_basic_reading.get_first_number(identifier_2) + 1)
    experiment_range = range(utils_basic_reading.get_last_number(identifier_1),
                             utils_basic_reading.get_last_number(identifier_2) + 1)
    
    if dataset == "seed":
        print("No Labels Encoding Requirement for SEED")
        return None
    
    elif dataset == "deap":
        for subject in subject_range:
            for experiment in experiment_range:
                _identifier = f"sub{subject}ex{experiment}"
                print(f"Processing: {_identifier}.")
                
                # read dataset                
                _, labels_dp, _ = utils_eeg_loading.read_eeg_raw_dataset_and_parse("deap", _identifier)
                
                # extract scores
                valence_dp, arousal_dp = labels_dp[:,0], labels_dp[:,1]
                dominance_dp, liking_dp = labels_dp[:,2], labels_dp[:,3]
                
                # extract duration information
                freq = Validation.SAMPLING_RATES["deap"]
                data_dp_ori, _ = utils_eeg_loading.read_eeg_raw_dataset("deap", _identifier)
                durations = [data_dp_ori["data"].shape[2]/freq] * data_dp_ori["data"].shape[0]
                
                # dataframe for saving
                labels_df = {
                    "valence": valence_dp, 
                    "arousal": arousal_dp, 
                    "dominance": dominance_dp, 
                    "liking": liking_dp,
                    "duration": durations
                    }
                
                labels_df = pd.DataFrame(labels_df)
                
                # retrieve path for saving
                path_labels_folder = PathDefinition.retrieve_path("labels", "deap")
                
                # save
                path_save_file = os.path.join(path_labels_folder, f"{_identifier}.txt")
                labels_df.assign(label_type="rating").to_csv(path_save_file, sep='\t', index=False)
                
    elif dataset == "dreamer":
        print("test")
        for subject in subject_range:
            for experiment in experiment_range:
                _identifier = f"sub{subject}ex{experiment}"
                print(f"Processing: {_identifier}.")
                
                # read dataset
                _, labels_dr, _ = utils_eeg_loading.read_eeg_raw_dataset_and_parse("dreamer", _identifier)
                
                # extract scores
                valence_dr = labels_dr["valence"][:,0]
                arousal_dr = labels_dr["arousal"][:,0]
                dominance_dr = labels_dr["dominance"][:,0]
                
                # extract duration information
                freq = Validation.SAMPLING_RATES["dreamer"]
                data_dr_ori, _ = utils_eeg_loading.read_eeg_raw_dataset("dreamer", _identifier)
                
                subj_index = 0
                eeg_stimulis = data_dr_ori["DREAMER"]["Data"][subj_index]["EEG"]["stimuli"]

                durations = []
                for _index, _trial in enumerate(eeg_stimulis):
                    _duration = len(_trial)/freq
                    
                    durations.append(_duration)
                
                # dataframe for saving
                labels_df = {
                    "valence": valence_dr,
                    "arousal": arousal_dr,
                    "dominance": dominance_dr,
                    "duration": durations
                    }
                
                labels_df = pd.DataFrame(labels_df)
                
                # retrieve path for saving
                path_labels_folder = PathDefinition.retrieve_path("labels", "dreamer")
                
                # save
                path_save_file = os.path.join(path_labels_folder, f"{_identifier}.txt")
                labels_df.assign(label_type="rating").to_csv(path_save_file, sep='\t', index=False)

# %% Usage
if __name__ == "__main__":
    from utils import utils_feature_loading

    # labels_encoding_save_batch("deap", "sub1ex1", "sub32ex1")
    
    labels_sd = utils_feature_loading.read_recording_labels("seed", "sub1ex1")
    labels_dp = utils_feature_loading.read_recording_labels("deap", "sub1ex1")
    labels_dr = utils_feature_loading.read_recording_labels("dreamer", "sub1ex1")
    labels_yi = utils_feature_loading.read_recording_labels("yi2014", "sub1ex1")
