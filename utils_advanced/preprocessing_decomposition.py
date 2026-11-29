# -*- coding: utf-8 -*-
"""
Created on Fri Apr 24 01:22:29 2026

@author: 18307

Data Flow:
DATASET (preprocessed in most cases)
->eeg_converted
->eeg_preprocessed
->eeg_decomposed
->functional_connectivity
/->channel_features
"""
import os
import sys

import mne

#
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)

if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from utils.utils_validation import Validation, PathDefinition
from utils import (
    utils_basic_reading,
    utils_eeg_loading,
    utils_preprocessing,
    utils_interaction
)

def converting_and_save_circle(dataset, identifier_1, identifier_2, verbose=True, save=False):
    # validation
    dataset = Validation.validate_dataset(dataset)
    identifier_1 = Validation.validate_identifier(identifier_1)
    identifier_2 = Validation.validate_identifier(identifier_2)
    
    subject_range = range(utils_basic_reading.get_first_number(identifier_1), 
                          utils_basic_reading.get_first_number(identifier_2) + 1)
    experiment_range = range(utils_basic_reading.get_last_number(identifier_1),
                             utils_basic_reading.get_last_number(identifier_2) + 1)
    
    for subject in subject_range:
        for experiment in experiment_range:
            _identifier = f"sub{subject}ex{experiment}"
            print(f"Processing: {_identifier}.")
            
            # retrieve RawEDF
            edf, _, path_raw_dataset = utils_eeg_loading.read_eeg_raw_dataset_and_parse(dataset, _identifier, "RawEDF")
            
            # save
            if save:
                path_save_fold = PathDefinition.CONVERTED[dataset]
                path_save_file = os.path.join(path_save_fold, f"{_identifier}_eeg.fif.gz")
                
                folder = os.path.dirname(path_save_file)
                if folder:
                    os.makedirs(folder, exist_ok=True)
                edf.save(path_save_file, overwrite=True)
            
                if verbose:
                    print(f"[INFO] Dataset       : {dataset}")
                    print(f"[INFO] Identifier    : {_identifier}")
                    print(f"[INFO] Channel number: {edf.info["nchan"]}")
                    print(f"[INFO] Sampling Hz   : {edf.info["sfreq"]}")
    
    if save:
        return path_save_file, path_raw_dataset
    else:
        return None, None
           
def preprocessing_and_save_circle(dataset, identifier_1, identifier_2, verbose=True, save=False):
    # validation
    dataset = Validation.validate_dataset(dataset)
    identifier_1 = Validation.validate_identifier(identifier_1)
    identifier_2 = Validation.validate_identifier(identifier_2)
    
    subject_range = range(utils_basic_reading.get_first_number(identifier_1), 
                          utils_basic_reading.get_first_number(identifier_2) + 1)
    experiment_range = range(utils_basic_reading.get_last_number(identifier_1),
                             utils_basic_reading.get_last_number(identifier_2) + 1)
    
    for subject in subject_range:
        for experiment in experiment_range:
            _identifier = f"sub{subject}ex{experiment}"
            print(f"Processing: {_identifier}.")
    
            # retrieve converted fif
            eeg_converted, path_read_file = utils_eeg_loading.read_eeg_converted(dataset, _identifier, "eeg_converted")
            
            # preprocessing
            steps = utils_preprocessing.StepsPreprocessing.hang_on
            eeg_pred, _ = utils_preprocessing.eeg_preprocessing(eeg_converted.copy(), steps, verbose=verbose)
            
            # save
            if save:
                path_save_fold = PathDefinition.PREPROCESSED[dataset]
                path_save_file = os.path.join(path_save_fold, f"{_identifier}_eeg.fif.gz")
                
                folder = os.path.dirname(path_save_file)
                if folder:
                    os.makedirs(folder, exist_ok=True)
                eeg_pred.save(path_save_file, overwrite=True)
                
                if verbose:
                    print(f"[INFO] Dataset       : {dataset}")
                    print(f"[INFO] Identifier    : {_identifier}")
                    print(f"[INFO] Channel number: {eeg_pred.info["nchan"]}")
                    print(f"[INFO] Sampling Hz   : {eeg_pred.info["sfreq"]}")
    
    if save:
        return path_save_file, path_read_file
    else:
        return None, None

def _filter_trial_band(raw, trial_samples, low, high):
    """Filter each complete trial independently and restore the original sample order."""
    if raw.n_times % trial_samples:
        raise ValueError("EEG length is not a whole number of trials.")
    data = raw.get_data()
    trials = data.reshape(len(raw.ch_names), -1, trial_samples).transpose(1, 0, 2)
    filtered = mne.filter.filter_data(
        trials, raw.info["sfreq"], low, high, method="fir", phase="zero-double", verbose=False
    )
    return mne.io.RawArray(
        filtered.transpose(1, 0, 2).reshape(data.shape), raw.info, verbose=False
    )


def decomposition_and_save_circle(dataset, identifier_1, identifier_2, verbose=True, save=False):
    # validation
    dataset = Validation.validate_dataset(dataset)
    identifier_1 = Validation.validate_identifier(identifier_1)
    identifier_2 = Validation.validate_identifier(identifier_2)
    
    subject_range = range(utils_basic_reading.get_first_number(identifier_1), 
                          utils_basic_reading.get_first_number(identifier_2) + 1)
    experiment_range = range(utils_basic_reading.get_last_number(identifier_1),
                             utils_basic_reading.get_last_number(identifier_2) + 1)
    
    for subject in subject_range:
        for experiment in experiment_range:
            _identifier = f"sub{subject}ex{experiment}"
            print(f"Processing: {_identifier}.")
    
            # retrieve converted fif
            eeg_converted, path_read_file = utils_eeg_loading.read_eeg_converted(dataset, _identifier, "eeg_preprocessed")
            
            # decomposition
            bands_def = utils_preprocessing.DefinationEEGBands.retrieve_by_dataset(dataset)
            trial_seconds = Validation.DATASET_INFO[dataset].get("trial_seconds")
            if trial_seconds is None:
                eeg_decomposed, _ = utils_preprocessing.eeg_decomposition(
                    eeg_converted, bands_def, verbose=verbose
                )
                band_data = eeg_decomposed.items()
            else:
                trial_samples = int(trial_seconds * eeg_converted.info["sfreq"])
                band_data = (
                    (band, _filter_trial_band(eeg_converted, trial_samples, low, high))
                    for band, (low, high) in bands_def.items()
                )

            for band, raw in band_data:
                if save:
                    path_save_fold = PathDefinition.DECOMPOSED[dataset]
                    os.makedirs(path_save_fold, exist_ok=True)
                    path_save_file = os.path.join(path_save_fold, f"{_identifier}_{band}_eeg.fif.gz")
                    raw.save(path_save_file, fmt="double" if trial_seconds else "single", overwrite=True)
                if verbose:
                    print(f"{_identifier}: {band}, {len(raw.ch_names)} channels")

    if save:
        return path_save_file, path_read_file
    else:
        return None, None
    
# %% Usage; raw dataset; coverting; preprocessing; decompostition
if __name__ == "__main__":
    # Raw eeg
    print("Raw EEG")
    raw_dataset_sample, _, _ = utils_eeg_loading.read_eeg_raw_dataset_and_parse(
        "seed", "sub1ex1", "RawEDF") # "ndarray")
    
    # Converting eeg
    print("Converting")
    path_save_converted_sample, _ = converting_and_save_circle(
        "seed", "sub1ex1", "sub1ex1", verbose=True, save=False)
    
    # Preprocessing eeg
    print("Preprocessing")
    path_save_preprocessed_sample, _ = preprocessing_and_save_circle(
        "seed", "sub1ex1", "sub1ex1", verbose=True, save=False)
    
    # Decomposition
    print("Decomposition")
    path_save_decomposed_file, _ = decomposition_and_save_circle(
        "seed", "sub1ex1", "sub1ex1", verbose=True, save=False)
    
    # %% Reading, correspondance check by visualization
    # Raw dataset (.mat, ......)->Converted EEG (RawEDF)->Preprocessed EEG (RawEDF)->Decomposed EEG (RawEDF)
    print("Correspondance check")
    
    eeg_raw_sample, _, path_0 = utils_eeg_loading.read_eeg_raw_dataset_and_parse(
        "seed", "sub1ex1", "RawEDF")
    
    eeg_converted_sample, path_1 = utils_eeg_loading.read_eeg_converted(
        "seed", "sub1ex1", "eeg_converted")
    
    eeg_preprocessed_sample, path_2 = utils_eeg_loading.read_eeg_converted(
        "seed", "sub1ex1", "eeg_preprocessed")
    
    eeg_decomposed_sample, path_3 = utils_eeg_loading.read_eeg_decomposed(
        "seed", "sub1ex1", return_type="RawEDF")
    eeg_decomposed_sample_a = eeg_decomposed_sample["alpha"]
    eeg_decomposed_sample_b = eeg_decomposed_sample["beta"]
    eeg_decomposed_sample_g = eeg_decomposed_sample["gamma"]
    
    eeg_raw_sample.plot()
    eeg_converted_sample.plot()
    eeg_preprocessed_sample.plot()
    
    eeg_decomposed_sample_a.plot()
    eeg_decomposed_sample_b.plot()
    eeg_decomposed_sample_g.plot()
    
    # %% End program actions
    utils_interaction.end_program_actions(play_sound=True, shutdown=False, countdown_seconds=30)
