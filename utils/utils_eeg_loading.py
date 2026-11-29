# -*- coding: utf-8 -*-
"""
Created on Mon Mar  3 02:14:56 2025

@author: 18307
"""
import os

import numpy as np
import pandas as pd

import mne
from scipy.io import loadmat

if __name__ == '__main__':
    import utils_basic_reading
    from utils_preprocessing import DefinationEEGBands
    from utils_validation import Validation, PathDefinition
else:
    from . import utils_basic_reading
    from .utils_preprocessing import DefinationEEGBands
    from .utils_validation import Validation, PathDefinition

# Zero-based MAT rows after excluding CB1, CB2, VEO and HEO.
YI2014_MAT_EEG_ROWS = np.r_[0:57, 58:61]


# %% Read Original EEG/.mat
def read_eeg_raw_dataset(dataset, identifier=None):
    """
    Read original EEG data from specified dataset.
    
    Parameters:
    dataset (str): Dataset name ('SEED' or 'DREAMER').
    identifier (str, optional): Subject/session identifier, required for SEED dataset, ignored for DREAMER.
    
    Returns:
    dict or mat object: The loaded EEG data in the specified format.
    
    Raises:
    FileNotFoundError: If the expected file does not exist.
    """
    # Validate and normalize inputs
    dataset = Validation.validate_dataset(dataset)
    identifier = Validation.validate_identifier(identifier)
    
    # 
    if identifier is not None:
        path_raw_dataset = PathDefinition.retrive_raw_dataset(dataset, 
                                                              utils_basic_reading.get_first_number(identifier),
                                                              utils_basic_reading.get_last_number(identifier))
    else: 
        path_raw_dataset = PathDefinition.retrive_raw_dataset(dataset)
    
    eeg_raw_dataset = utils_basic_reading.load_file(path_raw_dataset)
    
    return eeg_raw_dataset, path_raw_dataset

def read_eeg_raw_dataset_and_parse(dataset, identifier, return_type="ndarray"): # default to "ndarray"
    # Validate and normalize inputs
    dataset = Validation.validate_dataset(dataset)
    identifier = Validation.validate_identifier(identifier)
    return_type = Validation.validate_file_type(return_type)
    
    if dataset == "yi2014" and utils_basic_reading.get_last_number(identifier) != 1:
        raise ValueError("Yi 2014 identifiers must use session ex1.")

    # read raw dataset
    eeg_raw_dataset, path_raw_dataset = read_eeg_raw_dataset(dataset, identifier)
    
    # transform
    match dataset:
        case "seed":
            eeg_parsed = np.hstack([eeg_raw_dataset[key] for key in eeg_raw_dataset])

            attachment = None

        case "dreamer":
            eeg_list = [np.vstack(trial["EEG"]["stimuli"]) for trial in eeg_raw_dataset["DREAMER"]["Data"]]
            eeg_list_transposed = [matrix.T for matrix in eeg_list]
            eeg_dict = {i: eeg_list_transposed[i] for i in range(len(eeg_list_transposed))}
            
            # Extract specific EEG
            key = utils_basic_reading.get_first_number(identifier) - 1
            print(f"identifier: {identifier}", f"key: {key}")
            eeg_parsed = eeg_dict[key]

            # attachment; labels
            labels_v_list = [np.vstack(trial["ScoreValence"]) for trial in eeg_raw_dataset["DREAMER"]["Data"]]
            labels_a_list = [np.vstack(trial["ScoreArousal"]) for trial in eeg_raw_dataset["DREAMER"]["Data"]]
            labels_d_list = [np.vstack(trial["ScoreDominance"]) for trial in eeg_raw_dataset["DREAMER"]["Data"]]

            labels_dict = {i: {"valence": labels_v_list[i], "arousal": labels_a_list[i], "dominance": labels_d_list[i]} for i in range(len(labels_v_list))}

            # Extract specific labels
            key = utils_basic_reading.get_first_number(identifier) - 1
            # print(f"identifier: {identifier}", f"key: {key}")
            attachment = labels_dict[key]

        case "deap":
            eeg_parsed = eeg_raw_dataset["data"]
            eeg_parsed = np.concatenate(eeg_parsed, axis=1)[0:32,:]

            attachment = eeg_raw_dataset["labels"]

        case "yi2014":
            eeg_trials = np.asarray(eeg_raw_dataset["data"])
            attachment = np.asarray(eeg_raw_dataset["label"]).reshape(-1)
            if eeg_trials.ndim != 3 or eeg_trials.shape[0] != 64 or eeg_trials.shape[2] != attachment.size:
                raise ValueError("Expected Yi 2014 MAT data in 64-channel x sample x trial order with one label per trial.")

            eeg_parsed = eeg_trials[YI2014_MAT_EEG_ROWS].transpose(0, 2, 1).reshape(60, -1)

    # Convert voltage values to the recommended unit: volts (V)
    def convert_unit(eeg_parsed):
        unit = Validation.DATASET_INFO[dataset]["source_unit"]
        unit_scale = {"V": 1.0, "mV": 1e-3, "uV": 1e-6,}
        eeg_parsed = eeg_parsed * unit_scale[unit]
        return eeg_parsed
    
    # Convert variable type for returning
    match return_type:
        case "RawEDF":
            if isinstance(eeg_parsed, mne.io.BaseRaw):
                pass
    
            elif isinstance(eeg_parsed, (np.ndarray, pd.DataFrame)):
                if isinstance(eeg_parsed, pd.DataFrame):
                    eeg_parsed = eeg_parsed.to_numpy()
                
                # sampling rate
                sfreq = Validation.DATASET_INFO[dataset]["sfreq"]
                
                # channel names
                try:
                    path_ch_namess = PathDefinition.ELECTRODE_DISTRIBUTION_FILE[dataset]
                    first_key = next(iter(path_ch_namess))
                    path_ch_names = path_ch_namess[first_key]
                    
                    ch_names = utils_basic_reading.read_txt(path_ch_names, header=True)["channel"].tolist()
                
                    if len(ch_names) != eeg_parsed.shape[0]:
                        raise ValueError("Channel-name count does not match EEG channel count.")
                
                except (KeyError, FileNotFoundError, ValueError, TypeError) as e:
                    print(f"Warning: {e}. Using default channel names.")
                    ch_names = [f"Ch{i}" for i in range(eeg_parsed.shape[0])]


                info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types="eeg",)
                info["description"] = str(Validation.DATASET_INFO[dataset])
                
                eeg_parsed = convert_unit(eeg_parsed)
                
                eeg_parsed = mne.io.RawArray(eeg_parsed, info)
    
            else:
                raise TypeError(f"Cannot convert {type(eeg_parsed).__name__} to RawEDF.")
    
        case "ndarray":
            if isinstance(eeg_parsed, np.ndarray):
                eeg_parsed = convert_unit(eeg_parsed)
                pass

            elif isinstance(eeg_parsed, mne.io.BaseRaw):
                eeg_parsed = eeg_parsed.get_data()
                eeg_parsed = convert_unit(eeg_parsed)
                
            elif isinstance(eeg_parsed, pd.DataFrame):
                eeg_parsed = eeg_parsed.to_numpy()
                eeg_parsed = convert_unit(eeg_parsed)
            else:
                raise TypeError(f"Cannot convert {type(eeg_parsed).__name__} to ndarray.")
    
        case "DataFrame":
            if isinstance(eeg_parsed, pd.DataFrame):
                eeg_parsed = convert_unit(eeg_parsed)
                pass
    
            elif isinstance(eeg_parsed, mne.io.BaseRaw):
                eeg_parsed = eeg_parsed.get_data()
                eeg_parsed = pd.DataFrame(convert_unit(eeg_parsed))
    
            elif isinstance(eeg_parsed, np.ndarray):
                eeg_parsed = convert_unit(eeg_parsed)
                eeg_parsed = pd.DataFrame(eeg_parsed)
    
            else:
                raise TypeError(f"Cannot convert {type(eeg_parsed).__name__} to DataFrame.")
    
        case _:
            raise ValueError(f"Unsupported return_type: {return_type!r}. "
                             "Expected 'RawEDF', 'ndarray', or 'DataFrame'.")

    return eeg_parsed, attachment, path_raw_dataset

def read_mat_trial_labels(dataset, identifier):
    """Read original MAT trial codes without loading the signal array."""
    subject = utils_basic_reading.get_first_number(identifier)
    session = utils_basic_reading.get_last_number(identifier)
    path = PathDefinition.retrive_raw_dataset(dataset, subject, session)
    return loadmat(path, variable_names=["label"])["label"].ravel()


# %% Read Converted EEG/fif/gz
def read_eeg_converted(dataset, identifier, file_stage, verbose=False):
    # Valide and normalize inputs
    dataset = Validation.validate_dataset(dataset)
    identifier = Validation.validate_identifier(identifier)
    file_stage = Validation.validate_file_stages(file_stage)

    path_folder = PathDefinition.retrieve_path(file_stage, dataset)
    path_file = os.path.join(path_folder, f"{identifier}_eeg.fif.gz")
    
    try:
        raw_data = mne.io.read_raw_fif(path_file, preload=True, verbose=verbose)
    except FileNotFoundError:
        raise FileNotFoundError(f"File not found: {path_file}. Check the path and file existence.")
    
    return raw_data, path_file

# %% Read Decomposed EEG/fif/gz
# revise here
def read_eeg_decomposed(dataset, identifier, band="joint", verbose=False, return_type="RawEDF"):
    # Valide and normalize inputs
    dataset = Validation.validate_dataset(dataset)
    identifier = Validation.validate_identifier(identifier)
    band = Validation.validate_bands(band)
    
    def retrieve_band(identifier, band, return_type):
        _identifier = "_".join([identifier, band])
        
        path_folder = PathDefinition.retrieve_path("eeg_decomposed", dataset)
        path_file = os.path.join(path_folder, f"{_identifier}_eeg.fif.gz")
        
        try:
            raw_data = mne.io.read_raw_fif(path_file, preload=True, verbose=verbose)
        except FileNotFoundError:
            raise FileNotFoundError(f"File not found: {path_file}. Check the path and file existence.")
        
        match return_type:
            case "RawEDF":
                eeg_data = raw_data.copy()
            case "ndarray":
                eeg_data = raw_data.get_data().copy()
            case "DataFrame":
                eeg_data = pd.DataFrame(raw_data.get_data(), index=raw_data.ch_names).copy()
                
        return eeg_data, path_file
        
    if band != "joint":
        raw_data, path_file = retrieve_band(identifier, band, return_type)
        return raw_data, path_file
    
    elif band == "joint":
        dict_eeg_decomposed = {}
        for _band in DefinationEEGBands.retrieve_by_dataset(dataset):
            raw_data, path_file = retrieve_band(identifier, _band, return_type)
            dict_eeg_decomposed.update({_band: raw_data})
                
        return dict_eeg_decomposed, path_file

# %% Example Usage
if __name__ == '__main__':
    # EEG from raw dataset
    dataset_sample = "seed" # "seed", "deap",  "dreamer"
    identifier_sample = "sub1ex1"
    
    raw_seed_sample, _ = read_eeg_raw_dataset(dataset_sample, identifier_sample)
    raw_seed_sample_, labels, _ = read_eeg_raw_dataset_and_parse(dataset_sample, identifier_sample, return_type="RawEDF")

    # Converted EEG; Preprocessed EEG
    raw_converted_seed_sample, _ = read_eeg_converted(dataset_sample, identifier_sample, "eeg_converted")
    raw_preprocessed_seed_sample, _ = read_eeg_converted(dataset_sample, identifier_sample, "eeg_preprocessed")
    
    # Decomposed EEG
    decomposed_sample, _ = read_eeg_decomposed(dataset_sample, identifier_sample, return_type="RawEDF")
    eeg_decomposed_sample_a = decomposed_sample["alpha"]
    eeg_decomposed_sample_b = decomposed_sample["beta"]
    eeg_decomposed_sample_g = decomposed_sample["gamma"]
    
    # Plotting
    raw_seed_sample_.plot()
    raw_converted_seed_sample.plot()
    raw_preprocessed_seed_sample.plot()
    
    eeg_decomposed_sample_a.plot()
    eeg_decomposed_sample_b.plot()
    eeg_decomposed_sample_g.plot()
    