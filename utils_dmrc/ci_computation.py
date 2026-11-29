# -*- coding: utf-8 -*-
"""
Created on Sun Feb 16 23:43:14 2025

@author: 18307
"""

from pathlib import Path

import numpy as np
import pandas as pd
import scipy.signal
from scipy.stats import f_oneway

from utils import utils_eeg_loading
from utils.utils_feature_loading import read_recording_labels
from utils.tool_read_params_save_xlsx import _write_sheet
from utils.utils_validation import PathDefinition, Validation
from utils_advanced.electrode_distribution_translation import read_electrode_distribution

from utils_dmrc.feature_workflow import read_seed_labels

# %% Preprocessing
def downsample_mean(data, factor):
    channels, points = data.shape
    truncated_length = points - (points % factor)  
    data_trimmed = data[:, :truncated_length]
    data_downsampled = data_trimmed.reshape(channels, -1, factor).mean(axis=2)
    return data_downsampled

def downsample_decimate(data, factor):
    return scipy.signal.decimate(data, factor, axis=1, ftype='fir', zero_phase=True)

def up_sampling(data, factor):
    new_length = len(data) * factor
    data_upsampled = scipy.signal.resample(data, new_length)
    return data_upsampled

def min_max_normalize(arr):
    return (arr - np.min(arr)) / (np.max(arr) - np.min(arr))

# %% Feature Computation
# Mutual Information
from dtaidistance import dtw
def compute_dtw(x, y):
    return dtw.distance(x, y)

from scipy.stats import pearsonr
def compute_pcc(x, y):
    r, _ = pearsonr(x, y)
    return r

from scipy.stats import spearmanr
def compute_sc(x, y):
    r, _ = spearmanr(x, y)
    return r

from scipy.signal import correlate
def compute_cc(x, y):
    """最大归一化交叉相关，忽略滞后信息"""
    x = (x - np.mean(x)) / (np.std(x) + 1e-8)
    y = (y - np.mean(y)) / (np.std(y) + 1e-8)
    corr = correlate(x, y, mode='full')
    max_corr = np.max(np.abs(corr)) / len(x)
    return max_corr

def compute_mi(x, y):
    """ Fast mutual information computation using histogram method. """
    hist_2d, _, _ = np.histogram2d(x, y, bins=5)
    pxy = hist_2d / np.sum(hist_2d)
    px = np.sum(pxy, axis=1)
    py = np.sum(pxy, axis=0)
    px_py = np.outer(px, py)
    nonzero = pxy > 0  # Avoid log(0)
    return np.sum(pxy[nonzero] * np.log(pxy[nonzero] / px_py[nonzero]))

# A-NOVA
def compute_anova(x, y):
    f_stat, p_value = f_oneway(x, y)
    return f_stat, p_value

# %% Channel Importance Computation
def compute_channel_importances(xs, y, method):
    method = method.lower()
    SUPPORTED = ['mi', 'a-nova', 'pcc', 'sc', 'dtw', 'cc']
    if method not in SUPPORTED:
        raise ValueError(f"method must be one of {SUPPORTED}, got '{method}'")
        
    importance_scores = []
    for x in xs:
        if method == 'mi':
            feature = compute_mi(x, y)
        elif method == 'a-nova':
            f_stat, p_val = compute_anova(x, y)
            feature = f_stat
        elif method == 'pcc':
            feature = compute_pcc(x, y)
        elif method == 'sc':
            feature = compute_sc(x, y)
        elif method == 'dtw':
            feature = compute_dtw(x, y)
        elif method == 'cc':
            feature = compute_cc(x, y)
        else:
            feature = np.nan
        importance_scores.append(feature)
        
    return importance_scores

# %% Mean Channel Importances
def compute_mean_channel_importances(samples, electrodes=None, *, align_method='upsampling', method='mi'):
    """Average channel importance scores across (EEG, labels) pairs.

    Each EEG array has shape (channels, points), with the same channel order
    across samples. Labels may vary per sample and are flattened to 1D.
    Return the raw and per-sample normalized means as arrays, or as
    DataFrames with electrode labels when electrodes is provided.
    """
    align_method = align_method.lower()
    if align_method not in ('upsampling', 'downsampling'):
        raise ValueError(f"Unknown align_method: {align_method}")

    method = method.lower()
    importance_list = []
    normalized_importance_list = []
    for eeg, labels in samples:
        eeg = np.asarray(eeg)
        labels = np.asarray(labels).ravel()
        if eeg.ndim != 2 or eeg.size == 0 or labels.size == 0:
            raise ValueError("Each sample needs nonempty EEG (channels, points) and labels.")

        points = eeg.shape[1]
        if points != labels.size:
            if align_method == 'upsampling':
                labels = scipy.signal.resample(labels, points)
            else:
                factor, remainder = divmod(points, labels.size)
                if factor > 1 and remainder == 0:
                    eeg = downsample_decimate(eeg, factor)
                else:
                    eeg = scipy.signal.resample(eeg, labels.size, axis=1)

        scores = compute_channel_importances(eeg, labels, method)
        normalized_scores = min_max_normalize(scores)
        
        importance_list.append(scores)
        normalized_importance_list.append(normalized_scores)

    if not importance_list:
        raise ValueError("At least one EEG and labels pair is required.")

    importance_mean = np.mean(np.stack(importance_list), axis=0)
    normalized_importance_mean = np.mean(np.stack(normalized_importance_list), axis=0)

    if electrodes is not None:
        return (
            pd.DataFrame({'electrodes': electrodes, method: importance_mean}),
            pd.DataFrame({'electrodes': electrodes, method: normalized_importance_mean}),
        )

    return importance_mean, normalized_importance_mean

# %% Sample usage
def compute_and_save_ci(dataset, identifier_1="sub1ex1", identifier_2="sub3ex1", *,
                        measurement="mi", output_folder=None):
    """Export normalized CI averaged over the inclusive subject and session ranges."""
    dataset = Validation.validate_dataset(dataset)
    if dataset not in ("seed", "dreamer", "yi2014"):
        raise ValueError("Channel importance export supports SEED, DREAMER, and Yi2014.")

    first = Validation.IDENTIFIER_PATTERN.fullmatch(identifier_1)
    last = Validation.IDENTIFIER_PATTERN.fullmatch(identifier_2)
    if not first or not last:
        raise ValueError("Recording identifiers must use the form sub<number>ex<number>.")
    first_subject, last_subject = int(first["subject"]), int(last["subject"])
    first_session, last_session = int(first["experiment"]), int(last["experiment"])
    if not 1 <= first_subject <= last_subject or not 1 <= first_session <= last_session:
        raise ValueError("Expected nonempty ascending subject and session ranges.")
    if dataset != "seed" and (first_session, last_session) != (1, 1):
        raise ValueError(f"{dataset} recordings must use session ex1.")

    electrodes = read_electrode_distribution(dataset)["channel"]
    measurement = measurement.lower()

    def load_recordings():
        for subject in range(first_subject, last_subject + 1):
            for session in range(first_session, last_session + 1):
                identifier = f"sub{subject}ex{session}"
                print(f"Evaluating {dataset} {identifier}...")
                eeg, labels, _ = utils_eeg_loading.read_eeg_raw_dataset_and_parse(dataset, identifier)
                if dataset == "dreamer":
                    labels = read_recording_labels(dataset, identifier)["valence"]
                elif dataset == "seed":
                    try:
                        labels = read_recording_labels(dataset, identifier)["valence"]
                    except FileNotFoundError:
                        labels = read_seed_labels()["valence"]
                yield eeg, labels

    _, ci_list = compute_mean_channel_importances(
        load_recordings(), electrodes=electrodes, method=measurement
    )

    if output_folder is None:
        project = Path(PathDefinition.ROOT["code"]) / "modeling_vce_residual"
        output_folder = project / "channel_importances"
    workbook = Path(output_folder) / f"channel_importances_{dataset}.xlsx"
    sheet = f"{measurement}_sub{first_subject}ex{first_session}_sub{last_subject}ex{last_session}"
    scores = ci_list.rename(columns={"electrodes": "labels", measurement: "ams"})
    _write_sheet(scores, workbook, sheet)
    print(f"Saved {len(scores)} channel importance scores to {workbook} ({sheet}).")
    return scores, workbook, sheet


if __name__ == "__main__":
    # compute_and_save_ci("yi2014", "sub1ex1", "sub3ex1")
    compute_and_save_ci("seed", "sub1ex1", "sub5ex3")
