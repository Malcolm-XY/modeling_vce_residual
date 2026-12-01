# -*- coding: utf-8 -*-
"""
Created on Wed Dec 17 13:32:51 2025

@author: 18307
"""
import time
from itertools import product
from numbers import Integral
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import mne
import numpy as np
import pandas as pd
from scipy import signal

import feature_engineering
from utils import utils_basic_reading, utils_eeg_loading, utils_visualization
from utils.utils_preprocessing import DefinationEEGBands
from utils.utils_validation import PathDefinition, Validation


_FILTERS = {
    "surface_laplacian_filtering": ("Filtered_SLFed_EEG", "functional_connectivity_csd"),
    "spatio_spectral_decomposition": ("Filtered_SSDed_EEG", "functional_connectivity_ssd"),
    "none": ("Filtered_EEG", None),
}
_FILTER_ALIASES = {
    "slf": "surface_laplacian_filtering",
    "ssd": "spatio_spectral_decomposition",
    "no": "none",
    "false": "none",
    "0": "none",
}


def _filter_method(method):
    method = "none" if method is None else method.lower()
    return Validation._validate(_FILTER_ALIASES.get(method, method), _FILTERS, "filter method")


def _frequency_bands(dataset):
    if dataset == "seed":
        # Preserve the frequency range used by existing SEED SLF/SSD outputs.
        return DefinationEEGBands.retrieve("classical")
    return DefinationEEGBands.retrieve_by_dataset(dataset)


def _requested_bands(dataset, band):
    band = Validation.validate_bands(band)
    available = _frequency_bands(dataset)
    if band == "joint":
        return tuple(name for name in ("alpha", "beta", "gamma", "delta", "theta") if name in available)
    if band not in available:
        raise ValueError(f"{dataset} does not define the {band} band.")
    return (band,)


def _recordings(dataset, subjects, experiments):
    max_session = Validation.DATASET_INFO[dataset]["session_count"]
    subjects = tuple(subjects)
    experiments = (1,) if experiments is None else tuple(experiments)
    if not subjects or not experiments:
        raise ValueError("Select at least one subject and one session.")
    if any(not isinstance(subject, Integral) or subject < 1 for subject in subjects):
        raise ValueError("Subject indices must be positive integers.")
    if any(not isinstance(session, Integral) or not 1 <= session <= max_session for session in experiments):
        raise ValueError(f"{dataset} sessions must be between 1 and {max_session}.")
    return [f"sub{subject}ex{session}" for subject, session in product(subjects, experiments)]


def _recording_identifier(dataset, identifier):
    identifier = identifier.lower()
    if dataset == "dreamer" and identifier.startswith("sub") and identifier[3:].isdigit():
        identifier += "ex1"
    elif dataset == "deap" and identifier.startswith("s") and identifier[1:].isdigit():
        identifier = f"sub{int(identifier[1:])}ex1"
    return Validation.validate_identifier(identifier)


def _recording_aliases(dataset, identifier):
    yield identifier
    if dataset == "dreamer" and identifier.endswith("ex1"):
        yield identifier[:-3]


def filter_eeg_and_save_circle(dataset, subject_range, experiment_range=None,
                               verbose=True, save=False, apply_filter='surface_laplacian_filtering',
                               kwargs=None, *, source_stage="dataset"):
    """Filter selected recordings and return the band objects for the last recording."""
    dataset = Validation.validate_dataset(dataset)
    for identifier in _recordings(dataset, subject_range, experiment_range):
        if verbose:
            print(f"Processing: {identifier}.")
        filtered_eeg = filter_eeg_recording(
            dataset, identifier, save=save, verbose=verbose, apply_filter=apply_filter,
            kwargs=kwargs, source_stage=source_stage,
        )
    return filtered_eeg


def filter_eeg_seed(identifier, freq=200, save=False, verbose=True,
                    apply_filter='Surface_Laplacian_Filtering', kwargs=None):
    """Filter one SEED recording using the original entry point."""
    return filter_eeg_recording("seed", identifier, freq=freq, save=save, verbose=verbose,
                                apply_filter=apply_filter, kwargs=kwargs)


def filter_eeg_recording(dataset, identifier, *, freq=None, save=False, verbose=True,
                         apply_filter="surface_laplacian_filtering", kwargs=None,
                         source_stage="dataset"):
    """Filter one recording using the dataset's channel order, bands and trial duration.

    Read the original dataset or an existing eeg_converted/eeg_preprocessed FIF.
    SLF coordinates default to the registered montage and can be supplied via kwargs["dist"].
    """
    dataset = Validation.validate_dataset(dataset)
    identifier = _recording_identifier(dataset, identifier)
    match = Validation.IDENTIFIER_PATTERN.fullmatch(identifier)
    if match is None:
        raise ValueError("Filtering requires a subject and session identifier such as sub1ex1.")
    identifier, = _recordings(dataset, [int(match["subject"])], [int(match["experiment"])])
    method = _filter_method(apply_filter)
    config = Validation.DATASET_INFO[dataset]
    sfreq = Validation.retrive_sampling_rate(dataset)
    if source_stage == "dataset":
        eeg, _, _ = utils_eeg_loading.read_eeg_raw_dataset_and_parse(dataset, identifier)
        channel_names = None
    elif source_stage in ("eeg_converted", "eeg_preprocessed"):
        raw, _ = utils_eeg_loading.read_eeg_converted(dataset, identifier, source_stage)
        eeg = raw.get_data()
        channel_names = raw.ch_names
        if tuple(channel_names) == config.get("legacy_fif_channel_names"):
            channel_names = None
        sfreq = raw.info["sfreq"]
        del raw
    else:
        raise ValueError(f"Unsupported EEG source stage: {source_stage}")

    freq = sfreq if freq is None else freq
    options = dict(kwargs or {})
    montage_path = PathDefinition.ELECTRODE_DISTRIBUTION_FILE.get(dataset, {}).get(len(eeg))
    if montage_path is not None and (channel_names is None or
                                     method == "surface_laplacian_filtering" and options.get("dist") is None):
        montage = utils_basic_reading.read_txt(montage_path, header=True)
        if channel_names is None:
            channel_names = montage["channel"].tolist()
        if method == "surface_laplacian_filtering" and options.get("dist") is None:
            montage = montage.set_index("channel")
            if not montage.index.is_unique or not set(channel_names).issubset(montage.index):
                raise ValueError(f"Electrode coordinates do not match {dataset} channels.")
            options["dist"] = montage.loc[channel_names]

    trial_seconds = config.get("trial_seconds", 0)
    filtered = filter_eeg(
        eeg, freq=freq, verbose=verbose, apply_filter=method, kwargs=options,
        freq_bands=_frequency_bands(dataset), channel_names=channel_names,
        trial_samples=int(trial_seconds * freq) or None,
    )
    if save:
        folder = Path(PathDefinition.DATASET_ROOT[dataset]) / _FILTERS[method][0]
        folder.mkdir(parents=True, exist_ok=True)
        for band, raw in filtered.items():
            path = folder / f"{identifier}_{band}_eeg.fif"
            raw.save(path, fmt="double" if trial_seconds else "single", overwrite=True, verbose=verbose)
            if verbose:
                print(f"Saved {path}")
    return filtered


def filter_eeg(eeg, freq=200, verbose=False, apply_filter='surface_laplacian_filtering', kwargs=None,
               *, freq_bands=None, channel_names=None, trial_samples=None):
    """Apply optional SLF or SSD and return a bandpass-filtered MNE Raw per band."""
    method = _filter_method(apply_filter)
    eeg = np.asarray(eeg, dtype=float)
    if eeg.ndim != 2 or not eeg.size:
        raise ValueError(f"eeg must be a nonempty (n_channels, n_samples) array, got {eeg.shape}")
    if trial_samples is not None and (trial_samples <= 0 or eeg.shape[1] % trial_samples):
        raise ValueError("EEG length must be a whole number of trials.")
    options = dict(kwargs or {})
    if freq_bands is None:
        freq_bands = DefinationEEGBands.retrieve("classical")
    if channel_names is None:
        channel_names = [f"Ch{i}" for i in range(len(eeg))]
    info = mne.create_info(channel_names, freq, ch_types="eeg")

    if method == "surface_laplacian_filtering":
        eeg = surface_laplacian_filtering(eeg, freq, **options)
    options.pop("f_sig", None)

    filtered = {}
    for band, (low, high) in freq_bands.items():
        if not 0 < low < high < freq / 2:
            raise ValueError(f"Invalid {band} band ({low}, {high}) for sampling rate {freq}.")
        data = eeg
        if method == "spatio_spectral_decomposition":
            data, *_ = ssd_filtering(eeg, freq, f_sig=(low, high), trial_samples=trial_samples,
                                     **options)
        if trial_samples is None:
            raw = mne.io.RawArray(data, info, verbose=False).filter(
                low, high, method="fir", phase="zero-double", verbose="ERROR"
            )
        else:
            trials = data.reshape(len(data), -1, trial_samples)
            trials = mne.filter.filter_data(trials, freq, low, high, method="fir",
                                            phase="zero-double", verbose="ERROR")
            raw = mne.io.RawArray(trials.reshape(data.shape), info, verbose=False)
        filtered[band.capitalize()] = raw
        if verbose:
            print(f"{band.capitalize()} band filtered: {low}–{high} Hz")
    return filtered


def surface_laplacian_filtering(eeg_data, sampling_rate, dist=None, m=4, _lambda=1e-4):
    """
    Surface Laplacian Filtering (Spherical Spline, Perrin-style).

    Parameters
    ----------
    eeg_data : np.ndarray
        EEG data, shape (channels, time_samples).
    sampling_rate : float
        Sampling rate in Hz. (Not used by SLF; kept for pipeline compatibility.)
    m : int
        Spline order / smoothness parameter. Typical: 3~5 (often 4).
    _lambda : float
        Regularization parameter for numerical stability. Typical: 1e-5 ~ 1e-3.
    dist : mapping or pandas.DataFrame
        Cartesian x, y and z coordinates in EEG channel order.

    Returns
    -------
    eeg_data_filtered : np.ndarray
        Surface Laplacian (spatial second derivative) of EEG, shape (channels, time_samples).
    """
    eeg_data = np.asarray(eeg_data, dtype=float)
    if eeg_data.ndim != 2:
        raise ValueError(f"eeg_data must be 2D (channels, time_samples), got shape {eeg_data.shape}")
    if dist is None:
        raise ValueError("SLF requires electrode coordinates in dist.")

    n_ch = eeg_data.shape[0]
    axes = [np.asarray(dist[axis], dtype=float).ravel() for axis in ("x", "y", "z")]
    if any(len(axis) != n_ch for axis in axes):
        raise ValueError(f"SLF requires one electrode coordinate per EEG channel ({n_ch}).")

    coordinates = np.stack(axes, axis=1)
    radii = np.linalg.norm(coordinates, axis=1)
    if not np.isfinite(radii).all() or np.any(radii == 0):
        raise ValueError("Electrode coordinates must have finite, nonzero lengths.")
    U = coordinates / radii[:, None]

    # ---- compute cosine of inter-electrode angles: cos(gamma_ij) ----
    # cos(gamma_ij) = u_i · u_j for unit vectors u_i
    cosang = U @ U.T
    cosang = np.clip(cosang, -1.0, 1.0)

    # ---- build spherical spline kernels G (potential) and H (surface Laplacian) ----
    # Series truncation (trade-off accuracy vs speed). Common choices: 20~100.
    n_terms = max(20, min(100, 2 * n_ch))  # adaptive but bounded

    # Legendre recursion P_n(cosang)
    # P_0 = 1, P_1 = x, P_{n} = ((2n-1)x P_{n-1} - (n-1)P_{n-2})/n
    P_nm2 = np.ones_like(cosang)        # P_0
    P_nm1 = cosang.copy()               # P_1

    G = np.zeros((n_ch, n_ch), dtype=float)
    H = np.zeros((n_ch, n_ch), dtype=float)

    # Perrin-style coefficients
    # G_ij = Σ_{n=1..N} (2n+1) / [n^m (n+1)^m] * P_n(cosγ)
    # H_ij = -Σ_{n=1..N} (2n+1) * n(n+1) / [n^m (n+1)^m] * P_n(cosγ)
    # (r is assumed 1 after normalization; otherwise divide H by r^2)
    for n in range(1, n_terms + 1):
        if n == 1:
            Pn = P_nm1
        else:
            Pn = ((2 * n - 1) * cosang * P_nm1 - (n - 1) * P_nm2) / n
            P_nm2, P_nm1 = P_nm1, Pn

        denom = (n ** m) * ((n + 1) ** m)
        cG = (2 * n + 1) / denom
        cH = - (2 * n + 1) * (n * (n + 1)) / denom

        G += cG * Pn
        H += cH * Pn

    # Regularization: add lambda*I to G
    G_reg = G + float(_lambda) * np.eye(n_ch, dtype=float)

    # Solve the reference-free system once for the channel transform.
    # Applying it to the recording avoids a solve with one column per sample.
    ones = np.ones((n_ch, 1), dtype=float)
    K = np.block([
        [G_reg, ones],
        [ones.T, np.zeros((1, 1), dtype=float)]
    ])  # (n_ch+1, n_ch+1)

    rhs = np.vstack([np.eye(n_ch), np.zeros((1, n_ch))])

    try:
        sol = np.linalg.solve(K, rhs)
    except np.linalg.LinAlgError:
        # fallback (more stable but slower)
        sol = np.linalg.lstsq(K, rhs, rcond=None)[0]

    return (H @ sol[:n_ch]) @ eeg_data

def ssd_filtering(eeg_data, sampling_rate,
                  f_sig=(8.0, 12.0), gap=1.0, bw_noise=2.0, n_components=6, filt_order=4,
                  cov_reg=1e-3, *, trial_samples=None):
    """
    SSD (Spatio-Spectral Decomposition) for EEG data.

    Parameters
    ----------
    eeg_data : np.ndarray
        Shape (channels, time_samples).
    sampling_rate : float
        Sampling rate (Hz).
    f_sig : tuple
        Target band (f1, f2).
    gap : float
        Gap between signal band and noise bands (Hz).
    bw_noise : float
        Bandwidth of each noise flank (Hz).
    n_components : int
        Number of SSD components to return.
    filt_order : int
        Butterworth order.
    cov_reg : float
        Covariance regularization strength.

    trial_samples : int or None
        Filter each trial independently before estimating the covariance matrices.

    Returns
    -------
    eeg_data_filtered : np.ndarray
        Reconstructed signal in the original channel order.
    S : np.ndarray
        SSD components, shape (n_components, time_samples).
    W : np.ndarray
        Spatial filters, shape (channels, n_components).
    A : np.ndarray
        Spatial patterns (activation maps), shape (channels, n_components).
    evals : np.ndarray
        Generalized eigenvalues, shape (channels,).
    meta : dict
        bands, etc.
    """
    def _sanitize_band(band, fs, fmin=0.1, margin=1e-6):
        """Clip band into (0, fs/2) and ensure low < high."""
        low, high = band
        nyq = fs / 2.0
        low = max(fmin, float(low))
        high = min(nyq - fmin, float(high))  # 留一点余量避免贴边
        if not (low + margin < high):
            return None
        return (low, high)

    def _bandpass_filtfilt(X, fs, band, order=4):
        band = _sanitize_band(band, fs)
        if band is None:
            return None
        low, high = band
        b, a = signal.butter(order, [low, high], btype="bandpass", fs=fs)
        data = X if trial_samples is None else X.reshape(X.shape[0], -1, trial_samples)
        return signal.filtfilt(b, a, data, axis=-1).reshape(X.shape)

    def _covariance(X, reg=0.0):
        """
        Sample covariance for X: (channels, time).
        reg: add reg * trace(C)/C * I for scale-aware regularization.
        """
        Xc = X - X.mean(axis=1, keepdims=True)
        C = (Xc @ Xc.T) / max(Xc.shape[1] - 1, 1)
        if reg and reg > 0:
            C = C + (reg * np.trace(C) / C.shape[0]) * np.eye(C.shape[0])
        return C


    def _ged(Cs, Cn):
        """
        Solve Cs w = lambda Cn w.
        Returns eigenvalues (desc) and eigenvectors.
        """
        # Whiten Cn: Cn = U diag(d) U^T
        d, U = np.linalg.eigh(Cn)
        eps = 1e-12
        d = np.maximum(d, eps)
        Wn = U @ np.diag(1.0 / np.sqrt(d)) @ U.T  # whitening matrix

        M = Wn @ Cs @ Wn.T
        evals, evecs = np.linalg.eigh(M)
        idx = np.argsort(evals)[::-1]
        evals = evals[idx]
        evecs = evecs[:, idx]

        # back-project to original space
        W = Wn.T @ evecs
        return evals, W
    
    X = np.asarray(eeg_data, dtype=float)
    if X.ndim != 2:
        raise ValueError(f"eeg_data must be (channels, time), got {X.shape}")
    C = X.shape[0]

    f1, f2 = f_sig
    noise_left = (max(0.1, f1 - gap - bw_noise), max(0.1, f1 - gap))
    noise_right = (f2 + gap, f2 + gap + bw_noise)

    noise_left_raw  = (f1 - gap - bw_noise, f1 - gap)
    noise_right_raw = (f2 + gap, f2 + gap + bw_noise)
    
    Xs  = _bandpass_filtfilt(X, sampling_rate, f_sig, order=filt_order)
    Xn1 = _bandpass_filtfilt(X, sampling_rate, noise_left_raw, order=filt_order)
    Xn2 = _bandpass_filtfilt(X, sampling_rate, noise_right_raw, order=filt_order)
    
    if Xs is None:
        raise ValueError(f"Signal band {f_sig} invalid for fs={sampling_rate}")
    
    Cs = _covariance(Xs, reg=cov_reg)
    
    # 允许单侧噪声
    noise_covs = []
    if Xn1 is not None:
        noise_covs.append(_covariance(Xn1, reg=cov_reg))
    if Xn2 is not None:
        noise_covs.append(_covariance(Xn2, reg=cov_reg))
    
    if len(noise_covs) == 0:
        raise ValueError(
            f"Both noise flanks invalid for f_sig={f_sig} with gap={gap}, bw_noise={bw_noise}, fs={sampling_rate}"
        )
    
    Cn = sum(noise_covs) / len(noise_covs)

    evals, W_full = _ged(Cs, Cn)

    k = min(n_components, C)
    W = W_full[:, :k]
    S = W.T @ X

    # Spatial patterns: A = inv(W)^T for square W; for rectangular use pseudo-inverse
    WinvT = np.linalg.pinv(W).T
    A = WinvT  # (channels, k)

    meta = {
        "f_sig": f_sig,
        "noise_left": noise_left,
        "noise_right": noise_right,
        "gap": gap,
        "bw_noise": bw_noise,
        "filt_order": filt_order,
        "cov_reg": cov_reg,
    }
    
    # Reconstruct channel EEG
    eeg_data_filtered = A @ S  # (channels, time)
    
    return eeg_data_filtered, S, W, A, evals, meta

# %% Functional Networks
def read_eeg_filtered(dataset, identifier, freq_band='joint', object_type='pandas_dataframe',
                      folder_name='Filtered_SLFed_EEG'):
    """Read one band or a dictionary of the dataset's bands from filtered FIF files."""
    dataset = Validation.validate_dataset(dataset)
    identifier = _recording_identifier(dataset, identifier)
    bands = _requested_bands(dataset, freq_band)
    object_type = Validation._validate(
        object_type.lower(), ("pandas_dataframe", "numpy_array", "mne", "fif"), "object type"
    )
    folder = Path(PathDefinition.DATASET_ROOT[dataset]) / folder_name

    def load_band(band):
        candidates = [folder / f"{name}_{spelling}_eeg.fif"
                      for name in _recording_aliases(dataset, identifier)
                      for spelling in (band, band.capitalize())]
        path = next((path for path in candidates if path.is_file()), candidates[0])
        raw = utils_basic_reading.read_fif(path)
        if object_type == "pandas_dataframe":
            return pd.DataFrame(raw.get_data(), index=raw.ch_names)
        if object_type == "numpy_array":
            return raw.get_data()
        return raw

    if freq_band.lower() == "joint":
        return {band: load_band(band) for band in bands}
    return load_band(bands[0])


_FILTERED_FEATURE_TYPES = {
    "functional_connectivity": "functional_connectivity",
    "functional connectivity_slf": "functional_connectivity_csd",
    "functional_connectivity_slfed": "functional_connectivity_csd",
    "functional_connectivity_ssded": "functional_connectivity_ssd",
    "functional_connectivity_csd": "functional_connectivity_csd",
    "functional_connectivity_ssd": "functional_connectivity_ssd",
}


def _filtered_feature_directory(dataset, feature, folder_name, file_type=".h5"):
    dataset = Validation.validate_dataset(dataset)
    feature = Validation.validate_feature(feature)
    if file_type not in (".h5", ".mat"):
        raise ValueError(f"Unsupported feature file type: {file_type}")
    stage = Validation._validate(folder_name.lower(), _FILTERED_FEATURE_TYPES, "feature folder")
    return Path(PathDefinition.DATASET_ROOT[dataset]) / _FILTERED_FEATURE_TYPES[stage] / f"{feature}_{file_type[1:]}"


def read_fcs(dataset, identifier, feature, band='joint', file_type='.h5',
             folder_name='functional connectivity_slf', *, with_metadata=False):
    """Read filtered connectivity and, for HDF5, optionally its recording metadata."""
    dataset = Validation.validate_dataset(dataset)
    folder = _filtered_feature_directory(dataset, feature, folder_name, file_type)
    identifier = _recording_identifier(dataset, identifier)
    paths = [folder / f"{name}{file_type}" for name in _recording_aliases(dataset, identifier)]
    path = next((path for path in paths if path.is_file()), paths[0])
    band = Validation.validate_bands(band)
    if file_type == ".h5":
        with h5py.File(path, "r") as file:
            if band == "joint":
                data = {name: file[name][()] for name in file}
            else:
                data = file[band][()] if band in file else {}
            return (data, dict(file.attrs)) if with_metadata else data
    if with_metadata:
        raise ValueError("Reading connectivity metadata requires an HDF5 file.")
    data = utils_basic_reading.load_file(path)
    return data if band == "joint" else data.get(band, {})


def _average_identifier(dataset, subjects, experiments):
    for values in (subjects, experiments):
        if not values or tuple(range(values[0], values[-1] + 1)) != values:
            raise ValueError("Average filenames require contiguous ascending subject and session ranges.")
    records = _recordings(dataset, subjects, experiments)
    return f"avg_{records[0]}_{records[-1]}"


def read_fcs_global_average(dataset, feature, band='joint', sub_range=None,
                            folder_name='functional connectivity_slf', *, experiment_range=None):
    """Read an average for the selected range, defaulting to all registered recordings."""
    dataset = Validation.validate_dataset(dataset)
    config = Validation.DATASET_INFO[dataset]
    subjects = tuple(range(1, config["subject_count"] + 1) if sub_range is None else sub_range)
    sessions = tuple(range(1, config["session_count"] + 1) if experiment_range is None else experiment_range)
    identifier = _average_identifier(dataset, subjects, sessions)
    folder = _filtered_feature_directory(dataset, feature, folder_name)
    path = folder / f"{identifier}.h5"

    if (not path.is_file() and dataset == "seed" and subjects[0] == 1
            and sessions == tuple(range(1, config["session_count"] + 1))):
        last = subjects[-1]
        for name in (f"global_averaged_{last}_15.h5", f"global_averaged_{last}_15_.h5"):
            if (folder / name).is_file():
                path = folder / name
                break

    band = Validation.validate_bands(band)
    data = utils_basic_reading.read_hdf5(path)
    return data if band == "joint" else data.get(band, {})


def save_results(dataset, feature, identifier, data, folder_name='functional connectivity_slf',
                 *, metadata=None):
    folder = _filtered_feature_directory(dataset, feature, folder_name)
    folder.mkdir(parents=True, exist_ok=True)
    bands = data if isinstance(data, dict) else {"connectivity": data}
    output = folder / f"{identifier}.h5"
    with TemporaryDirectory(dir=folder) as staging:
        temporary = Path(staging) / output.name
        with h5py.File(temporary, "w") as file:
            for band, matrix in bands.items():
                file.create_dataset(band, data=matrix, compression="gzip")
            if metadata:
                file.attrs.update(metadata)
        # Windows scanners can briefly hold the HDF5 file after it closes.
        for delay in (0.125, 0.25, 0.5, 1, 2, 4, None):
            try:
                temporary.replace(output)
                break
            except PermissionError as error:
                if delay is None or getattr(error, "winerror", None) not in (32, 33):
                    raise
                time.sleep(delay)


def _connectivity_folders(method):
    eeg_folder, feature_folder = _FILTERS[_filter_method(method)]
    if feature_folder is None:
        raise ValueError("Filtered connectivity requires SLF or SSD.")
    return eeg_folder, feature_folder


# Keep the original calculator aliases available to callers.
compute_corr_matrices = feature_engineering.compute_pcc_matrices
compute_plv_matrices = feature_engineering.compute_plv_matrices


def fc_matrices_circle_vc_filtered(dataset, subject_range=range(1, 2), experiment_range=range(1, 2),
                                   feature='pcc', band='joint', method='surface_laplacian_filtering',
                                   save=False, verbose=True, *, source_stage=None):
    """Compute one-second connectivity from filtered FIFs or filter a source stage in memory."""
    dataset = Validation.validate_dataset(dataset)
    feature = Validation.validate_feature(feature)
    bands = _requested_bands(dataset, band)
    joint = band.lower() == "joint"
    eeg_folder, feature_folder = _connectivity_folders(method)
    if feature == "pcc":
        calculate = compute_corr_matrices
    elif feature == "plv":
        calculate = compute_plv_matrices
    else:
        calculate = getattr(feature_engineering, f"compute_{feature}_matrices")
    config = Validation.DATASET_INFO[dataset]
    trial_seconds = config.get("trial_seconds")

    results = {}
    for identifier in _recordings(dataset, subject_range, experiment_range):
        start_time = time.perf_counter()
        matrices = {}
        metadata = {}
        recording_info = None
        if trial_seconds:
            labels = utils_eeg_loading.read_mat_trial_labels(dataset, identifier)
            classes = config["classes"]
            if not labels.size or not np.isin(labels, list(classes)).all():
                raise ValueError(f"Invalid trial labels for {dataset} {identifier}.")

        filtered = None
        if source_stage is not None:
            filtered = filter_eeg_recording(dataset, identifier, verbose=verbose,
                                            apply_filter=method, source_stage=source_stage)
        for current_band in bands:
            if filtered is None:
                raw = read_eeg_filtered(dataset, identifier, current_band, "mne", eeg_folder)
            else:
                raw = filtered.pop(current_band.capitalize())
            sampling_rate = raw.info["sfreq"]
            band_info = (sampling_rate, raw.ch_names)
            if recording_info is not None and recording_info != band_info:
                raise ValueError(f"Sampling rate or channel order differs across bands for {identifier}.")
            recording_info = band_info
            data = raw.get_data()
            if trial_seconds:
                trial_samples = int(trial_seconds * sampling_rate)
                start, stop = [int(seconds * sampling_rate) for seconds in config["window_interval"]]
                if data.shape[1] != labels.size * trial_samples:
                    raise ValueError(f"Sample count does not match trial labels for {identifier} {current_band}.")
                trials = data.reshape(len(data), labels.size, trial_samples).transpose(1, 0, 2)
                matrix = np.concatenate([
                    calculate(trial[:, start:stop], sampling_rate, verbose=False, visualization=False)
                    for trial in trials
                ])
                if not np.isfinite(matrix).all():
                    raise ValueError(f"Non-finite {feature} values for {identifier} {current_band}.")
                if not metadata:
                    offsets = np.arange(*config["window_interval"])
                    metadata = {
                        "subject_id": utils_basic_reading.get_first_number(identifier),
                        "session_id": utils_basic_reading.get_last_number(identifier),
                        "sampling_rate_hz": sampling_rate,
                        "window_seconds": 1,
                        "class_names": np.asarray(list(classes.values()), dtype=h5py.string_dtype()),
                        "source_class_codes": list(classes),
                        "labels": np.repeat(labels.astype(int), len(offsets)),
                        "trial_ids": np.repeat(np.arange(1, labels.size + 1), len(offsets)),
                        "window_start_seconds": np.tile(offsets, labels.size),
                        "channel_names": np.asarray(raw.ch_names, dtype=h5py.string_dtype()),
                    }
            else:
                matrix = calculate(data, sampling_rate, verbose=verbose, visualization=False)
            matrices[current_band] = matrix
            del raw, data

        if save:
            save_results(dataset, feature, identifier, matrices, feature_folder, metadata=metadata)
        results[identifier] = matrices if joint else matrices[bands[0]]
        if verbose:
            print(f"{identifier} completed in {time.perf_counter() - start_time:.2f} seconds")
    return results


def compute_average_fcs(dataset, subjects=range(1, 2), experiments=range(1, 2),
                        feature='pcc', band='joint', filtering_method='surface_laplacian_filtering',
                        in_file_type='.h5', save=False, verbose=False, visualization=False):
    """Average windows per recording, then weight each recording equally.

    Use filtering_method=None to read the standard functional connectivity stage.
    """
    dataset = Validation.validate_dataset(dataset)
    feature = Validation.validate_feature(feature)
    bands = _requested_bands(dataset, band)
    band = band.lower()
    if filtering_method is None:
        folder_name = "functional_connectivity"
    else:
        _, folder_name = _connectivity_folders(filtering_method)
    subjects, experiments = tuple(subjects), tuple(experiments)
    identifiers = _recordings(dataset, subjects, experiments)
    if save:
        output_id = _average_identifier(dataset, subjects, experiments)

    by_band = {}
    for identifier in identifiers:
        if verbose:
            print(f"Processing: {identifier}")
        data = read_fcs(dataset, identifier, feature, band, in_file_type, folder_name)
        if band != "joint":
            data = {band: data}
        available = [name for name in bands if name in data]
        if not available or (by_band and set(available) != set(by_band)):
            raise ValueError(f"Missing or inconsistent connectivity bands for {identifier}: {available}.")
        for name in available:
            matrix = np.asarray(data[name])
            if matrix.ndim == 2 and matrix.shape[0] == matrix.shape[1] and matrix.size:
                average = matrix
            elif matrix.ndim == 3 and matrix.shape[1] == matrix.shape[2] and matrix.size:
                average = matrix.mean(axis=0)
            else:
                raise ValueError(f"Invalid connectivity shape for {identifier} {name}: {matrix.shape}.")
            if not np.isfinite(average).all():
                raise ValueError(f"Non-finite connectivity average for {identifier} {name}.")
            by_band.setdefault(name, []).append(average)

    averaged = {name: np.mean(values, axis=0) for name, values in by_band.items()}
    if visualization:
        for matrix in averaged.values():
            utils_visualization.draw_projection(matrix)
    if save:
        save_results(dataset, feature, output_id, averaged, folder_name)
        if verbose:
            folder = _filtered_feature_directory(dataset, feature, folder_name)
            print(f"Saved {folder / (output_id + '.h5')}")
    return averaged, by_band


def compute_yi2014_averages(subjects=None):
    """Save PCC and PLV averages for a Yi2014 subject range across all three stages."""
    dataset = "yi2014"
    if subjects is None:
        subjects = range(1, Validation.DATASET_INFO[dataset]["subject_count"] + 1)
    subjects = tuple(subjects)
    for method in (None, "ssd", "slf"):
        for feature in ("pcc", "plv"):
            compute_average_fcs(dataset, subjects, (1,), feature=feature,
                                filtering_method=method, save=True, verbose=True)


def main():
    """Save Yi2014 SSD/CSD PLV connectivity and full and development averages."""
    dataset = "yi2014"
    subjects = range(1, Validation.DATASET_INFO[dataset]["subject_count"] + 1)
    sessions = (1,)

    for method in ("ssd", "slf"):
        for subject in subjects:
            fc_matrices_circle_vc_filtered(
                dataset,
                subject_range=(subject,),
                experiment_range=sessions,
                feature="plv",
                band="joint",
                method=method,
                save=True,
                source_stage="eeg_preprocessed",
            )

    compute_yi2014_averages()
    compute_yi2014_averages(range(1, 4))


if __name__ == "__main__":
    main()
