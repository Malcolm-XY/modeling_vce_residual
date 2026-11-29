# -*- coding: utf-8 -*-
"""
Created on Thu Feb 13 23:15:11 2025

@author: 18307
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import mne

from utils import utils_eeg_loading, utils_preprocessing, utils_visualization
from utils import utils_basic_reading, utils_feature_loading
from utils_advanced.electrode_distribution_translation import read_electrode_distribution
from utils_advanced.label_translation import select_classification_task
from utils.utils_validation import PathDefinition, Validation
from utils_advanced.distance_matric_translation import compute_distance_matrix as compute_electrode_distances
from utils_advanced.feature_engineering import (
    _save_connectivity_record,
    compute_fc_matrices_batch,
    compute_mi_matrices,
    compute_pcc_matrices as compute_corr_matrices,
    compute_pli_matrices,
    compute_plv_matrices,
    compute_wpli_matrices,
)
from utils.utils_translation import insert_idx_manual, normalize_matrix, remove_idx_manual

# %% Filter EEG
def filter_eeg(eeg, freq=128, verbose=False):
    """
    Filter raw EEG data into standard frequency bands using MNE.

    Parameters:
    eeg (numpy.ndarray): Raw EEG data array with shape (n_channels, n_samples).
    freq (int): Sampling frequency of the EEG data. Default is 128 Hz.
    verbose (bool): If True, prints progress messages. Default is False.

    Returns:
    dict:
        A dictionary where keys are frequency band names ("Delta", "Theta", "Alpha", "Beta", "Gamma")
        and values are the corresponding MNE Raw objects filtered to that band.
    """
    # Create MNE info structure and Raw object from the EEG array
    info = mne.create_info(ch_names=[f"Ch{i}" for i in range(eeg.shape[0])], sfreq=freq, ch_types='eeg')
    mne_eeg = mne.io.RawArray(eeg, info)
    
    bands = utils_preprocessing.DefinationEEGBands.retrieve("classical")
    filtered, _ = utils_preprocessing.eeg_decomposition(mne_eeg, bands, verbose=verbose)
    return {band.capitalize(): raw for band, raw in filtered.items()}


def _filter_recording(dataset, recording, freq, verbose, save):
    raw, _, _ = utils_eeg_loading.read_eeg_raw_dataset_and_parse(dataset, recording, "RawEDF")
    if freq != raw.info["sfreq"]:
        raw.resample(freq, verbose=verbose)
    steps = utils_preprocessing.StepsPreprocessing.hang_on
    processed, _ = utils_preprocessing.eeg_preprocessing(raw.copy(), steps, verbose=verbose)
    bands = utils_preprocessing.DefinationEEGBands.retrieve_by_dataset(dataset)
    decomposed, _ = utils_preprocessing.eeg_decomposition(processed, bands, verbose=verbose)
    filtered = {band.capitalize(): data for band, data in decomposed.items()}
    if save:
        base_path = Path(PathDefinition.retrieve_path("eeg_decomposed", dataset))
        base_path.mkdir(parents=True, exist_ok=True)
        for band, data in filtered.items():
            path = base_path / f"{recording}_{band.lower()}_eeg.fif.gz"
            data.save(path, overwrite=True, verbose=verbose)
            if verbose:
                print(f"Saved {band} band filtered EEG to {path}")
    return filtered


def filter_eeg_seed(identifier, freq=200, verbose=True, save=False):
    """Preprocess and decompose one SEED recording."""
    recording = Validation.validate_identifier(identifier)
    return _filter_recording("seed", recording, freq, verbose, save)


def filter_eeg_dreamer(identifier, freq=128, verbose=True, save=False):
    """Preprocess and decompose one DREAMER recording."""
    identifier = f"sub{identifier}" if isinstance(identifier, int) else identifier
    recording = identifier if "ex" in identifier.lower() else f"{identifier}ex1"
    recording = Validation.validate_identifier(recording)
    return _filter_recording("dreamer", recording, freq, verbose, save)


def filter_eeg_and_save_circle(dataset, subject_range, experiment_range=None, verbose=True, save=False):
    dataset = Validation.validate_dataset(dataset).upper()

    if dataset == 'SEED' and subject_range is not None and experiment_range is not None:
        for subject in subject_range:
            for experiment in experiment_range:
                identifier = f'sub{subject}ex{experiment}'
                print(f"Processing: {identifier}.")
                filter_eeg_seed(identifier, verbose=verbose, save=save)
    elif dataset == 'DREAMER' and subject_range is not None and experiment_range is None:
        for subject in subject_range:
            print(f"Processing Subject: {subject}.")
            filter_eeg_dreamer(subject, verbose=verbose, save=save)
    else:
        raise ValueError("Error of unexpected subject or experiment range designation.")

# %% Feature Engineering
def compute_distance_matrix(dataset, projection_params=None, visualize=False, c='blue'):
    if projection_params is None:
        projection_params = {}

    proj_type = projection_params.get('type', '3d_euclidean')
    source = projection_params.get('source', 'auto')
    resolution = projection_params.get('resolution', None)

    dataset = Validation.validate_dataset(dataset)
    if source.lower() == "auto":
        dist = read_electrode_distribution(dataset)
    elif source.lower() == "manual" and dataset in ("seed", "dreamer"):
        channels = Validation.DATASET_INFO[dataset]["channel numbers"]
        folder = Path(PathDefinition.ELECTRODE_DISTRIBUTIONS[dataset])
        filename = f"biosemi64_{channels}_channels_manual_distribution.txt"
        path = folder / filename
        dist = utils_basic_reading.read_txt(path if path.is_file() else folder / "barn" / filename, header=True)
    else:
        raise ValueError(f"{dataset} does not provide a {source} electrode mapping.")
    ch_names = dist['channel']
    metric = {"3d": "euclidean", "3d_euclidean": "euclidean", "3d_spherical": "spherical"}.get(proj_type)
    if metric is None:
        raise ValueError(f"Unsupported projection type: {proj_type}")
    dist_mat = compute_electrode_distances(dist, metric, normalize=False, return_df=False)
    coords2d = dist[["x", "y"]].to_numpy(dtype=float)

    # == 可选栅格图输出 ==
    proj_grid = None
    if resolution is not None:
        H, W = (resolution, resolution) if isinstance(resolution, int) else resolution
        proj_grid = np.zeros((H, W), dtype=np.uint8)

        uv = coords2d.astype(np.float64).copy()
        uv -= np.mean(uv, axis=0)
        scale = np.max(np.abs(uv)) + 1e-6
        uv = 0.5 + uv / (2 * scale)

        ix = np.clip((uv[:, 0] * (W - 1)).round().astype(int), 0, W - 1)
        iy = np.clip((uv[:, 1] * (H - 1)).round().astype(int), 0, H - 1)
        proj_grid[iy, ix] = 1

    # == 可视化 ==
    if visualize:
        # ---- 1. Scatter plot ----
        fig, ax = plt.subplots(figsize=(6, 6), facecolor='white')
        ax.set_facecolor('white')
        ax.scatter(coords2d[:, 0], coords2d[:, 1], c=c, s=30)
        for i, name in enumerate(ch_names):
            ax.text(coords2d[i, 0], coords2d[i, 1], name, fontsize=8, ha='right', va='bottom')
        ax.set_title(f"Projection: {proj_type}", fontsize=12)
        ax.axis('equal')
        ax.grid(True, linestyle='--', color='lightgray', linewidth=0.5)
        plt.tight_layout()
        plt.show()

        # ---- 2. Grid image with cell borders ----
        if proj_grid is not None:
            H, W = proj_grid.shape
            iy, ix = np.nonzero(proj_grid)
        
            fig, ax = plt.subplots(figsize=(5, 5))
            ax.set_facecolor("white")
            ax.scatter(ix, iy, c=c, s=60)  # 点大小可调（建议 s=20~50）
        
            # 网格线
            ax.set_xticks(np.arange(-0.5, W, 1), minor=True)
            ax.set_yticks(np.arange(-0.5, H, 1), minor=True)
            ax.grid(which='minor', color='gray', linestyle='-', linewidth=0.5)
            ax.tick_params(which='minor', size=0)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlim(-0.5, W - 0.5)
            ax.set_ylim(-0.5, H - 0.5)
            ax.invert_yaxis()
            ax.set_title(f"Projection Grid {H}×{W}")
            plt.gca().invert_yaxis()  # 坐标方向和 imshow 一致
            plt.tight_layout()
            plt.show()
        
    # return ch_names, dist_mat, proj_grid

    return ch_names, dist_mat

def fc_matrices_circle(dataset, subject_range=range(1, 2), experiment_range=range(1, 2),
                       feature='pcc', band='joint', save=False, verbose=True):
    """Compute connectivity through the standard decomposed EEG pipeline."""
    dataset = Validation.validate_dataset(dataset)
    band = Validation.validate_bands(band)
    sessions = experiment_range if dataset == "seed" else (1,)
    results = {}
    for subject in subject_range:
        for session in sessions:
            identifier = f"sub{subject}ex{session}"
            matrices = compute_fc_matrices_batch(
                dataset, identifier, identifier, feature, band=band, save=save, verbose=verbose
            )[identifier]
            key = f"sub{subject}" if dataset == "dreamer" else identifier
            results[key] = matrices if band == "joint" else matrices[band]
    return results


def save_results(dataset, feature, identifier, data):
    bands = data if isinstance(data, dict) else {"connectivity": data}
    _save_connectivity_record(dataset, feature, identifier, bands, {})


def read_average_features(dataset, feature, band="joint", sub_range=range(1, 16)):
    """Read the precomputed connectivity average for the requested subjects."""
    dataset = Validation.validate_dataset(dataset)
    if not sub_range or sub_range.step != 1:
        raise ValueError("Averages require a nonempty contiguous subject range.")
    session = 3 if dataset == "seed" else 1
    identifier = f"avg_sub{sub_range.start}ex1_sub{sub_range[-1]}ex{session}"
    return utils_feature_loading.read_features(dataset, identifier, feature, band=band)


def read_seed_labels():
    folder = Path(PathDefinition.retrieve_path("labels", "seed"))
    return utils_basic_reading.read_txt(folder / "labels_seed.txt", header=True)


def read_seed_window_labels(identifier, features, metadata):
    identifier = Validation.validate_identifier(identifier)
    folder = Path(PathDefinition.retrieve_path("labels", "seed"))
    if (folder / f"{identifier}.txt").is_file():
        frame = utils_feature_loading.read_recording_labels("seed", identifier)
    else:
        frame = read_seed_labels()
    if "valence" not in frame and len(frame.columns) == 1:
        frame = frame.rename(columns={frame.columns[0]: "valence"})
    _, labels, groups, _ = select_classification_task("seed", features, frame, metadata)
    return labels, groups


def compute_average_fcs(dataset, subjects=range(1, 16), experiments=range(1, 4), 
                        feature='pcc', band='joint', in_file_type='.h5', 
                        save=False, verbose=False, visualization=False):
    """
    Computes and optionally saves or visualizes the averaged functional connectivity matrices.

    Parameters
    ----------
    dataset : str
        Dataset name (e.g., 'seed').
    subjects : iterable
        List or range of subject indices.
    experiments : iterable
        List or range of experiment indices.
    feature : str
        Feature type, e.g., 'pcc', 'plv', 'pli'.
    band : str
        Frequency band or 'joint' for all bands.
    in_file_type : str
        Input file type, '.h5' or '.mat'.
    out_file_type : str
        Output file type, '.h5' or '.mat'.
    save : bool
        Whether to save the result.
    verbose : bool
        Whether to print verbose output.
    visualization : bool
        Whether to visualize the global averaged matrix.

    Returns
    -------
    np.ndarray
        The global averaged functional connectivity matrix.
    """
    
    assert dataset.lower() in {'seed'}, "Unsupported dataset."
    assert feature.lower() in {'pcc', 'plv', 'mi', 'pli', 'wpli'}, "Invalid feature."
    assert band.lower() in {'joint', 'alpha', 'beta', 'gamma', 'delta', 'theta'}, "Invalid band."
    assert in_file_type in {'.h5', '.mat'}, "Unsupported input file type."

    fcs_averaged_dict_ = {'alpha': [], 'beta': [], 'gamma': [], 'delta': [], 'theta': []}
    
    subjects, experiments = tuple(subjects), tuple(experiments)
    for subject in subjects:
        for experiment in experiments:
            identifier = f"sub{subject}ex{experiment}"
            if verbose:
                print(f"Processing: {identifier}")
            
            if in_file_type == ".h5":
                features = utils_feature_loading.read_features(dataset, identifier, feature, band=band)
            else:
                folder = Path(PathDefinition.retrieve_path("functional_connectivity", dataset.lower(), feature.lower()))
                path = folder.with_name(f"{feature.lower()}_mat") / f"{identifier}.mat"
                features = utils_basic_reading.read_mat(path)
                if band != "joint":
                    features = features.get(band, {})
            
            if band != "joint":
                features = {band: features}
            for current_band, matrices in features.items():
                if current_band in fcs_averaged_dict_:
                    if not isinstance(matrices, np.ndarray):
                        raise ValueError(f"{identifier} is missing the {current_band} connectivity band.")
                    fcs_averaged_dict_[current_band].append(matrices.mean(axis=0))

    fcs_global_averaged = {
        current_band: np.mean(matrices, axis=0)
        for current_band, matrices in fcs_averaged_dict_.items() if matrices
    }

    if visualization:
        for fc in fcs_global_averaged.values():
            utils_visualization.draw_projection(fc)

    if save:
        identifier = f"avg_sub{subjects[0]}ex{experiments[0]}_sub{subjects[-1]}ex{experiments[-1]}"
        save_results(dataset, feature, identifier, fcs_global_averaged)
        
        if verbose:
            print("Results saved to HDF5")

    return fcs_global_averaged, fcs_averaged_dict_
        
# %% Label Engineering
def generate_labels(sampling_rate=128):
    raw, _ = utils_eeg_loading.read_eeg_raw_dataset("dreamer", "sub1ex1")
    dreamer = raw["DREAMER"]

    # labels
    score_arousal = 0
    score_dominance = 0
    score_valence = 0
    index = 0
    eeg_all = []
    for data in dreamer['Data']:
        index += 1
        score_arousal += data['ScoreArousal']
        score_dominance += data['ScoreDominance']
        score_valence += data['ScoreValence']
        eeg_all.append(data['EEG']['stimuli'])

    labels = [1, 3, 5]
    score_arousal_labels = normalize_to_labels(score_arousal, labels)
    score_dominance_labels = normalize_to_labels(score_dominance, labels)
    score_valence_labels = normalize_to_labels(score_valence, labels)

    # data
    eeg_sample = eeg_all[0]
    labels_arousal = []
    labels_dominance = []
    labels_valence = []
    for eeg_trial in range(0, len(eeg_sample)):
        label_container = np.ones(len(eeg_sample[eeg_trial]))

        label_arousal = label_container * score_arousal_labels[eeg_trial]
        label_dominance = label_container * score_dominance_labels[eeg_trial]
        label_valence = label_container * score_valence_labels[eeg_trial]

        labels_arousal = np.concatenate((labels_arousal, label_arousal))
        labels_dominance = np.concatenate((labels_dominance, label_dominance))
        labels_valence = np.concatenate((labels_valence, label_valence))

    labels_arousal = labels_arousal[::sampling_rate]
    labels_dominance = labels_dominance[::sampling_rate]
    labels_valence = labels_valence[::sampling_rate]

    return labels_arousal, labels_dominance, labels_valence

def normalize_to_labels(array, labels):
    """
    Normalize an array to discrete labels.

    Parameters:
        array (np.ndarray): The input array.
        labels (list): The target labels to map to (e.g., [1, 3, 5]).

    Returns:
        np.ndarray: The normalized array mapped to discrete labels.
    """
    # Step 1: Normalize array to [0, 1]
    array_min = np.min(array)
    array_max = np.max(array)
    normalized = (array - array_min) / (array_max - array_min)

    # Step 2: Map to discrete labels
    bins = np.linspace(0, 1, len(labels))
    discrete_labels = np.digitize(normalized, bins, right=True)

    # Map indices to corresponding labels
    return np.array([labels[i - 1] for i in discrete_labels])

# %% interpolation
import scipy.interpolate
def interpolate_matrices(
    data: dict[str, np.ndarray], 
    scale_factor: tuple[float, float] = (1.0, 1.0), 
    method: str = 'nearest'
) -> dict[str, np.ndarray]:
    """
    Perform interpolation on dictionary-formatted data, scaling each channel's (samples, w, h) data.

    Parameters:
    - data: dict, format {ch: numpy.ndarray}, where each value has shape (samples, w, h).
    - scale_factor: tuple (float, float), interpolation scaling factor (new_w/w, new_h/h).
    - method: str, interpolation method, options:
        - 'nearest' (nearest neighbor)
        - 'linear' (bilinear interpolation)
        - 'cubic' (bicubic interpolation)

    Returns:
    - new_data: dict, format {ch: numpy.ndarray}, interpolated data with shape (samples, new_w, new_h).
    """

    if not isinstance(scale_factor, tuple):
        raise TypeError("scale_factor must be a tuple of two floats (scale_w, scale_h).")
    
    if method not in {'nearest', 'linear', 'cubic'}:
        raise ValueError("Invalid interpolation method. Choose from 'nearest', 'linear', or 'cubic'.")

    new_data = {}  # Store interpolated data
    
    for ch, array in data.items():
        if array.ndim != 3:
            raise ValueError(f"Each array in data must have 3 dimensions (samples, w, h), but got {array.shape} for channel {ch}.")

        samples, w, h = array.shape
        new_w, new_h = int(w * scale_factor[0]), int(h * scale_factor[1])

        # Ensure valid shape
        if new_w <= 0 or new_h <= 0:
            raise ValueError("Interpolated dimensions must be positive integers.")

        # Generate original and target grid points
        x_old = np.linspace(0, 1, w)
        y_old = np.linspace(0, 1, h)
        x_new = np.linspace(0, 1, new_w)
        y_new = np.linspace(0, 1, new_h)

        xx_old, yy_old = np.meshgrid(x_old, y_old, indexing='ij')
        xx_new, yy_new = np.meshgrid(x_new, y_new, indexing='ij')

        old_points = np.column_stack([xx_old.ravel(), yy_old.ravel()])
        new_points = np.column_stack([xx_new.ravel(), yy_new.ravel()])

        # Initialize new array
        new_array = np.empty((samples, new_w, new_h), dtype=array.dtype)

        # Perform interpolation for each sample
        for i in range(samples):
            values = array[i].ravel()
            interpolated = scipy.interpolate.griddata(old_points, values, new_points, method=method)
            new_array[i] = interpolated.reshape(new_w, new_h)

        new_data[ch] = new_array

    return new_data

def interpolate_matrices_(data, scale_factor=(1.0, 1.0), method='nearest'):
    """
    对形如 samples x channels x w x h 的数据进行插值，使每个 w x h 矩阵放缩

    参数:
    - data: numpy.ndarray, 形状为 (samples, channels, w, h)
    - scale_factor: float 或 (float, float)，插值的缩放因子
    - method: str，插值方法，可选：
        - 'nearest' (最近邻)
        - 'linear' (双线性)
        - 'cubic' (三次插值)

    返回:
    - new_data: numpy.ndarray, 插值后的数据，形状 (samples, channels, new_w, new_h)
    """
    samples, channels, w, h = data.shape
    new_w, new_h = int(w * scale_factor[0]), int(h * scale_factor[1])

    # 目标尺寸
    output_shape = (samples, channels, new_w, new_h)
    new_data = np.zeros(output_shape, dtype=data.dtype)

    # 原始网格点 (w, h)
    x_old = np.linspace(0, 1, w)
    y_old = np.linspace(0, 1, h)
    xx_old, yy_old = np.meshgrid(x_old, y_old, indexing='ij')

    # 目标网格点 (new_w, new_h)
    x_new = np.linspace(0, 1, new_w)
    y_new = np.linspace(0, 1, new_h)
    xx_new, yy_new = np.meshgrid(x_new, y_new, indexing='ij')

    # 插值
    for i in range(samples):
        for j in range(channels):
            old_points = np.column_stack([xx_old.ravel(), yy_old.ravel()])  # 原始点坐标
            new_points = np.column_stack([xx_new.ravel(), yy_new.ravel()])  # 目标点坐标
            values = data[i, j].ravel()  # 原始像素值

            # griddata 进行插值
            interpolated = scipy.interpolate.griddata(old_points, values, new_points, method=method)
            new_data[i, j] = interpolated.reshape(new_w, new_h)

    return new_data

# %% padding
def global_padding(matrix, width=81, verbose=True):
    """
    Pads a 2D, 3D or 4D matrix to the specified width while keeping the original data centered.
    For shape of: width x height, samples x width x height, samples x channels x width x height.

    Parameters:
        matrix (np.ndarray): The input matrix to be padded.
        width (int): The target width/height for padding.
        verbose (bool): If True, prints the original and padded shapes.

    Returns:
        np.ndarray: The padded matrix with the specified width.
    """
    if len(matrix.shape) == 2:
        width_input, _ = matrix.shape
        total_padding = width - width_input
        pad_before = total_padding // 2
        pad_after = total_padding - pad_before

        padded_matrix = np.pad(
            matrix,
            pad_width=((pad_before, pad_after), (pad_before, pad_after)),
            mode='constant',
            constant_values=0
        )

    elif len(matrix.shape) == 3:
        _, width_input, _ = matrix.shape
        total_padding = width - width_input
        pad_before = total_padding // 2
        pad_after = total_padding - pad_before

        padded_matrix = np.pad(
            matrix,
            pad_width=((0, 0), (pad_before, pad_after), (pad_before, pad_after)),
            mode='constant',
            constant_values=0
        )

    elif len(matrix.shape) == 4:
        _, _, width_input, _ = matrix.shape
        total_padding = width - width_input
        pad_before = total_padding // 2
        pad_after = total_padding - pad_before

        padded_matrix = np.pad(
            matrix,
            pad_width=((0, 0), (0, 0), (pad_before, pad_after), (pad_before, pad_after)),
            mode='constant',
            constant_values=0
        )

    else:
        raise ValueError("Input matrix must be either 2D, 3D or 4D.")

    if verbose:
        print("Original shape:", matrix.shape)
        print("Padded shape:", padded_matrix.shape)

    return padded_matrix

# %% Normalize


def rebuild_features(data, coordinates, param, visualize=False):
    """
    用 IDW 或 Gaussian 对坏通道进行重建，支持连接矩阵 (n,n) 或特征向量 (n,)

    Args:
        data (np.ndarray): 输入数据，shape 为 (n, n) 或 (n,)
        coordinates (dict): {'x': [...], 'y': [...], 'z': [...]}
        param (dict): 同上，支持 method / threshold / kernel / sigma / manual_bad_idx

    Returns:
        np.ndarray: 重建后的数据
    """
    if visualize:
        try:
            utils_visualization.draw_projection(data, 'Before Spatial Gaussian Rebuilding')
        except ModuleNotFoundError: 
            print("utils_visualization not found")
    
    data = data.copy()
    coords = np.vstack([coordinates['x'], coordinates['y'], coordinates['z']]).T
    # n = coords.shape[0]

    # === 自动检测坏通道（按平均值做异常点检测）
    if data.ndim == 2:
        mean_val = np.mean(np.abs(data), axis=1)
    elif data.ndim == 1:
        mean_val = np.abs(data)
    else:
        raise ValueError("Only supports 1D or 2D array")

    if param['method'] == 'zscore':
        z = (mean_val - np.mean(mean_val)) / (np.std(mean_val) + 1e-8)
        bad_idx = np.where(np.abs(z) > param['threshold'])[0]
    elif param['method'] == 'iqr':
        q1, q3 = np.percentile(mean_val, [25, 75])
        iqr = q3 - q1
        lower, upper = q1 - param['threshold'] * iqr, q3 + param['threshold'] * iqr
        bad_idx = np.where((mean_val < lower) | (mean_val > upper))[0]
    else:
        raise ValueError("param['method'] must be 'zscore' or 'iqr'")

    # === 合并手动坏通道
    manual = np.array(param.get('manual_bad_idx', []), dtype=int)
    bad_idx = np.unique(np.concatenate([bad_idx, manual]))

    print(f"[INFO] Detected bad channels: {bad_idx.tolist()}")
    if len(bad_idx) == 0:
        return data

    # === 开始重建
    for i in bad_idx:
        dists = np.linalg.norm(coords[i] - coords, axis=1)
        dists[i] = np.inf

        if param['kernel'] == 'idw':
            weights = 1 / (dists + 1e-8)
        elif param['kernel'] == 'gaussian':
            sigma = param.get('sigma', 1.0)
            weights = np.exp(-dists**2 / (2 * sigma**2))
        else:
            raise ValueError("Unsupported kernel type")

        weights[i] = 0
        weights /= weights.sum()

        if data.ndim == 1:
            data[i] = weights @ data
        elif data.ndim == 2:
            data[i, :] = weights @ data
            data[:, i] = data[i, :]  # 对称处理

    if visualize:
        try:
            utils_visualization.draw_projection(data, 'After Spatial Gaussian Rebuilding')
        except ModuleNotFoundError: 
            print("utils_visualization not found")

    return data

from scipy.spatial.distance import cdist
def spatial_gaussian_smoothing_on_vector(A, coordinates, sigma):
    coords = np.vstack([coordinates['x'], coordinates['y'], coordinates['z']]).T
    dists = cdist(coords, coords)
    weights = np.exp(- (dists ** 2) / (2 * sigma ** 2))
    weights /= weights.sum(axis=1, keepdims=True)
    A_smooth = weights @ A
    return A_smooth

def spatial_gaussian_smoothing_on_fc_matrix(A, coordinates, sigma, visualize=False):
    """
    Applies spatial Gaussian smoothing to a symmetric functional connectivity (FC) matrix.

    Parameters
    ----------
    A : np.ndarray of shape (N, N)
        Symmetric functional connectivity matrix.
    coordinates : dict with keys 'x', 'y', 'z'
        Each value is a list or array of length N, giving 3D coordinates for each channel.
    sigma : float
        Standard deviation of the spatial Gaussian kernel.

    Returns
    -------
    A_smooth : np.ndarray of shape (N, N)
        Symmetrically smoothed functional connectivity matrix.
    """
    if visualize:
        try:
            utils_visualization.draw_projection(A, 'Before Spatial Gaussian Smoothing')
        except ModuleNotFoundError: 
            print("utils_visualization not found")
    
    # Step 1: Stack coordinate vectors to (N, 3)
    coords = np.vstack([coordinates['x'], coordinates['y'], coordinates['z']]).T  # shape (N, 3)

    # Step 2: Compute Euclidean distance matrix between channels
    dists = cdist(coords, coords)  # shape (N, N)

    # Step 3: Compute spatial Gaussian weights
    weights = np.exp(- (dists ** 2) / (2 * sigma ** 2))  # shape (N, N)
    weights /= weights.sum(axis=1, keepdims=True)       # normalize per row

    # Step 4: Apply spatial smoothing to both rows and columns
    A_smooth = weights @ A @ weights.T

    # Step 5 (optional): Enforce symmetry
    # A_smooth = 0.5 * (A_smooth + A_smooth.T)
    
    if visualize:
        try:
            utils_visualization.draw_projection(A_smooth, 'After Spatial Gaussian Smoothing')
        except ModuleNotFoundError: 
            print("utils_visualization not found")
    
    return A_smooth

# %% Example usage
if __name__ == "__main__":
    # filter_eeg_and_save_circle('seed', subject_range=range(1,2), experiment_range=range(1,2), verbose=True, save=False)
    
    # %% Filter EEG
    # filtered_eeg_seed_sample = filter_eeg_seed('sub1ex1')
    
    # filter_eeg_and_save_circle('seed', range(1,2), range(1,4), save=False)
    
    # filtered_eeg_seed_sample = filter_eeg_dreamer('sub1')    
    
    # %% Feature Engineering; Distance Matrix
    # channel_names, distance_matrix = compute_distance_matrix('seed')
    # utils_visualization.draw_projection(distance_matrix)
    
    # channel_names, distance_matrix = compute_distance_matrix('dreamer')
    # utils_visualization.draw_projection(distance_matrix)
    
    # %% Feature Engineering; Compute functional connectivities
    # pcc_sample_seed = compute_corr_matrices(eeg_sample_seed, sampling_rate=200)
    # plv_sample_seed = compute_plv_matrices(eeg_sample_seed, samplingrate=200)
    # # mi_sample_seed = compute_mi_matrices(eeg_sample_seed, samplingrate=200)
    
    # pcc_sample_dreamer = compute_corr_matrices(eeg_sample_dreamer, samplingrate=128)
    # plv_sample_dreamer = compute_plv_matrices(eeg_sample_dreamer, samplingrate=128)
    # # mi_sample_dreamer = compute_mi_matrices(eeg_sample_dreamer, samplingrate=128)
    
    # %% Label Engineering
    # labels_seed = read_seed_labels()
    # labels_dreamer_ = generate_labels()
    
    # %% Interpolation
    
    # %% Feature Engineering; Computation circles
    fc_pcc_matrices_seed = fc_matrices_circle('SEED', feature='pcc', save=False, subject_range=range(1, 2), experiment_range=range(1, 2))
    # fc_plv_matrices_seed = fc_matrices_circle('SEED', feature='plv', save=False, subject_range=range(1, 2), experiment_range=range(1, 2))
    # fc_plv_matrices_seed = fc_matrices_circle('SEED', feature='pli', save=False, subject_range=range(1, 2), experiment_range=range(1, 2))
    # fc_plv_matrices_seed = fc_matrices_circle('SEED', feature='wpli', save=False, subject_range=range(1, 2), experiment_range=range(1, 2))
    # fc_mi_matrices_seed = fc_matrices_circle('SEED', feature='mi', save=False, subject_range=range(1, 2), experiment_range=range(1, 2))

    # fc_pcc_matrices_dreamer = fc_matrices_circle('dreamer', feature='pcc', save=True, subject_range=range(1, 2))
    # fc_plv_matrices_dreamer = fc_matrices_circle('dreamer', feature='plv', save=True, subject_range=range(1, 2))
    # fc_mi_matrices_dreamer = fc_matrices_circle('dreamer', feature='pli', save=True, subject_range=range(1, 2))
    # fc_mi_matrices_dreamer = fc_matrices_circle('dreamer', feature='wpli', save=True, subject_range=range(1, 2))
    # fc_mi_matrices_dreamer = fc_matrices_circle('dreamer', feature='mi', save=True, subject_range=range(1, 2))
    
    # %% Feature Engineering; Compute Average CM
    fcs_global_averaged = compute_average_fcs('seed', subjects=range(1, 6), experiments=range(1, 4), 
                            feature='plv', band='joint', in_file_type='.h5',
                            save=True, verbose=False, visualization=True)
    
    fcs_global_averaged = compute_average_fcs('seed', subjects=range(1, 11), experiments=range(1, 4), 
                            feature='plv', band='joint', in_file_type='.h5',
                            save=True, verbose=False, visualization=True)
    
    fcs_global_averaged = compute_average_fcs('seed', subjects=range(1, 16), experiments=range(1, 4), 
                            feature='plv', band='joint', in_file_type='.h5',
                            save=True, verbose=False, visualization=True)
    
    fcs_global_averaged_ = read_average_features('seed', 'plv')
    
    # %% End program actions
    # utils.end_program_actions(play_sound=True, shutdown=False, countdown_seconds=120)