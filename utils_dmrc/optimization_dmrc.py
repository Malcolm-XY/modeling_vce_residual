# -*- coding: utf-8 -*-
"""
Created on Wed Mar 26 17:30:25 2025

@author: usouu
"""

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from collections import OrderedDict
from functools import partial
from pathlib import Path
from scipy.optimize import differential_evolution

from utils_dmrc import feature_workflow as feature_engineering
import vce_modeling
from utils_dmrc import ci_management

# %% Normalize and prune CI
def prune_ci(ci, normalize_method='minmax', transform_method='boxcox'):
    ci = feature_engineering.normalize_matrix(ci, transform_method)
    ci = feature_engineering.normalize_matrix(ci, normalize_method)
    return ci

# %% Compute CM, get CI as Proxy of GCM and RCM
from utils import utils_visualization
from utils.utils_feature_loading import read_features
from utils.utils_validation import PathDefinition, Validation
from utils_advanced.distance_matric_translation import compute_distance_matrix
from utils_advanced.electrode_distribution_translation import read_electrode_distribution
def preprocessing_cm_global_averaged(cm_global_averaged, coordinates, *, rebuild_sigma=5.0):
    # Global averaged connectivity matrix; For subsquent fitting computation
    cm_global_averaged = np.abs(cm_global_averaged)
    cm_global_averaged = feature_engineering.normalize_matrix(cm_global_averaged)
    
    # Rebuild CM; By removing bads and Gaussian smoothing
    param = {
    'method': 'zscore', 'threshold': 2.5,
    'kernel': 'gaussian',  # idw or 'gaussian'
    'sigma': rebuild_sigma,  # only used for gaussian
    'manual_bad_idx': []}
    
    cm_global_averaged = feature_engineering.rebuild_features(cm_global_averaged, coordinates, param, True)
    
    # 2D Gaussian Smooth CM
    # connectivity_matrix = gaussian_filter(connectivity_matrix, sigma=0.5)
    
    # Spatial Gaussian Smooth CM
    cm_global_averaged = feature_engineering.spatial_gaussian_smoothing_on_fc_matrix(cm_global_averaged, coordinates, 5, True)
    
    return cm_global_averaged

def prepare_target_and_inputs(feature="pcc", ranking_method=None, idxs_manual_remove=None, *,
                              dataset="seed", average_identifier=None, ci_excel=None,
                              rebuild_sigma=5.0):
    """Build montage-aligned CI, distances, and mean connectivity for a dataset.

    ranking_method selects the CI worksheet. average_identifier selects the
    precomputed connectivity recording. ci_excel can override the dataset workbook.
    """
    dataset = Validation.validate_dataset(dataset)
    if ranking_method is None:
        ranking_method = "mi_sub1ex1_sub5ex3" if dataset == "seed" else "mi_sub1ex1_sub3ex1"
    if average_identifier is None:
        average_identifier = "avg_sub1ex1_sub15ex3" if dataset == "seed" else "average"
    removed = [] if idxs_manual_remove is None else idxs_manual_remove

    coordinates = read_electrode_distribution(dataset)
    channel_names = coordinates["channel"]
    channel_keys = channel_names.str.strip().str.casefold()
    importances = ci_management.read_channel_importances(
        excel=ci_excel, sheet=ranking_method, dataset=dataset
    )
    label_keys = importances["labels"].str.strip().str.casefold()
    scores = importances.set_index(label_keys, verify_integrity=True)["ams"]
    missing = channel_names[~channel_keys.isin(scores.index)]
    if not missing.empty:
        raise ValueError(f"{dataset} CI is missing electrodes: {', '.join(missing)}")
    ci_target = prune_ci(scores.reindex(channel_keys).to_numpy())

    averaged = read_features(dataset, average_identifier, feature)
    bands = ("alpha", "beta", "gamma")
    expected_shape = (len(coordinates), len(coordinates))
    if any(band not in averaged or averaged[band].shape != expected_shape for band in bands):
        raise ValueError(f"{dataset} average {average_identifier} requires {expected_shape} alpha, beta, and gamma matrices.")
    connectivity = np.mean([averaged[band] for band in bands], axis=0)

    coordinates = coordinates.drop(index=removed)
    ci_target = feature_engineering.remove_idx_manual(ci_target, removed)
    ci_target_smooth = feature_engineering.spatial_gaussian_smoothing_on_vector(ci_target, coordinates, 2.0)
    distance_matrix = compute_distance_matrix(coordinates, normalize=False, return_df=False)
    distance_matrix = feature_engineering.normalize_matrix(distance_matrix)
    connectivity = feature_engineering.remove_idx_manual(connectivity, removed)
    connectivity = preprocessing_cm_global_averaged(connectivity, coordinates, rebuild_sigma=rebuild_sigma)

    return coordinates["channel"].to_numpy(), ci_target_smooth, distance_matrix, connectivity


# Here utilized VCE Model/FM=M(DM) Model
def compute_ci_fitting(method, params_dict, distance_matrix, connectivity_matrix):
    # Step 1: Calculate FM
    factor_matrix = vce_modeling.compute_volume_conduction_factor_matrix(distance_matrix, method, params_dict)

    # Step 2: Calculate RCM
    cm, fm = connectivity_matrix, factor_matrix

    scale_a = params_dict.get('scale_a', 1.0)
    cm_recovered = cm + scale_a * fm

    # Step 3: Normalize RCM
    cm_recovered = feature_engineering.normalize_matrix(cm_recovered)

    # Step 4: Compute CI
    ci_fitting = np.mean(cm_recovered, axis=0)
    ci_fitting = prune_ci(ci_fitting)

    return ci_fitting

# %% Shared optimization
def mean_squared_loss(predict, bind_params, target):
    target = np.asarray(target)

    def loss(values):
        predicted = np.asarray(predict(bind_params(values)))
        if predicted.shape != target.shape:
            raise ValueError(f"Expected CI shape {target.shape}, got {predicted.shape}.")
        return np.mean((predicted - target) ** 2)

    return loss


def _optimize_and_store(loss, bounds, param_keys, predict):
    result = differential_evolution(loss, bounds=bounds, strategy="best1bin", maxiter=1000)
    if not np.isfinite(result.fun):
        raise ValueError("Optimization returned a non-finite loss.")
    params = _parameter_dict(param_keys, result.x)
    return {"params": params, "loss": result.fun}, predict(params)


def fit_models(configurations, predict_ci, ci_target, distance_matrix, connectivity_matrix):
    """Fit one trial for each configured method."""
    results, fitted_ci = {}, {}

    for method, param_keys, bounds in configurations:
        print(f"Fitting Method: {method}")
        predict = partial(predict_ci, method, distance_matrix=distance_matrix,
                          connectivity_matrix=connectivity_matrix)
        bind_params = partial(_parameter_dict, param_keys)
        loss = mean_squared_loss(predict, bind_params, ci_target)
        try:
            results[method], fitted_ci[method] = _optimize_and_store(loss, bounds, param_keys, predict)
        except Exception as error:
            print(f"[{method.upper()}] Optimization failed: {error}")
            results[method], fitted_ci[method] = None, None

    print("\n=== Fitted Results of All Models (Minimum MSE) ===")
    for method, result in results.items():
        if result is None:
            print(f"[{method.upper()}] Optimization Failed.")
        else:
            print(f"[{method.upper()}] Best Parameters: {result['params']}, Minimum MSE: {result['loss']:.6f}")

    return results, fitted_ci


def _parameter_dict(keys, values):
    return dict(zip(keys, values))


def fit_trials(run_trial, trial_count):
    """Keep the minimum-loss result and collect successful CI vectors per method."""
    trials = []
    for trial in range(1, trial_count + 1):
        print(f"\n==== Trial {trial}/{trial_count} ====")
        trials.append(run_trial())

    method_names = dict.fromkeys(method for results, _ in trials for method in results)
    results_best, ci_best = OrderedDict(), OrderedDict()
    results_all, ci_all = {}, {}
    for method in method_names:
        method_results = [results.get(method) for results, _ in trials]
        vectors = [fitted.get(method) for _, fitted in trials]
        losses = [result["loss"] if result is not None else np.inf for result in method_results]
        results_all[method] = [results[method] for results, _ in trials if method in results]
        valid_vectors = [vector for vector in vectors if vector is not None]
        ci_all[method] = np.vstack(valid_vectors) if valid_vectors else None

        finite_losses = np.where(np.isfinite(losses), losses, np.inf)
        if np.isinf(finite_losses).all():
            results_best[method] = {
                "params": None,
                "loss": None,
                "params_trials": [result["params"] if result is not None else None for result in method_results],
                "loss_trials": losses,
                "ci_trials": vectors,
                "best_index": None,
            }
            ci_best[method] = None
        else:
            best_index = int(np.argmin(finite_losses))
            results_best[method] = method_results[best_index]
            ci_best[method] = vectors[best_index]

    return results_best, ci_best, results_all, ci_all


# %% DMRC optimization
class FittingConfig:
    """
    Configuration for fitting models.
    Provides param_keys, bounds, and automatic param_func.
    """
    
    @staticmethod
    def get_config():
        
        return FittingConfig.config_dmrc
    
    @staticmethod
    def make_param_func(param_keys):
        """Auto-generate param_func based on param_keys."""
        return lambda p: {name: p[index] for index, name in enumerate(param_keys)}

    config_dmrc = {
        'Exponential': {
            'param_keys': ['sigma', 'scale_a'],
            'param_bounds': [(0.1, 20.0), (-1.0, 1.0)],
        },
        'Rational_Quadratic': {
            'param_keys': ['sigma', 'alpha', 'scale_a'],
            'param_bounds': [(0.1, 20.0), (0.1, 10.0), (-1.0, 1.0)],
        },
        'Generalized_Gaussian': {
            'param_keys': ['sigma', 'beta', 'scale_a'],
            'param_bounds': [(0.1, 20.0), (0.1, 5.0), (-1.0, 1.0)],
        },
        'Sigmoid': {
            'param_keys': ['mu', 'beta', 'scale_a'],
            'param_bounds': [(0.1, 10.0), (0.1, 5.0), (-1.0, 1.0)],
        },
    }
    
def optimize_and_store(method, loss_fn, bounds, param_keys, distance_matrix, connectivity_matrix):
    predict = partial(compute_ci_fitting, method, distance_matrix=distance_matrix,
                      connectivity_matrix=connectivity_matrix)
    return _optimize_and_store(loss_fn, bounds, param_keys, predict)


def loss_func(method_name, param_func, ci_target, distance_matrix, connectivity_matrix):
    predict = partial(compute_ci_fitting, method_name, distance_matrix=distance_matrix,
                      connectivity_matrix=connectivity_matrix)
    return mean_squared_loss(predict, param_func, ci_target)


def fitting_model(ci_target=None, distance_matrix=None, connectivity_matrix=None):
    config = FittingConfig.get_config()
    methods = ((method, spec["param_keys"], spec["param_bounds"]) for method, spec in config.items())
    return fit_models(methods, compute_ci_fitting, ci_target, distance_matrix, connectivity_matrix)


def fitting_model_batch(ci_target=None, distance_matrix=None, connectivity_matrix=None, N_TRIALS=5):
    run_trial = partial(fitting_model, ci_target=ci_target, distance_matrix=distance_matrix,
                        connectivity_matrix=connectivity_matrix)
    return fit_trials(run_trial, N_TRIALS)


# %% Baseline filters and optimization
def cm_rebuilding_competing(cms, distance_matrix, params, method='generalized_surface_laplacian', 
                            model_fm='basic', fm_normalization=True):
    """
    重建功能连接矩阵（Reconstructed Connectivity Matrices, RCM）。

    参数：
        cms (np.ndarray): 原始功能连接矩阵，形状为 (N, H, W)
        distance_matrix (np.ndarray): 电极距离矩阵，形状为 (H, W)
        params (dict): 参数字典，包括 scale_a, scale_b 等

    返回：
        cms_rebuilt (np.ndarray): 重建后的功能连接矩阵，形状为 (N, H, W)
    """
    # 计算距离衰减因子矩阵
    cms_rebuilt = []
    
    if len(cms.shape) == 2:
        cms_rebuilt = compute_volume_conduction_factors_advanced_model(distance_matrix, cms, method, params)
        return cms_rebuilt
    
    elif len(cms.shape) == 3:
        for i, _cm in enumerate(cms):
            # Apply filtering or model-based reconstruction
            cm_rebuilt = compute_volume_conduction_factors_advanced_model(distance_matrix, _cm, method, params)
            cms_rebuilt.append(cm_rebuilt)
        
        # Stack results along the first dimension
        cms_rebuilt = np.stack(cms_rebuilt, axis=0)
        
    if fm_normalization:
        cms_rebuilt = feature_engineering.normalize_matrix(cms_rebuilt)

    return cms_rebuilt

def compute_volume_conduction_factors_advanced_model(_distance_matrix, _connectivity_matrix,
                                                     method='generalized_surface_laplacian', params=None):
    """
    基于距离矩阵计算体积电导效应的因子矩阵，支持多种模型和通用偏移参数:
    exponential, gaussian, inverse, cutoff, powerlaw, rational_quadratic, generalized_gaussian, sigmoid

    通用新增参数:
        deviation: 距离偏移 (输入平移), 默认0.0
        offset: 输出偏移 (常数项), 默认0.0

    Args:
        _distance_matrix (numpy.ndarray): 电极间的距离矩阵，形状为 (n, n)
        method (str): 建模方法
        params (dict): 模型参数字典

    Returns:
        numpy.ndarray: 因子矩阵，与 distance_matrix 同形状
    """
    _distance_matrix = np.asarray(_distance_matrix)

    # 默认参数集合，增加 deviation 和 offset
    default_params = {
        'generalized_surface_laplacian': {'sigma': 0.1, 'deviation': 0.0, 'offset': 0.0},
        'graph_laplacian_filtering': {'sigma': 0.1, 'alpha': 1.0, 'deviation': 0.0, 'offset': 0.0},
    }
    
    method = method.lower()
    
    # 检查方法是否受支持
    if method not in default_params:
        raise ValueError(f"不支持的建模方法: {method}")
    
    # 处理参数
    if params is None:
        # 若未提供参数，则使用默认参数
        params = default_params[method].copy()
    else:
        # 若提供了参数，则在默认参数基础上更新
        params = {**default_params[method], **params}

    # 初始化结果矩阵
    factor_matrix = np.zeros_like(_distance_matrix)

    if method == 'generalized_surface_laplacian':
        cm_recovered = apply_generalized_surface_laplacian_filtering(_connectivity_matrix, _distance_matrix, filtering_params=params)

    elif method == 'graph_laplacian_filtering':
        cm_recovered =  apply_graph_laplacian_filtering(_connectivity_matrix, _distance_matrix, filtering_params=params)

    else:
        raise ValueError(f"不支持的体积电导建模方法: {method}")

    # 对角线置为1（自我连接）
    np.fill_diagonal(factor_matrix, 1.0)
    return cm_recovered

def apply_generalized_surface_laplacian_filtering(matrix, distance_matrix, filtering_params, settings={}):
    # copy inputs
    matrix = np.array(matrix, dtype=float, copy=True)
    distance_matrix = np.array(distance_matrix, dtype=float, copy=True)
    distance_matrix = np.where(distance_matrix == 0, 1e-6, distance_matrix)
    
    # parameters
    # print('SLF Parameters: ', filtering_params)
    
    sigma = float(filtering_params.get('sigma', 0.1))
    deviation = float(filtering_params.get('deviation', 0.0))
    offset = float(filtering_params.get('offset', 0.0))
    
    # constant settings
    knn = settings.get('knn', None)
    kernel_normalization = str(settings.get('kernel_normalization', True))
    
    # apply deviation
    distance_matrix = distance_matrix + deviation

    # step 1: construct adjacency matrix W (Gaussian kernel)
    W = np.exp(-np.square(distance_matrix) / (2 * sigma ** 2))
    np.fill_diagonal(W, 0)

    if kernel_normalization:
        W = W / (W.sum(axis=1, keepdims=True) + 1e-12)
    
    # 3) 可选 kNN 稀疏化（每行只保留 k 个最大权重）
    N = matrix.shape[0]
    if knn is not None and isinstance(knn, int) and knn > 0 and knn < N-1:
        # 对每一行，保留最大的 knn 个非对角元素
        # 用 partition 实现 O(N) 选择，再零掉其余
        idx = np.argpartition(W, -knn, axis=1)[:, -(knn):]   # 每行 top-k 的列索引（无序）
        mask = np.zeros_like(W, dtype=bool)
        row_indices = np.arange(N)[:, None]
        mask[row_indices, idx] = True
        # 保证对称性：取 mask 或其转置的并集（避免破坏 W 的对称）
        mask = np.logical_or(mask, mask.T)
        W = np.where(mask, W, 0.0)

    # 5) 两次矩阵乘法（BLAS 加速）：A = M W,  B = W M
    A = matrix @ W
    B = W @ matrix

    # 6) 滤波：M' = M - neighbor_avg
    neighbor_avg = A + B
    filtered_matrix = matrix - neighbor_avg
    
    # apply offset
    filtered_matrix = filtered_matrix + offset
    
    return filtered_matrix

def apply_graph_laplacian_filtering(matrix, distance_matrix, filtering_params, settings={}):
    # copy inputs
    matrix = np.array(matrix, dtype=float, copy=True)
    distance_matrix = np.array(distance_matrix, dtype=float, copy=True)
    distance_matrix = np.where(distance_matrix == 0, 1e-6, distance_matrix)
    
    # parameters
    # print('GLF Parameters: ', filtering_params)
    
    sigma = float(filtering_params.get('sigma', 0.1))
    alpha = float(filtering_params.get('alpha', 1))
    deviation = float(filtering_params.get('deviation', 0.0))
    offset = float(filtering_params.get('offset', 0.0))
    
    # constant settings
    kernel_normalization = str(settings.get('kernel_normalization', True))
    laplacian_normalization = bool(settings.get('laplacian_normalization', True))
    mode = str(settings.get('mode', 'highpass')) 
    lateral_mode = str(settings.get('lateral_mode', 'unilateral'))
    
    # apply deviation
    distance_matrix = distance_matrix + deviation
    
    # step 1: construct adjacency matrix W (Gaussian kernel)
    W = np.exp(-np.square(distance_matrix) / (2 * sigma ** 2))
    np.fill_diagonal(W, 0)
    
    if kernel_normalization:
        W = W / (W.sum(axis=1, keepdims=True) + 1e-12)
    
    # step 2: compute Laplacian matrix L
    D = np.diag(W.sum(axis=1))
    if laplacian_normalization:
        d_inv_sqrt = np.diag(1.0 / np.sqrt(np.diag(D)))
        L = np.eye(W.shape[0]) - d_inv_sqrt @ W @ d_inv_sqrt
    else:
        L = D - W
    
    # Step 4: Construct filter matrix
    I = np.eye(W.shape[0])
    if mode == 'lowpass':
        F = I - alpha * L
    elif mode == 'highpass':
        F = alpha * L
    else:
        raise ValueError(f"Unknown mode: {mode}")
    
    # Step 5: Apply filtering
    if lateral_mode == 'bilateral':
        filtered_matrix = F @ matrix @ F.T
    elif lateral_mode == 'unilateral':
        filtered_matrix = F @ matrix
    else:
        raise ValueError(f"Unknown lateral_mode: {lateral_mode}")
    
    filtered_matrix = filtered_matrix + offset
    
    return filtered_matrix


def preprocess_baseline_connectivity(cm_global_averaged, coordinates):
    return preprocessing_cm_global_averaged(cm_global_averaged, coordinates, rebuild_sigma=1.0)


def prepare_baseline_inputs(feature="pcc", ranking_method=None, idxs_manual_remove=None, *,
                              dataset="seed", average_identifier=None, ci_excel=None):
    """Build montage-aligned inputs for fitting the baseline filters."""
    return prepare_target_and_inputs(
        feature, ranking_method, idxs_manual_remove, dataset=dataset,
        average_identifier=average_identifier, ci_excel=ci_excel, rebuild_sigma=1.0,
    )


# Here utilized VCE Model/FM=M(DM) Model
def compute_baseline_ci(method, params_dict, distance_matrix, connectivity_matrix):
    """
    Compute ci_fitting based.
    """
    # Step 1: Calculate FM
    cm_recovered = compute_volume_conduction_factors_advanced_model(distance_matrix, connectivity_matrix, 
                                                                    method, params=params_dict)
    
    # Step 2: Normalize RCM
    cm_recovered = feature_engineering.normalize_matrix(cm_recovered)

    # Step 3: Compute CI
    ci_fitting = np.mean(cm_recovered, axis=0)
    ci_fitting = prune_ci(ci_fitting)

    return ci_fitting

# %% Optimization
def optimize_baseline_and_store(method, loss_fn, bounds, param_keys, distance_matrix, connectivity_matrix):
    predict = partial(compute_baseline_ci, method, distance_matrix=distance_matrix,
                      connectivity_matrix=connectivity_matrix)
    return _optimize_and_store(loss_fn, bounds, param_keys, predict)


def loss_fn_template(method_name, param_dict_fn, ci_target, distance_matrix, connectivity_matrix):
    predict = partial(compute_baseline_ci, method_name, distance_matrix=distance_matrix,
                      connectivity_matrix=connectivity_matrix)
    return mean_squared_loss(predict, param_dict_fn, ci_target)


class BaselineFittingConfig:
    """
    Configuration for fitting models.
    Provides param_names, bounds, and automatic param_func.
    """
    
    @staticmethod
    def get_config(model_type: str):
        """
        Get the config dictionary based on model type and recovery type.
    
        Args:
            model_type (str): 'basic' or 'advanced'
            recovery_type (str): 'differ', 'linear', or 'linear_ratio'
    
        Returns:
            dict: Corresponding config dictionary
    
        Raises:
            ValueError: If input type is invalid
        """
        model_type = model_type.lower()
    
        if model_type == 'basic':
            return BaselineFittingConfig.config_basic
        elif model_type == 'advanced':
            return BaselineFittingConfig.config_advanced
        else:
            raise ValueError(f"Invalid model_type '{model_type}'")
    
    @staticmethod
    def make_param_func(param_names):
        """Auto-generate param_func based on param_names."""
        return lambda p: {name: p[i] for i, name in enumerate(param_names)}

    config_basic = {
        'generalized_surface_laplacian': {
            'param_names': ['sigma'],
            'bounds': [(0.1, 5.0)],
        },
        
        'graph_laplacian_filtering': {
            'param_names': ['sigma', 'alpha'],
            'bounds': [(0.1, 5.0), (-5.0, 5.0)], 
        },
    }

    config_advanced = {
        'generalized_surface_laplacian': {
            'param_names': ['sigma', 'deviation', 'offset'],
            'bounds': [(0.1, 5.0), (-1.0, 1.0), (-1.0, 1.0)],
        },
        
        'graph_laplacian_filtering': {
            'param_names': ['sigma', 'alpha', 'deviation', 'offset'],
            'bounds': [(0.1, 5.0), (-5.0, 5.0), (-1.0, 1.0), (-1.0, 1.0)], 
        },
    }

def fit_baseline_model(model_type='basic', ci_target=None, distance_matrix=None, connectivity_matrix=None):
    config = BaselineFittingConfig.get_config(model_type)
    methods = ((method, spec["param_names"], spec["bounds"]) for method, spec in config.items())
    return fit_models(methods, compute_baseline_ci, ci_target, distance_matrix, connectivity_matrix)


def fitting_model_best(model_type='basic', ci_target=None, distance_matrix=None, connectivity_matrix=None, N_TRIALS=5):
    run_trial = partial(fit_baseline_model, model_type=model_type, ci_target=ci_target,
                        distance_matrix=distance_matrix, connectivity_matrix=connectivity_matrix)
    return fit_trials(run_trial, N_TRIALS)


# %% Sort
def sort_ams(ams, labels, original_labels=None):
    dict_ams_original = pd.DataFrame({'labels': labels, 'ams': ams})
    
    dict_ams_sorted = dict_ams_original.sort_values(by='ams', ascending=False).reset_index()
            
    # idxs_in_original = []
    # for label in dict_ams_sorted['labels']:
    #     idx_in_original = list(original_labels).index(label)
    #     idxs_in_original.append(idx_in_original)
    
    dict_ams_summary = dict_ams_original.copy()
    # dict_ams_summary['idex_in_original'] = idxs_in_original
    
    dict_ams_summary = pd.concat([dict_ams_summary, dict_ams_sorted], axis=1)
    
    return dict_ams_summary

def process_optimized_channel_importances(
    cis_fitted_with_initial_reference: dict,
    channel_manual_remove: list,
    *, dataset="seed",
) -> tuple[dict, dict]:
    electrodes_original = read_electrode_distribution(dataset)["channel"].to_numpy()
    removed = sorted(set(channel_manual_remove))

    cis_fitted, cis_sorted = {}, {}

    # 逐方法处理
    for method, ci_fitted in cis_fitted_with_initial_reference.items():
        ci_fitted_temp = feature_engineering.insert_idx_manual(ci_fitted, removed, value=0)
        cis_fitted[method] = ci_fitted_temp

        ci_sorted_temp = sort_ams(ci_fitted_temp, electrodes_original, electrodes_original)
        cis_sorted[method] = ci_sorted_temp

    return cis_fitted, cis_sorted

# %% Visualization
# scatter
from sklearn.metrics import mean_squared_error
def draw_scatter_comparison(x, A, B, pltlabels={'title':'title', 
                                                'label_x':'label_x', 'label_y':'label_y', 
                                                'label_A':'label_A', 'label_B':'label_B'}):
    # Compute MSE
    mse = mean_squared_error(A, B)
    
    # Labels
    title = pltlabels.get('title')
    label_x = pltlabels.get('label_x')
    label_y = pltlabels.get('label_y')
    label_A = pltlabels.get('label_A')
    label_B = pltlabels.get('label_B')
    
    # Plot
    plt.figure(figsize=(10, 4))
    plt.plot(x, A, label=label_A, linestyle='--', marker='o', color='black')
    plt.plot(x, B, label=label_B, marker='x', linestyle=':')
    plt.title(f"{title} - MSE: {mse:.4f}")
    plt.xlabel(label_x)
    plt.ylabel(label_y)
    plt.xticks(rotation=60)
    plt.tick_params(axis='x', labelsize=8)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

from itertools import cycle
def draw_scatter_multi_method(x, A, fitted_dict, 
                              pltlabels=None, save_path=None,
                              rotate_xticks=60,
                              freeze_style_indices=None,   # 原始顺序冻结索引
                              ):
    """
    - 样式冻结在排序前执行：根据输入字典的原始顺序索引确定；
    - 冻结项不会参与样式循环；
    """
    # ---- labels ----
    if pltlabels is None:
        pltlabels = dict(
            title='Channel Importances Inferred from Optimized Models',
            label_x='', # label_x='Channels',
            label_y='Channel Importance',
            label_A='Reference',
        )
    title   = pltlabels.get('title', 'Channel Importances Inferred from Optimized Models')
    label_x = pltlabels.get('label_x', '') #     label_x = pltlabels.get('label_x', 'Channels')
    label_y = pltlabels.get('label_y', 'Channel Importance')
    label_A = pltlabels.get('label_A', 'Reference')

    # ---- data ----
    x = np.asarray(x)
    A = np.asarray(A, dtype=float)
    n = len(x)
    if A.shape[0] != n:
        raise ValueError("x 与 A 长度不一致")

    # ---- 根据原始顺序标记冻结 ----
    frozen_methods = set()
    keys = list(fitted_dict.keys())
    if freeze_style_indices:
        for idx_raw in freeze_style_indices:
            idx_resolved = idx_raw if idx_raw >= 0 else len(keys) + idx_raw
            if 0 <= idx_resolved < len(keys):
                frozen_methods.add(keys[idx_resolved])

    # ---- 计算 MSE 并排序 ----
    stats = []
    for method, B in fitted_dict.items():
        B = np.asarray(B, dtype=float)
        if B.shape[0] != n:
            raise ValueError(f"{method} 的长度与 x 不一致")
        mse = float(np.mean((A - B) ** 2))
        stats.append((method, mse, B))
    stats.sort(key=lambda t: t[1])

    # ---- 画布 ----
    W = max(10.0, 0.6 * (n / 10))
    H = 4.8
    fig, ax = plt.subplots(figsize=(W, H))

    # ---- 目标曲线 ----
    idx = np.arange(n)
    ax.plot(
        idx, A,
        label=f"{label_A}",
        linestyle='-',
        marker='o',
        linewidth=1.6,
        markersize=4.0,
        markevery=2,
    )
    
    # ---- 冻结曲线 ----
    for _, (method, mse, B) in enumerate(stats):
        if method in frozen_methods:    
            ax.plot(
                idx, B,
                label=f"{method} (MSE={mse:.4f})",
                linestyle='-',
                marker='o',
                linewidth=1.6,
                markersize=4.0,
                markevery=2,
            )

    # ---- 样式循环 ----
    line_styles = cycle(['--', '-.', ':'])
    markers = cycle(['x', 'v', '^', 's', 'D', 'P'])

    # ---- 绘制模型曲线 ----
    for rank, (method, mse, B) in enumerate(stats):
        if method not in frozen_methods:
            ls = next(line_styles)
            mk = next(markers)

            ax.plot(
                idx, B,
                label=f"{method} (MSE={mse:.4f})" + (" (best)" if rank == 0 else ""),
                linestyle=ls,
                marker=mk,
                linewidth=1.2,
                markersize=3.5 if mk is not None else 0,
                alpha=0.9,
                markevery=2,
            )

    # ---- 坐标 & 网格 ----
    ax.set_title(title, pad=10)
    ax.set_xlabel(label_x)
    ax.set_ylabel(label_y)
    ax.set_xticks(idx)
    ax.set_xticklabels(x, rotation=rotate_xticks, ha='right')
    ax.tick_params(axis='x', labelsize=8)

    ax.grid(axis='y', linestyle=':', linewidth=0.8)
    ax.grid(axis='x', which='major', linestyle=':', linewidth=0.5)

    # ---- 图例 ----
    handles, labels = ax.get_legend_handles_labels()
    ncols = 3 if len(handles) > 6 else 2
    plt.subplots_adjust(bottom=0.22)
    fig.legend(
        handles, labels,
        loc='lower center',
        bbox_to_anchor=(0.5, -0.05),
        frameon=True,
        framealpha=0.9,
        ncol=ncols,
        title="Models (sorted by MSE)",
    )

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"[INFO] 图像已保存到 {save_path}")
        plt.close(fig)
    else:
        plt.show()

from matplotlib import cm
from sklearn.manifold import TSNE
import matplotlib.patheffects as pe
def draw_tsne(
    cis_dict,
    perplexity: int = 5,
    random_state: int = 42,
    n_iter: int = 2000,
    figsize=(8, 6),
    k_neighbors_for_label: int = 5,
    adjust_kwargs: dict | None = None,
):
    """
    可视化不同模型的 CI 样本在 t-SNE 平面上的分布，并且：
      1) 使用 K 近邻平均距离最小的真实点作为模型“聚集地”代表点（避免用欧式中点）；
      2) 在代表点附近自动布置模型名称标签，使用 adjustText 智能防重叠；
      3) 图例放在图像下方居中，且顺序与输入 dict 保持一致。

    Args:
        cis_dict (dict): {model_name: np.ndarray(n_samples, n_features)}
        perplexity (int): t-SNE perplexity
        random_state (int): 随机种子
        n_iter (int): t-SNE 迭代次数
        figsize (tuple): 图尺寸
        k_neighbors_for_label (int): 选择代表点时的 K 值（KNN 平均距离最小）
        adjust_kwargs (dict|None): 传给 adjustText.adjust_text 的可选参数
    """
    # ====== 依赖检查 ======
    try:
        from adjustText import adjust_text
    except Exception as e:
        raise ImportError(
            "本函数需要依赖 adjustText 以实现标签自动防重叠，请先安装：\n"
            "    pip install adjustText\n"
            f"原始错误：{e}"
        )

    if not cis_dict:
        raise ValueError("cis_dict is empty — cannot perform t-SNE projection.")

    # ====== 保持输入顺序 ======
    models = list(cis_dict.keys())

    # ====== 准备数据与标签 ======
    all_samples, all_labels = [], []
    for model in models:
        data = cis_dict[model]
        if data is None:
            continue
        data = np.asarray(data)
        if data.ndim == 1:
            data = data[np.newaxis, :]
        if data.size == 0:
            continue
        all_samples.append(data)
        all_labels += [model] * data.shape[0]

    if not all_samples:
        raise ValueError("No valid CI data found.")

    data_all = np.vstack(all_samples)
    label_all = np.array(all_labels)

    # perplexity 安全调整
    if data_all.shape[0] <= perplexity:
        perplexity = max(1, data_all.shape[0] - 1)

    # ====== t-SNE ======
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        random_state=random_state,
        max_iter=n_iter,
        init="pca",
        learning_rate="auto"
    )
    tsne_result = tsne.fit_transform(data_all)

    # ====== 绘图 ======
    fig, ax = plt.subplots(figsize=figsize)

    # 使用输入顺序（而非排序）
    unique_models = [m for m in models if m in label_all]
    cmap = plt.get_cmap("tab10", len(unique_models))
    color_map = {model: cmap(i) for i, model in enumerate(unique_models)}

    plotted_handles, plotted_labels = [], []
    texts = []           # 保存 text 对象，供 adjust_text 自动调整
    anchor_points = []   # 对齐的锚点坐标（可用于调参）

    # ====== 逐模型绘制点云并选代表点 ======
    for model in unique_models:
        idx = (label_all == model)
        pts = tsne_result[idx]  # shape: (n_i, 2)

        sc = ax.scatter(
            pts[:, 0], pts[:, 1],
            label=model, c=[color_map[model]],
            s=70, alpha=0.75, edgecolors='k', linewidths=0.7
        )
        plotted_handles.append(sc)
        plotted_labels.append(model)

        # 代表点：KNN 平均距离最小（密度最高）
        n_i = pts.shape[0]
        if n_i == 1:
            anchor_xy = pts[0]
        else:
            K = max(1, min(k_neighbors_for_label, n_i - 1))
            diffs = pts[:, None, :] - pts[None, :, :]
            dists = np.sqrt(np.sum(diffs**2, axis=2))          # (n_i, n_i)
            order = np.argsort(dists, axis=1)
            knn_mean = np.array([dists[r, order[r, 1:K+1]].mean() for r in range(n_i)])
            anchor_idx = int(np.argmin(knn_mean))
            anchor_xy = pts[anchor_idx]

        # 锚点高亮
        ax.scatter(
            anchor_xy[0], anchor_xy[1],
            marker='X', s=140, c=[color_map[model]],
            edgecolors='black', linewidths=1.0, zorder=5
        )

        # 初始把文字放在锚点位置，让 adjustText 自动“挪开”
        txt = ax.text(
            anchor_xy[0], anchor_xy[1],
            model,
            fontsize=10, weight='bold', ha='center', va='center',
            path_effects=[pe.withStroke(linewidth=3, foreground='white')],
            zorder=6
        )
        texts.append(txt)
        anchor_points.append(anchor_xy)

    # ====== 坐标轴与网格 ======
    ax.set_title("t-SNE Projection of Channel Importances by Model", fontsize=13, fontweight='bold')
    ax.set_xlabel("t-SNE Dimension 1")
    ax.set_ylabel("t-SNE Dimension 2")
    ax.grid(True, linestyle='--', alpha=0.3)

    # ====== 自动防重叠（带箭头） ======
    # 默认参数：适度的排斥力与迭代次数；可通过 adjust_kwargs 覆盖
    default_adjust = dict(
        ax=ax,
        arrowprops=dict(arrowstyle='-', lw=0.6, color='gray', alpha=0.9),
        expand_text=(1.05, 1.15),
        expand_points=(1.05, 1.15),
        force_points=0.5,
        force_text=0.5,
        only_move={'points':'', 'text':'xy'},
        lim=300
    )
    if adjust_kwargs:
        default_adjust.update(adjust_kwargs)
    # 调整文本位置以避免重叠；若文字移动，将自动从移动后的文字画箭头指回原始锚点
    adjust_text(texts, **default_adjust)

    # ====== 图例下方居中，遵从输入顺序 ======
    ncol = min(len(unique_models), 6)
    fig.legend(
        plotted_handles, plotted_labels,
        loc='lower center', ncol=ncol, frameon=True, title="Model",
        bbox_to_anchor=(0.5, -0.02)
    )

    # 为底部图例留白，并让 tight_layout 不覆盖底部区域
    plt.tight_layout(rect=(0, 0.08, 1, 1))
    plt.show()

def draw_tsne_(cis_dict, perplexity: int = 5, random_state: int = 42, n_iter: int = 2000, figsize=(8, 6)):
    """
    Visualize CI samples from different models using t-SNE projection.
    """
    if not cis_dict:
        raise ValueError("cis_dict is empty — cannot perform t-SNE projection.")

    models = list(cis_dict.keys())

    # ========= Prepare Data and Labels =========
    all_samples = []
    all_labels = []

    for model in models:
        data = cis_dict[model]
        if data is None:
            continue
        if data.ndim == 1:
            data = data[np.newaxis, :]  # handle (n_features,) case

        all_samples.append(data)
        all_labels += [model] * data.shape[0]

    if not all_samples:
        raise ValueError("No valid CI data found.")

    data_all = np.vstack(all_samples)
    label_all = np.array(all_labels)

    if data_all.shape[0] <= perplexity:
        perplexity = max(1, data_all.shape[0] - 1)

    # ========= t-SNE =========
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=random_state, max_iter=n_iter)
    tsne_result = tsne.fit_transform(data_all)

    # ========= Plotting =========
    fig, ax = plt.subplots(figsize=figsize)

    # 保留输入顺序，不排序
    unique_models = [m for m in models if m in label_all]

    cmap = cm.get_cmap("tab10", len(unique_models))
    color_map = {model: cmap(i) for i, model in enumerate(unique_models)}

    for model in unique_models:
        idx = label_all == model
        ax.scatter(tsne_result[idx, 0], tsne_result[idx, 1],
                   label=model, c=[color_map[model]], s=70, alpha=0.75, edgecolors='k')

    ax.set_title("t-SNE Projection of Channel Importances by Model", fontsize=13, fontweight='bold')
    ax.set_xlabel("t-SNE Dimension 1")
    ax.set_ylabel("t-SNE Dimension 2")

    # 按输入顺序生成图例
    handles, labels = ax.get_legend_handles_labels()
    ordered_handles = [handles[unique_models.index(lbl)] for lbl in labels]
    ax.legend(ordered_handles, unique_models, title="Model", loc='best', frameon=True)

    ax.grid(True, linestyle='--', alpha=0.3)
    plt.tight_layout()
    plt.show()

# topography
import mne
def plot_ci_topomap(
    amps_df, label_col='labels', amp_col='ams',
    montage=None, distribution_df=None, normalize=True,
    title='Topomap', *, dataset=None):
    """
    绘制 EEG 通道权重脑图。如果提供 distribution_df，则自动创建 montage。

    Args:
        amps_df (pd.DataFrame): 包含通道名和权重的 DataFrame。
        label_col (str): 通道名列名。
        amp_col (str): 权重列名。
        montage (mne.channels.DigMontage): 如果已有 montage，可直接传入。
        distribution_df (pd.DataFrame): 包含 'channel', 'x', 'y', 'z' 列，用于构建自定义 montage。
        title (str): 图标题。
        normalize (bool): 是否将 distribution_df 中的坐标归一化。
    """
    if dataset is not None and montage is None and distribution_df is None:
        distribution_df = read_electrode_distribution(dataset)
    # Step 1: 从 distribution_df 创建 montage（若提供）
    if distribution_df is not None:
        required_cols = {'channel', 'x', 'y', 'z'}
        if not required_cols.issubset(distribution_df.columns):
            raise ValueError(f"distribution_df must contain columns: {required_cols}")
        ch_pos = {}
        for _, row in distribution_df.iterrows():
            pos = np.array([row['x'], row['y'], row['z']], dtype=np.float64)
            if normalize:
                norm = np.linalg.norm(pos)
                if norm > 0:
                    pos = pos / norm
            ch_pos[row['channel']] = pos
        montage = mne.channels.make_dig_montage(ch_pos=ch_pos, coord_frame='head')

    if montage is None:
        raise ValueError("必须提供 montage 或 distribution_df 参数之一。")

    # Step 2: 提取数据
    all_labels = amps_df[[label_col]].iloc[:, 0].values.tolist()
    all_amplitudes = amps_df[[amp_col]].iloc[:, 0].values
    amplitudes = np.array(all_amplitudes)

    # Step 3: 过滤无效通道
    available_labels = set(montage.ch_names)
    valid_indices, invalid_labels = [], []
    for i, lbl in enumerate(all_labels):
        if lbl in available_labels:
            valid_indices.append(i)
        else:
            invalid_labels.append(lbl)

    if len(valid_indices) == 0:
        print("[WARNING] 无可绘制通道。请检查通道名格式。")
        if invalid_labels:
            print("无效通道名如下：", invalid_labels)
        return

    if invalid_labels:
        print(f"[INFO] 以下通道未被绘制（未在 montage 中找到）: {invalid_labels}")

    used_labels = [all_labels[i] for i in valid_indices]
    used_amplitudes = amplitudes[valid_indices]

    # Step 4: 创建 evoked 对象
    info = mne.create_info(ch_names=used_labels, sfreq=1000, ch_types='eeg')
    evoked = mne.EvokedArray(used_amplitudes[:, np.newaxis], info)
    evoked.set_montage(montage)

    # Step 5: 绘图
    fig = evoked.plot_topomap(times=0, scalings=1, cmap='viridis', time_format='', show=False, sphere=(0., 0., 0., 1.1))

    fig.suptitle(title, fontsize=14)
    plt.show()

import math
def plot_joint_topomaps(
    amps_dict,  # dict[str, pd.DataFrame]
    label_col='labels', amp_col='ams',
    montage=None, distribution_df=None,
    normalize=True, title='Joint Topomap', *, dataset=None
):
    """
    按每行两张图的方式绘制多个方法的 EEG 通道权重联合图。

    Args:
        amps_dict (dict): 例如 {'method1': df1, 'method2': df2, ...}，每个 df 包含通道名和权重。
        label_col (str): DataFrame 中通道名列名。
        amp_col (str): DataFrame 中权重列名。
        montage (mne.channels.DigMontage): 若已存在可重用 montage。
        distribution_df (pd.DataFrame): 若未提供 montage，可提供坐标 DataFrame 创建之。
        normalize (bool): 是否对通道坐标归一化。
        title (str): 整体图标题。
    """
    if dataset is not None and montage is None and distribution_df is None:
        distribution_df = read_electrode_distribution(dataset)
    if montage is None:
        if distribution_df is None:
            raise ValueError("必须提供 montage 或 distribution_df 之一。")
        required_cols = {'channel', 'x', 'y', 'z'}
        if not required_cols.issubset(distribution_df.columns):
            raise ValueError(f"distribution_df 必须包含列: {required_cols}")
        ch_pos = {}
        for _, row in distribution_df.iterrows():
            pos = np.array([row['x'], row['y'], row['z']], dtype=np.float64)
            if normalize:
                norm = np.linalg.norm(pos)
                if norm > 0:
                    pos = pos / norm
            ch_pos[row['channel']] = pos
        montage = mne.channels.make_dig_montage(ch_pos=ch_pos, coord_frame='head')

    num_plots = len(amps_dict)
    num_cols = 2
    num_rows = math.ceil(num_plots / num_cols)

    fig, axes = plt.subplots(num_rows, num_cols, figsize=(8, 4 * num_rows))
    axes = axes.flatten()  # 保证一维数组形式

    for ax, (method, df) in zip(axes, amps_dict.items()):
        # 提取数据
        labels = df[[label_col]].iloc[:, 0].values.tolist()
        amps = df[[amp_col]].iloc[:, 0].values

        # 过滤无效通道
        available_labels = set(montage.ch_names)
        valid_indices = [i for i, l in enumerate(labels) if l in available_labels]
        if not valid_indices:
            print(f"[WARNING] {method}: 无有效通道")
            continue

        used_labels = [labels[i] for i in valid_indices]
        used_amps = amps[valid_indices]

        # 创建 evoked 对象
        info = mne.create_info(ch_names=used_labels, sfreq=1000, ch_types='eeg')
        evoked = mne.EvokedArray(used_amps[:, np.newaxis], info)
        evoked.set_montage(montage)

        # 绘图到指定子图
        mne.viz.plot_topomap(evoked.data[:, 0], evoked.info, axes=ax,
                             show=False, cmap='viridis', sphere=(0., 0., 0., 1.1))
        # ax.set_title(method, fontsize=12)
        ax.set_xlabel(method, fontsize=12)

    # 关闭多余子图
    for i in range(num_plots, len(axes)):
        fig.delaxes(axes[i])

    fig.suptitle(title, fontsize=16)
    plt.tight_layout()
    # plt.subplots_adjust(top=0.92)
    plt.show()

# %% Save
def save_fitted_results(results, save_dir='results', file_name='fitted_results.xlsx'):
    """
    Save fitted results (parameters and losses) into an Excel or TXT file.
    """
    os.makedirs(save_dir, exist_ok=True)
    results_path = os.path.join(save_dir, file_name)
    
    # Organize results into DataFrame
    data = []
    for method, result in results.items():
        if result is None:
            continue
        row = {'method': method.upper()}
        row.update(result['params'])
        row['loss'] = result['loss']
        data.append(row)
    
    df = pd.DataFrame(data)

    # Save
    if file_name.endswith('.xlsx'):
        df.to_excel(results_path, index=False)
    elif file_name.endswith('.txt'):
        df.to_csv(results_path, sep='\t', index=False)
    else:
        raise ValueError("Unsupported file extension. Use .xlsx or .txt")

    print(f"Fitted results saved to {results_path}")

def save_channel_importances(cis_fitted, save_dir='results', file_name='channel_importances.xlsx'):
    """
    将包含多个 DataFrame 的字典保存为一个 Excel 文件，不同的 sheet 存储不同的 DataFrame。

    Args:
        cis_fitted (dict): 键是 sheet 名，值是 DataFrame 或可以转换成 DataFrame 的数据结构。
        save_dir (str): 保存目录，默认为 'results'。
        file_name (str): 保存的文件名，默认为 'channel_weights.xlsx'。
    """

    # 确保保存目录存在
    os.makedirs(save_dir, exist_ok=True)
    
    # 组合完整路径
    save_path = os.path.join(save_dir, file_name)

    # 写入Excel
    with pd.ExcelWriter(save_path, engine='openpyxl') as writer:
        for sheet_name, data in cis_fitted.items():
            # 安全处理sheet名：截断长度，替换非法字符
            valid_sheet_name = sheet_name[:31].replace('/', '_').replace('\\', '_').replace('*', '_').replace('?', '_').replace(':', '_').replace('[', '_').replace(']', '_')

            # 如果data不是DataFrame，尝试转换
            if not isinstance(data, pd.DataFrame):
                data = pd.DataFrame(data)

            # 写入sheet
            data.to_excel(writer, sheet_name=valid_sheet_name, index=False)

    print(f"Channel importances successfully saved to {save_path}")


# %% Run optimization and report results
def run_optimization(model_family="baseline", *, dataset=None, feature=None, model_type="basic",
                     n_trials=None, channel_manual_remove=None):
    """Fit one model family and export separate parameter and CI workbooks."""
    removed = [] if channel_manual_remove is None else channel_manual_remove
    if model_family == "baseline":
        dataset = Validation.validate_dataset(dataset or "seed")
        feature = Validation.validate_feature(feature or "plv")
        trials = 10 if n_trials is None else n_trials
        electrodes, reference, distances, connectivity = prepare_baseline_inputs(
            feature, idxs_manual_remove=removed, dataset=dataset
        )
        result = fitting_model_best(model_type, reference, distances, connectivity, N_TRIALS=trials)
        result_key = f"comps,{model_type},{feature}"
        if dataset != "seed":
            result_key = f"{dataset},{result_key}"
    elif model_family == "dmrc":
        dataset = Validation.validate_dataset(dataset or "yi2014")
        feature = Validation.validate_feature(feature or "pcc")
        trials = 5 if n_trials is None else n_trials
        electrodes, reference, distances, connectivity = prepare_target_and_inputs(
            feature, idxs_manual_remove=removed, dataset=dataset
        )
        result = fitting_model_batch(reference, distances, connectivity, N_TRIALS=trials)
        result_key = f"{dataset},dmrc,{feature}"
    else:
        raise ValueError(f"Unsupported model family: {model_family!r}.")

    best, best_ci, _, all_ci = result
    initial = feature_engineering.normalize_matrix(connectivity.mean(axis=0))
    successful_ci = {method: scores for method, scores in best_ci.items() if scores is not None}
    plotted_ci = {"Initial_Model": initial, **successful_ci}
    with_reference = {"Reference": reference, **plotted_ci}
    all_with_reference = {
        "Reference": reference, "Initial_Model": initial,
        **{method: scores for method, scores in all_ci.items() if scores is not None},
    }

    _, sorted_ci = process_optimized_channel_importances(with_reference, removed, dataset=dataset)
    results_path = Path(PathDefinition.ROOT["code"]) / "modeling_vce_residual" / "parameters_optimized"
    save_fitted_results(best, results_path, f"fitted_results({result_key}).xlsx")
    save_channel_importances(sorted_ci, results_path, f"channel_importances({result_key}).xlsx")

    draw_scatter_multi_method(electrodes, reference, plotted_ci, freeze_style_indices=[0])
    draw_tsne(with_reference)
    draw_tsne(all_with_reference)
    _, topomaps = process_optimized_channel_importances(
        {"Reference": reference, **successful_ci}, removed, dataset=dataset
    )
    plot_joint_topomaps(
        amps_dict=topomaps, dataset=dataset,
        title="Topographic Distributions of Channel Importances Inferred from Optimized Models",
    )
    utils_visualization.draw_joint_heatmap_1d(
        with_reference, title="Heatmap of Channel Importances Inferred from Optimized Models",
        xticklabels=electrodes,
    )
    return result


if __name__ == "__main__":
    run_optimization()
