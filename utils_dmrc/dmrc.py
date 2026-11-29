# -*- coding: utf-8 -*-
"""
Created on Wed Oct 14 14:21:13 2026

@author: 18307
"""

import numpy as np
from scipy.stats import boxcox, yeojohnson

# Normalization
def normalize_matrix(matrix, method='minmax', epsilon=1e-8, param=None):
    """
    Normalize or transform a matrix or a batch of matrices.

    Supported methods:
        minmax, max, mean, z-score, boxcox, yeojohnson,
        sqrt, log, and none.

    The input can be either a single matrix with shape (H, W)
    or a batch of matrices with shape (N, H, W).

    Parameters
    ----------
    matrix : np.ndarray
        Input matrix or batch of matrices.

    method : str, optional
        Normalization or transformation method.
        Default is 'minmax'.

    epsilon : float, optional
        Small value used to prevent division by zero
        or numerical instability.
        Default is 1e-8.

    param : dict, optional
        Additional parameters for specific methods.

        Supported parameters include:
        - 'target_range': tuple (a, b)
            Target range for min-max normalization.
            Default is (0, 1).
        - 'lmbda': float or None
            Transformation parameter for Box-Cox or
            Yeo-Johnson transformation.
            If None, SciPy estimates the optimal value.

    Returns
    -------
    np.ndarray
        Normalized or transformed matrix/matrices with
        the same dimensional structure as the input.
    """
    if param is None:
        param = {}

    a, b = param.get('target_range', (0, 1))
    lmbda = param.get('lmbda', None)

    # Determine whether the input contains a batch of matrices
    is_batch = matrix.ndim == 3
    matrices = matrix if is_batch else matrix[None, ...]

    normalized = []

    for mat in matrices:
        mat = mat.copy()

        if method == 'minmax':
            min_val, max_val = np.min(mat), np.max(mat)
            scale = max(max_val - min_val, epsilon)
            mat = ((mat - min_val) / scale) * (b - a) + a

        elif method == 'max':
            max_val = max(np.max(np.abs(mat)), epsilon)
            mat = mat / max_val

        elif method == 'mean':
            mean_val = max(np.mean(mat), epsilon)
            mat = mat / mean_val

        elif method == 'z-score':
            mean_val, std_val = np.mean(mat), np.std(mat)
            mat = (mat - mean_val) / max(std_val, epsilon)

        elif method == 'boxcox':
            mat += epsilon

            if np.any(mat <= 0):
                raise ValueError(
                    "Box-Cox transformation requires all values to be > 0."
                )

            mat = boxcox(
                mat.flatten(),
                lmbda=lmbda
            )[0].reshape(mat.shape)

        elif method == 'yeojohnson':
            mat = yeojohnson(
                mat.flatten(),
                lmbda=lmbda
            )[0].reshape(mat.shape)

        elif method == 'sqrt':
            if np.any(mat < 0):
                raise ValueError(
                    "Square-root transformation requires non-negative values."
                )

            mat = np.sqrt(mat + epsilon)

        elif method == 'log':
            if np.any(mat <= 0):
                raise ValueError(
                    "Logarithmic transformation requires all values to be > 0."
                )

            mat = np.log(mat + epsilon)

        elif method == 'none':
            pass

        else:
            raise ValueError(
                f"Unsupported normalization method: {method}"
            )

        normalized.append(mat)

    result = np.stack(normalized) if is_batch else normalized[0]

    return result

def compute_volume_conduction_factors_basic_model(_distance_matrix, method='exponential', params=None):
    """
    基于距离矩阵计算体积电导效应的因子矩阵。
    支持多种模型：exponential, gaussian, inverse, cutoff, powerlaw, rational_quadratic, generalized_gaussian, sigmoid

    Args:
        _distance_matrix (numpy.ndarray): 电极间的距离矩阵，形状为 (n, n)
        method (str): 建模方法
        params (dict): 模型参数字典

    Returns:
        numpy.ndarray: 因子矩阵，与 distance_matrix 同形状
    """
    import numpy as np

    _distance_matrix = np.asarray(_distance_matrix)

    # 默认参数集合
    default_params = {
        'exponential': {'sigma': 10.0},
        'gaussian': {'sigma': 5.0},
        'inverse': {'sigma': 5.0, 'alpha': 2.0},
        'cutoff': {'threshold': 5.0, 'factor': 0.5},
        'power_law': {'alpha': 2.0},
        'rational_quadratic': {'sigma': 5.0, 'alpha': 1.0},
        'generalized_gaussian': {'sigma': 5.0, 'beta': 2.0},
        'sigmoid': {'mu': 5.0, 'beta': 1.0},
    }

    if params is None:
        if method in default_params:
            params = default_params[method]
        else:
            raise ValueError(f"未提供参数，且方法 '{method}' 没有默认参数")
    elif method in default_params:
        method_params = default_params[method].copy()
        method_params.update(params)
        params = method_params
    else:
        raise ValueError(f"不支持的建模方法: {method}")

    # 初始化结果矩阵
    factor_matrix = np.zeros_like(_distance_matrix)
    epsilon = 1e-6  # 防止除0或log0

    if method == 'exponential':
        sigma = params['sigma']
        factor_matrix = np.exp(-_distance_matrix / sigma)

    elif method == 'gaussian':
        sigma = params['sigma']
        factor_matrix = np.exp(-np.square(_distance_matrix) / (sigma ** 2))

    elif method == 'inverse':
        sigma = params['sigma']
        alpha = params['alpha']
        factor_matrix = 1.0 / (1.0 + np.power(_distance_matrix / sigma, alpha))

    elif method == 'cutoff':
        threshold = params['threshold']
        factor = params['factor']
        factor_matrix = np.where(_distance_matrix < threshold, factor, 0.0)

    elif method == 'power_law':
        alpha = params['alpha']
        factor_matrix = 1.0 / (np.power(_distance_matrix, alpha) + epsilon)

    elif method == 'rational_quadratic':
        sigma = params['sigma']
        alpha = params['alpha']
        factor_matrix = np.power(1.0 + (np.square(_distance_matrix) / (2 * alpha * sigma ** 2)), -alpha)

    elif method == 'generalized_gaussian':
        sigma = params['sigma']
        beta = params['beta']
        factor_matrix = np.exp(-np.power(_distance_matrix / sigma, beta))

    elif method == 'sigmoid':
        mu = params['mu']
        beta = params['beta']
        factor_matrix = 1.0 / (1.0 + np.exp((_distance_matrix - mu) / beta))
    
    else:
        raise ValueError(f"不支持的体积电导建模方法: {method}")

    # 对角线置为1（自我连接）
    np.fill_diagonal(factor_matrix, 1.0)
    return factor_matrix

def cm_rebuilding(cms, distance_matrix, params, model='exponential',
                  model_rcm='linear', fm_normalization=True,
                  rcm_normalization=False):
    """
    Rebuild connectivity matrices using distance-based factor modeling.

    Parameters
    ----------
    cms : np.ndarray
        Original connectivity matrices, shape (N, H, W).
    distance_matrix : np.ndarray
        Electrode distance matrix, shape (H, W).
    params : dict
        Model parameters, including scale_a.
    model : str, default='exponential'
        Distance-factor modeling method.
    model_rcm : {'differ', 'linear'}, default='linear'
        Reconstruction method:
        - differ: RCM = CM - FM
        - linear: RCM = CM + scale_a * FM
    fm_normalization : bool, default=True
        Whether to normalize the factor matrix.
    rcm_normalization : bool, default=False
        Whether to normalize the absolute reconstructed matrices.

    Returns
    -------
    cms_rebuilt : np.ndarray
        Reconstructed connectivity matrices, shape (N, H, W).
    """

    # Validate parameters
    supported_models = [
        'exponential', 'gaussian', 'inverse',
        'generalized_gaussian', 'power_law',
        'rational_quadratic', 'sigmoid'
    ]

    if model not in supported_models:
        raise ValueError(f"Unsupported model: {model}")

    if model_rcm not in ['differ', 'linear']:
        raise ValueError("model_rcm must be 'differ' or 'linear'")

    scale_a = params.get('scale_a', 0)

    # Compute distance-based factor matrix
    factor_matrix = compute_volume_conduction_factors_basic_model(distance_matrix, model, params)

    if fm_normalization:
        factor_matrix = normalize_matrix(factor_matrix)

    # Reconstruct connectivity matrices
    if model_rcm == 'differ':
        cms_rebuilt = cms - factor_matrix

    elif model_rcm == 'linear':
        cms_rebuilt = cms + scale_a * factor_matrix

    # Normalize reconstructed matrices
    if rcm_normalization:
        cms_rebuilt = normalize_matrix(
            np.abs(cms_rebuilt)
        )

    return cms_rebuilt

class param_dmrc:
    """Fitted parameters for the basic linear PCC reconstruction."""

    # SEED parameters from fitted_results(seed,dmrc,pcc).xlsx.
    EXPONENTIAL = {
        "sigma": 0.173712185219582,
        "scale_a": -1.0,
        "loss": 0.05241395226848608,
    }

    GAUSSIAN = {
        "sigma": 0.157542997689587,
        "scale_a": -0.99987502978391,
        "loss": 0.04769555777183642,
    }

    INVERSE = {
        "sigma": 0.1675386914418525,
        "scale_a": -0.9999206782000296,
        "loss": 0.04116364537278346,
        "alpha": 4.997456675955656,
    }

    POWER_LAW = {
        "scale_a": -1.0,
        "loss": 0.03682266859532227,
        "alpha": 8.226572827131791,
    }

    RATIONAL_QUADRATIC = {
        "sigma": 0.1298232373340063,
        "scale_a": -0.9991777421003011,
        "loss": 0.04891889552779242,
        "alpha": 2.616119297454412,
    }

    GENERALIZED_GAUSSIAN = {
        "sigma": 0.1932879073739116,
        "scale_a": -1.0,
        "loss": 0.03721690638512987,
        "beta": 4.995743525464629,
    }

    SIGMOID = {
        "scale_a": -0.9953009534901874,
        "loss": 0.05255826695132423,
        "beta": 0.100573887117508,
        "mu": 0.1582904132597903,
    }

    # Yi2014 parameters from fitted_results(yi2014,dmrc,pcc).xlsx.
    _YI2014 = {
        "EXPONENTIAL": {
            "sigma": 0.2465988643602938,
            "scale_a": -0.7876077169487626,
            "loss": 0.162499248214639,
        },
        "RATIONAL_QUADRATIC": {
            "sigma": 0.5251341254858244,
            "scale_a": -1.0,
            "loss": 0.1594567025984877,
            "alpha": 6.234099887368148,
        },
        "GENERALIZED_GAUSSIAN": {
            "sigma": 0.6344307752382313,
            "scale_a": -1.0,
            "loss": 0.09134994753615394,
            "beta": 4.995454470129399,
        },
        "SIGMOID": {
            "scale_a": -0.2052108797978538,
            "loss": 0.1667086221005387,
            "beta": 0.1434262648809822,
            "mu": 0.4434989639651339,
        },
    }


    @classmethod
    def get(cls, model, include_loss=False, *, dataset="seed"):
        """Return a copy of the fitted PCC parameters for the requested dataset."""
        dataset = dataset.lower()
        model = model.upper()
        if dataset == "seed":
            parameters = getattr(cls, model, None)
        elif dataset == "yi2014":
            parameters = cls._YI2014.get(model)
        else:
            raise ValueError(f"No fitted DMRC parameters for dataset {dataset!r}.")

        if not isinstance(parameters, dict) or "scale_a" not in parameters:
            raise ValueError(f"No fitted DMRC parameters for {dataset} kernel {model!r}.")
        result = parameters.copy()
        if not include_loss:
            result.pop("loss", None)
        return result
