# -*- coding: utf-8 -*-
"""
Created on Fri May  2 23:50:20 2025

@author: 18307
"""

from vce_modeling import compute_volume_conduction_factors_basic_model as compute_fm_basic
from vce_modeling import compute_volume_conduction_factors_advanced_model as compute_fm_advanced
from scipy.ndimage import gaussian_filter
from utils_dmrc.dmrc import cm_rebuilding as rebuild_basic
from utils.utils_translation import normalize_matrix

import numpy as np

def cm_rebuilding(cms, distance_matrix, params, model='exponential', model_fm='basic', model_rcm='linear',
                  fm_normalization=True, rcm_normalization=False):
    """
    重建功能连接矩阵（Reconstructed Connectivity Matrices, RCM）。

    参数：
        cms (np.ndarray): 原始功能连接矩阵，形状为 (N, H, W)
        distance_matrix (np.ndarray): 电极距离矩阵，形状为 (H, W)
        params (dict): 参数字典，包括 scale_a, scale_b 等
        model (str): 距离-因子建模方法
        model_fm (str): FM建模方式：basic 或 advanced
        model_rcm (str): RCM建模方式：differ, linear 或 linear_ratio
        normalize (bool): 是否进行归一化处理

    返回：
        cms_rebuilt (np.ndarray): 重建后的功能连接矩阵，形状为 (N, H, W)
    """

    model = model.lower()
    # 参数验证
    supported_models = ['exponential', 'gaussian', 'inverse', 'generalized_gaussian', 'power_law', 'rational_quadratic', 'sigmoid']
    if model not in supported_models:
        raise ValueError(f"Unsupported model: {model}")
    if model_fm not in ['basic', 'advanced']:
        raise ValueError("model_fm must be 'basic' or 'advanced'")
    if model_rcm not in ['differ', 'linear', 'linear_ratio']:
        raise ValueError("model_rcm must be 'differ', 'linear' or 'linear_ratio'")

    if model_fm == 'basic' and model_rcm != 'linear_ratio':
        return rebuild_basic(cms, distance_matrix, params, model, model_rcm,
                             fm_normalization, rcm_normalization)

    scale_a = params.get('scale_a', 0)
    scale_b = params.get('scale_b', 0)

    # 计算距离衰减因子矩阵
    if model_fm == 'basic':
        factor_matrix = compute_fm_basic(distance_matrix, model, params)
    else:
        factor_matrix = compute_fm_advanced(distance_matrix, model, params)

    if fm_normalization:
        factor_matrix = normalize_matrix(factor_matrix)

    # 重建
    if model_rcm == 'differ':
        cms_rebuilt = cms - factor_matrix
    elif model_rcm == 'linear':
        cms_rebuilt = cms + scale_a * factor_matrix
    elif model_rcm == 'linear_ratio':
        e = 1e-6
        smoothed_fm = gaussian_filter(factor_matrix, sigma=1)
        cms_rebuilt = cms + scale_a * factor_matrix + scale_b * cms / (smoothed_fm + e)

    # 归一化（支持批处理）
    if rcm_normalization:
        cms_rebuilt = normalize_matrix(np.abs(cms_rebuilt))

    return cms_rebuilt

def cm_vc(distance_matrix, params, model='exponential', 
          model_fm='basic', fm_normalization=True):
    model = model.lower()
    # 参数验证
    supported_models = ['exponential', 'gaussian', 'inverse', 'generalized_gaussian', 'power_law', 'rational_quadratic', 'sigmoid']
    if model not in supported_models:
        raise ValueError(f"Unsupported model: {model}")
    if model_fm not in ['basic', 'advanced']:
        raise ValueError("model_fm must be 'basic' or 'advanced'")

    # 计算距离衰减因子矩阵
    if model_fm == 'basic':
        factor_matrix = compute_fm_basic(distance_matrix, model, params)
    else:
        factor_matrix = compute_fm_advanced(distance_matrix, model, params)

    if fm_normalization:
        factor_matrix = normalize_matrix(factor_matrix)

    return factor_matrix

def example_usage():
    from utils_dmrc import feature_workflow as feature_engineering
    import numpy as np
    from utils import utils_visualization
    from utils import utils_feature_loading
    _, dm = feature_engineering.compute_distance_matrix(dataset="seed", projection_params={"type": "3d_euclidean"})
    dm = normalize_matrix(dm)
    utils_visualization.draw_projection(dm, 'Distance Matrix')
    
    cms_sample = utils_feature_loading.read_features('seed', 'sub1ex1', 'pcc')
    cm_sample = cms_sample.get('alpha', '')
    utils_visualization.draw_projection(np.mean(cm_sample, axis=0), 'Connectivity Matrix Sample')

    params = {'sigma': 0.2}
    model, model_fm, model_rcm = 'exponential', 'basic', 'differ'
    
    rcm = cm_rebuilding(cm_sample, dm, params, model, model_fm, model_rcm)
    utils_visualization.draw_projection(np.mean(rcm, axis=0), 'Rebuilded Connectivity Matrix Sample')
    
if __name__ == '__main__':
    from utils_dmrc import feature_workflow as feature_engineering
    # example_usage()
    
    import numpy as np
    from utils import utils_visualization
    from utils import utils_feature_loading
    _, dm = feature_engineering.compute_distance_matrix(dataset="seed", projection_params={"type": "3d_euclidean"})
    dm = normalize_matrix(dm)
    utils_visualization.draw_projection(dm, 'Distance Matrix')
    
    cms_sample = utils_feature_loading.read_features('seed', 'sub1ex1', 'pcc')
    cm_sample = cms_sample.get('alpha', '')
    utils_visualization.draw_projection(np.mean(cm_sample, axis=0), 'Connectivity Matrix Sample')

    params = {'sigma': 0.2}
    model, model_fm, model_rcm = 'exponential', 'basic', 'differ'
    
    rcm = cm_rebuilding(cm_sample, dm, params, model, model_fm, model_rcm)
    utils_visualization.draw_projection(np.mean(rcm, axis=0), 'Rebuilded Connectivity Matrix Sample')
    
    # test
    factor_matrix = compute_fm_basic(dm, model, params)
    factor_matrix_norm = normalize_matrix(factor_matrix)
