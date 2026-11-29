# -*- coding: utf-8 -*-
"""
Created on Fri May 29 22:30:19 2026

@author: 18307
"""

from pathlib import Path

import numpy as np
import pandas as pd

import torch
import cnn_validation
from models import models

# %% Competing Methods
from utils_dmrc.feature_workflow import read_seed_labels, read_seed_window_labels
from utils import utils_feature_loading
from utils.utils_feature_loading import read_recording_labels
from utils.utils_validation import PathDefinition, Validation
from utils_advanced.label_translation import select_classification_task
from utils_dmrc.dmrc import param_dmrc
from utils.utils_fitted_params import read_fitted_params
from utils.tool_read_params_save_xlsx import save_to_xlsx_fitting, save_to_xlsx_sheet
def cnn_subnetworks_evaluation_circle_original_cm(feature_cm='pcc', normalization_for_train=False,
                                                  subject_range=range(6,16), experiment_range=range(1,4),
                                                  node_retention_list=None,
                                                  save=False):
    if node_retention_list is not None:
        channel_selects = {'gamma': node_retention_list,
                           'beta': node_retention_list,
                           'alpha': node_retention_list
                           }
        node_retention_number = len(node_retention_list)
    
    # for traning and testing in CNN
    # labels
    labels = read_seed_labels()
    y = torch.tensor(np.array(labels)).view(-1)
    
    # data and evaluation circle
    all_results_list = []
    for sub in subject_range:
        for ex in experiment_range:
            subject_id = f"sub{sub}ex{ex}"
            print(f"Evaluating {subject_id}...")

            # CM/H5
            features = utils_feature_loading.read_features('seed', subject_id, feature_cm)
            alpha = features['alpha']
            beta = features['beta']
            gamma = features['gamma']

            # Normalization before training
            if normalization_for_train:
                alpha = feature_engineering.normalize_matrix(alpha)
                beta = feature_engineering.normalize_matrix(beta)
                gamma = feature_engineering.normalize_matrix(gamma)

            # Selected CM           
            alpha_selected = alpha[:,channel_selects['alpha'],:][:,:,channel_selects['alpha']]
            beta_selected = beta[:,channel_selects['beta'],:][:,:,channel_selects['beta']]
            gamma_selected = gamma[:,channel_selects['gamma'],:][:,:,channel_selects['gamma']]
            
            x_selected = np.stack((alpha_selected, beta_selected, gamma_selected), axis=1)
            
            # cnn model
            cnn_model = models.CNN_2layers_adaptive_maxpool_3()
            
            # traning and testing
            result_CM = cnn_validation.cnn_cross_validation(cnn_model, x_selected, y)
            
            # Flatten result and add identifier
            result_flat = {'Identifier': subject_id, **result_CM}
            all_results_list.append(result_flat)
            
    # Convert list of dicts to DataFrame
    df_results = pd.DataFrame(all_results_list)
    
    # Compute mean of all numeric columns (excluding Identifier)
    mean_row = df_results.select_dtypes(include=[np.number]).mean().to_dict()
    mean_row['Identifier'] = 'Average'
    
    # Std
    std_row = df_results.select_dtypes(include=[np.number]).std(ddof=0).to_dict()
    std_row['Identifier'] = 'Std'
    
    df_results = pd.concat([df_results, pd.DataFrame([mean_row, std_row])], ignore_index=True)
    
    # Summary
    df_summary = pd.DataFrame([mean_row, std_row])
    summary_transpose = {
        "accuracy_avg": df_summary["accuracy"][0],
        "acc_std": df_summary["accuracy"][1],

        "f1_score_avg": df_summary["f1_score"][0],
        "f1_std": df_summary["f1_score"][1],

        "recall_avg": df_summary["recall"][0],
        "recall_std": df_summary["recall"][1],

        "loss_avg": df_summary["loss"][0],
        "loss_std": df_summary["loss"][1],
    }

    df_summary_transpose = pd.DataFrame([summary_transpose])
    
    # Save
    if save:        
        folder_name = Path(PathDefinition.ROOT["code"]) / "modeling_vce_residual" / 'results_(stress_test)_original'
        file_name = f'cnn_evaluation(stress_test)_{feature_cm}_origin.xlsx'
        sheet_name = f'nrn_{node_retention_number}'
        
        save_to_xlsx_sheet(df_results, folder_name, file_name, sheet_name)
        
        # Save Summary
        save_to_xlsx_sheet(df_summary, folder_name, file_name, "summary")
        save_to_xlsx_sheet(df_summary_transpose, folder_name, file_name, "summary_t")  
        
    return df_results

from feature_engineering_slf import read_fcs as read_fcs_slf
def cnn_subnetworks_evaluation_circle_competing_signal_level(feature_cm='pcc', normalization_for_train=False,
                                                             method='Surface_Laplacian_Filtering', 
                                                             subject_range=range(6,16), experiment_range=range(1,4), 
                                                             node_retention_list=None,
                                                             save=False):
    if method.lower() == 'surface_laplacian_filtering':
        # _method = 'slf'
        folder_name='functional_connectivity_slfed'
    elif method.lower() == 'spatio_spectral_decomposition':
        # _method = 'ssd'
        folder_name='functional_connectivity_ssded'
        
    # subnetwork extraction----start
    if node_retention_list is not None:
        channel_selects = {'gamma': node_retention_list,
                           'beta': node_retention_list,
                           'alpha': node_retention_list
                           }
        node_retention_number = len(node_retention_list)
    # subnetwork extraction----end
    
    # labels
    labels = read_seed_labels()
    y = torch.tensor(np.array(labels)).view(-1)
    
    # data and evaluation circle
    all_results_list = []
    
    for sub in subject_range:
        for ex in experiment_range:
            subject_id = f"sub{sub}ex{ex}"
            print(f"Evaluating {subject_id}...")
            
            # RCM/H5
            features = read_fcs_slf('seed', subject_id, feature_cm, folder_name=folder_name)
            alpha = features['alpha']
            beta = features['beta']
            gamma = features['gamma']
            
            # Normalization before training
            if normalization_for_train:
                alpha = feature_engineering.normalize_matrix(alpha)
                beta = feature_engineering.normalize_matrix(beta)
                gamma = feature_engineering.normalize_matrix(gamma)
            
            # subnetworks
            alpha_rebuilded = alpha[:,channel_selects['alpha'],:][:,:,channel_selects['alpha']]
            beta_rebuilded = beta[:,channel_selects['beta'],:][:,:,channel_selects['beta']]
            gamma_rebuilded = gamma[:,channel_selects['gamma'],:][:,:,channel_selects['gamma']]
            
            x_rebuilded = np.stack((alpha_rebuilded, beta_rebuilded, gamma_rebuilded), axis=1)
            
            # cnn model
            cnn_model = models.CNN_2layers_adaptive_maxpool_3()
            # traning and testing
            result_RCM = cnn_validation.cnn_cross_validation(cnn_model, x_rebuilded, y)
            
            # Flatten result and add identifier
            result_flat = {'Identifier': subject_id, **result_RCM}
            all_results_list.append(result_flat)
            
    # Convert list of dicts to DataFrame
    df_results = pd.DataFrame(all_results_list)
    
    # Compute mean of all numeric columns (excluding Identifier)
    mean_row = df_results.select_dtypes(include=[np.number]).mean().to_dict()
    mean_row['Identifier'] = 'Average'
    
    # Std
    std_row = df_results.select_dtypes(include=[np.number]).std(ddof=0).to_dict()
    std_row['Identifier'] = 'Std'
    
    df_results = pd.concat([df_results, pd.DataFrame([mean_row, std_row])], ignore_index=True)
    
    # Summary
    df_summary = pd.DataFrame([mean_row, std_row])
    summary_transpose = {
        "accuracy_avg": df_summary["accuracy"][0],
        "acc_std": df_summary["accuracy"][1],

        "f1_score_avg": df_summary["f1_score"][0],
        "f1_std": df_summary["f1_score"][1],

        "recall_avg": df_summary["recall"][0],
        "recall_std": df_summary["recall"][1],

        "loss_avg": df_summary["loss"][0],
        "loss_std": df_summary["loss"][1],
    }

    df_summary_transpose = pd.DataFrame([summary_transpose])

    # Save
    if save:        
        folder_name = Path(PathDefinition.ROOT["code"]) / "modeling_vce_residual" / 'results_(stress_test)_comps'
        file_name = f'cnn_evaluation(stress_test)_{feature_cm}_by_{method}.xlsx'
        sheet_name = f'nrn_{node_retention_number}'
        
        save_to_xlsx_sheet(df_results, folder_name, file_name, sheet_name)
        
        # Save Summary
        save_to_xlsx_sheet(df_summary, folder_name, file_name, "summary")
        save_to_xlsx_sheet(df_summary_transpose, folder_name, file_name, "summary_t")  
        
    return df_results

from utils_dmrc import feature_workflow as feature_engineering
from utils_dmrc.optimization_dmrc import cm_rebuilding_competing
def cnn_subnetworks_evaluation_circle_competing_network_level(projection_params={"source": "auto", "type": "3d_euclidean"}, 
                                                              feature_cm='pcc', normalization_for_train=False,
                                                              model='Generalized_Surface_Laplacian', model_fm='basic',
                                                              param='fitted_results_competing(sub1_sub5_joint_band)',
                                                              subject_range=range(6,16), experiment_range=range(1,4), 
                                                              node_retention_list=None,
                                                              save=False):
    # distance matrix
    _, dm = feature_engineering.compute_distance_matrix(dataset="seed", projection_params={"type": "3d_euclidean"}, visualize=True)
    dm = feature_engineering.normalize_matrix(dm)
    
    # parameters for construction of FM and RCM
    param = read_params(model, model_fm, method='competing', feature=feature_cm)
    global para
    para = param
    
    # subnetwork extraction----start
    if node_retention_list is not None:
        channel_selects = {'gamma': node_retention_list,
                           'beta': node_retention_list,
                           'alpha': node_retention_list
                           }
        node_retention_number = len(node_retention_list)
    # subnetwork extraction----end
    
    # labels
    labels = read_seed_labels()
    y = torch.tensor(np.array(labels)).view(-1)
    
    # data and evaluation circle
    all_results_list = []
    
    for sub in subject_range:
        for ex in experiment_range:
            subject_id = f"sub{sub}ex{ex}"
            print(f"Evaluating {subject_id}...")
            
            # CM/H5
            features = utils_feature_loading.read_features('seed', subject_id, feature_cm)
            alpha = features['alpha']
            beta = features['beta']
            gamma = features['gamma']

            # RCM
            alpha_rebuilded = cm_rebuilding_competing(alpha, dm, param, model)
            beta_rebuilded = cm_rebuilding_competing(beta, dm, param, model)
            gamma_rebuilded = cm_rebuilding_competing(gamma, dm, param, model)
            
            # Normalization before training
            if normalization_for_train:
                alpha_rebuilded = feature_engineering.normalize_matrix(alpha_rebuilded)
                beta_rebuilded = feature_engineering.normalize_matrix(beta_rebuilded)
                gamma_rebuilded = feature_engineering.normalize_matrix(gamma_rebuilded)
            
            # subnetworks
            alpha_rebuilded = alpha_rebuilded[:,channel_selects['alpha'],:][:,:,channel_selects['alpha']]
            beta_rebuilded = beta_rebuilded[:,channel_selects['beta'],:][:,:,channel_selects['beta']]
            gamma_rebuilded = gamma_rebuilded[:,channel_selects['gamma'],:][:,:,channel_selects['gamma']]
            
            x_rebuilded = np.stack((alpha_rebuilded, beta_rebuilded, gamma_rebuilded), axis=1)
            
            # cnn model
            cnn_model = models.CNN_2layers_adaptive_maxpool_3()
            # traning and testing
            result_RCM = cnn_validation.cnn_cross_validation(cnn_model, x_rebuilded, y)
            
            # Flatten result and add identifier
            result_flat = {'Identifier': subject_id, **result_RCM}
            all_results_list.append(result_flat)
            
    # Convert list of dicts to DataFrame
    df_results = pd.DataFrame(all_results_list)
    
    # Compute mean of all numeric columns (excluding Identifier)
    mean_row = df_results.select_dtypes(include=[np.number]).mean().to_dict()
    mean_row['Identifier'] = 'Average'
    
    # Std
    std_row = df_results.select_dtypes(include=[np.number]).std(ddof=0).to_dict()
    std_row['Identifier'] = 'Std'
    
    df_results = pd.concat([df_results, pd.DataFrame([mean_row, std_row])], ignore_index=True)
    
    # Summary
    df_summary = pd.DataFrame([mean_row, std_row])
    summary_transpose = {
        "accuracy_avg": df_summary["accuracy"][0],
        "acc_std": df_summary["accuracy"][1],

        "f1_score_avg": df_summary["f1_score"][0],
        "f1_std": df_summary["f1_score"][1],

        "recall_avg": df_summary["recall"][0],
        "recall_std": df_summary["recall"][1],

        "loss_avg": df_summary["loss"][0],
        "loss_std": df_summary["loss"][1],
    }

    df_summary_transpose = pd.DataFrame([summary_transpose])

    # Save
    if save:        
        folder_name = Path(PathDefinition.ROOT["code"]) / "modeling_vce_residual" / 'results_(stress_test)_comps'
        file_name = f'cnn_evaluation(stress_test)_{feature_cm}_by_{model}.xlsx'
        sheet_name = f'nrn_{node_retention_number}'
        
        save_to_xlsx_sheet(df_results, folder_name, file_name, sheet_name)
        
        # Save Summary
        save_to_xlsx_sheet(df_summary, folder_name, file_name, "summary")
        save_to_xlsx_sheet(df_summary_transpose, folder_name, file_name, "summary_t")  
        
    return df_results

# %% DM-RC; Proposed Method
from connectivity_matrix_rebuilding import cm_rebuilding as cm_rebuild
def cnn_subnetworks_evaluation_circle_DM_RC(projection_params={"source": "auto", "type": "3d_euclidean"}, 
                                            feature_cm='pcc', normalization_for_train=False,
                                            model='Exponential', model_fm='basic', model_rcm='linear',
                                            subject_range=None, experiment_range=None,
                                            node_retention_list=None,
                                            save=False, *, dataset="seed", task=None):
    dataset = Validation.validate_dataset(dataset)
    if dataset not in ("seed", "yi2014"):
        raise ValueError("This DMRC evaluation supports SEED and Yi 2014.")
    task = Validation.validate_classification_task(dataset, task)
    if subject_range is None:
        subject_range = range(1, 11) if dataset == "yi2014" else range(6, 16)
    if experiment_range is None:
        experiment_range = range(1, 4) if dataset == "seed" else range(1, 2)
    if dataset == "yi2014" and list(experiment_range) != [1]:
        raise ValueError("Yi 2014 evaluation requires session ex1.")
    # distance matrix
    _, dm = feature_engineering.compute_distance_matrix(dataset=dataset, projection_params=projection_params, visualize=True)
    dm = feature_engineering.normalize_matrix(dm)
    
    # parameters for construction of FM and RCM
    param = read_params(model, model_fm, model_rcm, feature=feature_cm, dataset=dataset)
    
    # subnetwork extraction----start
    retained = slice(None) if node_retention_list is None else node_retention_list
    node_retention_number = dm.shape[0] if node_retention_list is None else len(node_retention_list)
    # subnetwork extraction----end
    
    # data and evaluation circle
    all_results_list = []
    
    for sub in subject_range:
        for ex in experiment_range:
            subject_id = f"sub{sub}ex{ex}"
            print(f"Evaluating {subject_id}...")
            
            # CM/H5
            features, metadata = utils_feature_loading.read_features(
                dataset, subject_id, feature_cm, with_metadata=True
            )
            if dataset == "seed":
                labels, groups = read_seed_window_labels(subject_id, features, metadata)
                num_classes = 3
            else:
                label_frame = read_recording_labels(dataset, subject_id)
                features, labels, groups, num_classes = select_classification_task(
                    dataset, features, label_frame, metadata, task=task
                )
            y = torch.as_tensor(labels, dtype=torch.long)
            alpha = features['alpha']
            beta = features['beta']
            gamma = features['gamma']
            
            # RCM
            alpha_rebuilded = cm_rebuild(alpha, dm, param, model, model_fm, model_rcm, dataset == 'yi2014', False)
            beta_rebuilded = cm_rebuild(beta, dm, param, model, model_fm, model_rcm, dataset == 'yi2014', False)
            gamma_rebuilded = cm_rebuild(gamma, dm, param, model, model_fm, model_rcm, dataset == 'yi2014', False)
            
            # Normalization before training
            if normalization_for_train:
                alpha_rebuilded = feature_engineering.normalize_matrix(alpha_rebuilded)
                beta_rebuilded = feature_engineering.normalize_matrix(beta_rebuilded)
                gamma_rebuilded = feature_engineering.normalize_matrix(gamma_rebuilded)
            
            # subnetworks
            alpha_rebuilded = alpha_rebuilded[:,retained,:][:,:,retained]
            beta_rebuilded = beta_rebuilded[:,retained,:][:,:,retained]
            gamma_rebuilded = gamma_rebuilded[:,retained,:][:,:,retained]
            
            x_rebuilded = np.stack((alpha_rebuilded, beta_rebuilded, gamma_rebuilded), axis=1)
            
            # cnn model
            cnn_model = models.CNN_2layers_adaptive_maxpool_3(num_classes=num_classes)
            # traning and testing
            result_RCM = cnn_validation.cnn_cross_validation(cnn_model, x_rebuilded, y, groups=groups)
            
            # Flatten result and add identifier
            result_flat = {'Identifier': subject_id, **result_RCM}
            all_results_list.append(result_flat)
            
    # Convert list of dicts to DataFrame
    df_results = pd.DataFrame(all_results_list)
    
    # Compute mean of all numeric columns (excluding Identifier)
    mean_row = df_results.select_dtypes(include=[np.number]).mean().to_dict()
    mean_row['Identifier'] = 'Average'
    
    # Std
    std_row = df_results.select_dtypes(include=[np.number]).std(ddof=0).to_dict()
    std_row['Identifier'] = 'Std'
    
    df_results = pd.concat([df_results, pd.DataFrame([mean_row, std_row])], ignore_index=True)
    
    # Summary
    df_summary = pd.DataFrame([mean_row, std_row])
    summary_transpose = {
        "accuracy_avg": df_summary["accuracy"][0],
        "acc_std": df_summary["accuracy"][1],

        "f1_score_avg": df_summary["f1_score"][0],
        "f1_std": df_summary["f1_score"][1],

        "recall_avg": df_summary["recall"][0],
        "recall_std": df_summary["recall"][1],

        "loss_avg": df_summary["loss"][0],
        "loss_std": df_summary["loss"][1],
    }

    df_summary_transpose = pd.DataFrame([summary_transpose])

    # Save
    if save:        
        folder_name = Path(PathDefinition.ROOT["code"]) / "modeling_vce_residual" / 'results_(stress_test)_dmrc'
        file_name = f'cnn_evaluation(stress_test)_{model}_{feature_cm}_({model_fm}_fm_{model_rcm}_rcm).xlsx'
        if dataset != "seed":
            file_name = f"{dataset}_{task}_{file_name}"
        sheet_name = f'nrn_{node_retention_number}'
        
        save_to_xlsx_sheet(df_results, folder_name, file_name, sheet_name)
        
        # Save Summary
        save_to_xlsx_sheet(df_summary, folder_name, file_name, "summary")
        save_to_xlsx_sheet(df_summary_transpose, folder_name, file_name, "summary_t")  
        
    return df_results

def cnn_subnetworks_eval_circle_rcm_intergrated(model_fm='basic', model_rcm='linear', 
                                                feature_cm='pcc', subject_range=range(6,16), 
                                                subnetworks_extract='separate_index', node_retention_list=None, save=False):
    model = list(['exponential', 'gaussian', 'inverse', 'power_law', 'rational_quadratic', 'generalized_gaussian', 'sigmoid'])
    model = list(['exponential', 'rational_quadratic', 'generalized_gaussian', 'sigmoid'])
    
    results_fitting = {}
    for trail in range(0, 4):
    #     # model_=model[trail]
    #     # print(model_)
    
        results_fitting[model[trail]] = cnn_subnetworks_evaluation_circle_DM_RC(
            projection_params={"source": "auto", "type": "3d_euclidean"}, 
            feature_cm=feature_cm, normalization_for_train=True,
            model=model[trail], model_fm=model_fm, model_rcm=model_rcm,
            subject_range=subject_range, experiment_range=range(1,4), 
            node_retention_list=node_retention_list,
            save=save)
    
    return results_fitting

# %% read parameters/save
def read_params(model='exponential', model_fm='basic', model_rcm='differ', 
                method='residual', feature='pcc', *, dataset='seed'):
    dataset = Validation.validate_dataset(dataset)
    if method == "residual" and (model_fm.lower(), model_rcm.lower(), feature.lower()) == ("basic", "linear", "pcc"):
        return param_dmrc.get(model, include_loss=True, dataset=dataset)
    if dataset != "seed":
        raise ValueError(f"No fitted {method} parameters for {dataset}, {feature}, {model_fm}/{model_rcm}.")
    if method == 'residual':
        identifier = f'dmrc,{model_fm.lower()}_fm_{model_rcm.lower()}_rcm,{feature.lower()}'
    elif method == 'competing':
        identifier = f'comps,{model_fm.lower()},{feature.lower()}'
    
    else:
        raise ValueError(f'Unsupported fitting method: {method}')

    file_path = Path(PathDefinition.ROOT["code"]) / "modeling_vce_residual" / 'parameters_optimized' / f'fitted_results({identifier}).xlsx'
    return read_fitted_params(file_path, model)


# %% Execute
ch_index_62 = list(range(1,63))
ch_index_32 = [1,3,4,5,6,8,10,12,14,16,18,20,22,24,26,28,30,32,34,36,38,40,42,44,46,48,50,53,55,59,60,61]
ch_index_16 = [1,3,8,10,12,24,26,28,30,32,44,46,48,59,60,61]
ch_index_8 = [1,3,26,30,44,48,59,61]
ch_index_4 = [1,3,44,48]

ch_index_62 = [ch - 1 for ch in ch_index_62]
ch_index_32 = [ch - 1 for ch in ch_index_32]
ch_index_16 = [ch - 1 for ch in ch_index_16]
ch_index_8 = [ch - 1 for ch in ch_index_8]
ch_index_4 = [ch - 1 for ch in ch_index_4]

if __name__ == '__main__':
    # [ch_index_62, ch_index_32, ch_index_16, ch_index_8, ch_index_4]
    for _list in [ch_index_32, ch_index_16, ch_index_8, ch_index_4]:
        # # Baselines
        # cnn_subnetworks_evaluation_circle_original_cm(feature_cm='pcc', normalization_for_train=True,
        #                                               subject_range=range(6,16), experiment_range=range(1,4),
        #                                               node_retention_list=_list, save=True)
        
        # DM-RCs
        cnn_subnetworks_eval_circle_rcm_intergrated(model_fm='basic', # 'basic'; 'advanced'
                                                    model_rcm='linear', # 'linear'; 'linear_ratio'
                                                    feature_cm='pcc', subject_range=range(1, 16),
                                                    node_retention_list=_list, save=True)
        
        # Competing; GSLF
        cnn_subnetworks_evaluation_circle_competing_network_level(feature_cm='pcc',normalization_for_train=True,
                                                                  model='Generalized_Surface_Laplacian', model_fm='basic', 
                                                                  # 'basic', 'advanced'
                                                                  subject_range=range(6,16),
                                                                  node_retention_list=_list, save=True)

        # competing; GLF
        cnn_subnetworks_evaluation_circle_competing_network_level(feature_cm='pcc',normalization_for_train=True,
                                                                  model='Graph_Laplacian_filtering', model_fm='basic', 
                                                                  # 'basic', 'advanced'
                                                                  subject_range=range(6,16),
                                                                  node_retention_list=_list, save=True)

        # competing; SLF
        cnn_subnetworks_evaluation_circle_competing_signal_level(feature_cm='pcc', normalization_for_train=True,
                                                                 method='Surface_Laplacian_Filtering', 
                                                                 subject_range=range(6,16), 
                                                                 node_retention_list=_list, save=True)

        # competing; SSD
        cnn_subnetworks_evaluation_circle_competing_signal_level(feature_cm='pcc', normalization_for_train=True,
                                                                 method='Spatio_Spectral_Decomposition', 
                                                                 subject_range=range(6,16), 
                                                                 node_retention_list=_list, save=True)
        
    # %% End
    from cnn_val_circle import end_program_actions
    end_program_actions(play_sound=True, shutdown=False, countdown_seconds=120)