"""Read the fitted parameter workbooks used by DMRC."""

from pathlib import Path

import pandas as pd

from .utils_validation import PathDefinition


def read_fitted_params(file_path, model):
    fitted = pd.read_excel(file_path).set_index("method")
    return fitted.loc[model.upper()].to_dict()


def read_subnetwork_params(model, model_fm, model_rcm, folder, method, feature):
    directory = Path(PathDefinition.ROOT["code"]) / "modeling_vce_residual" / "fitted_results" / folder
    if method == "competing":
        return read_fitted_params(directory / f"fitted_results({model_fm.lower()}).xlsx", model)
    if method != "residual":
        raise ValueError(f"Unsupported fitting method: {method}")

    identifier = f"{model_fm.lower()}_fm_{model_rcm.lower()}_rcm"
    legacy = directory / f"fitted_results({identifier}).xlsx"
    if feature is None:
        return read_fitted_params(legacy, model)
    feature = feature.lower()
    named = directory / f"fitted_results(dmrc,{identifier},{feature}).xlsx"
    # Historical workbooks without a feature suffix contain the PCC fits.
    path = legacy if feature == "pcc" and not named.is_file() else named
    return read_fitted_params(path, model)
