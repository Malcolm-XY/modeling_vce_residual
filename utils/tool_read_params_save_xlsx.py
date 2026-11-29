"""Export evaluation results to Excel workbooks."""

from pathlib import Path

import numpy as np
import pandas as pd


def _write_sheet(df, file_path, sheet_name):
    file_path.parent.mkdir(parents=True, exist_ok=True)
    if file_path.exists():
        writer_options = {"mode": "a", "if_sheet_exists": "replace"}
    else:
        writer_options = {"mode": "w"}

    with pd.ExcelWriter(file_path, engine="openpyxl", **writer_options) as writer:
        df.to_excel(writer, index=False, sheet_name=sheet_name)


def save_to_xlsx_sheet(df, folder_name, file_name, sheet_name):
    """Append rows to a sheet, creating the workbook or sheet as needed."""
    file_path = Path.cwd() / folder_name / file_name
    if file_path.exists():
        with pd.ExcelFile(file_path, engine="openpyxl") as workbook:
            if sheet_name in workbook.sheet_names:
                existing_df = workbook.parse(sheet_name)
                df = pd.concat([existing_df, df], ignore_index=True)

    _write_sheet(df, file_path, sheet_name)


def save_to_xlsx_fitting(results, subject_range, experiment_range, folder_name, file_name, sheet_name):
    """Write fitting results and their averages, replacing the target sheet."""
    averages = {
        key: np.mean([result[key] for result in results])
        for key in results[0]
    }
    df_results = pd.DataFrame(results)
    df_results.insert(
        0,
        "Subject-Experiment",
        [f"sub{subject}ex{experiment}" for subject in subject_range for experiment in experiment_range],
    )
    df_results.loc["Average"] = ["Average", *averages.values()]

    file_path = Path.cwd() / folder_name / file_name
    _write_sheet(df_results, file_path, sheet_name)