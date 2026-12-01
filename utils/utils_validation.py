# -*- coding: utf-8 -*-
"""
Created on Sat Aug 29 15:38:00 2026

@author: 18307
"""

import os
import re
import warnings

from collections.abc import Mapping

class Validation:
    DATASETS = ("seed", "deap", "dreamer", "yi2014")

    CLASSIFICATION_TASKS = {
        "seed": {
            "default": "valence",
            "tasks": {"valence": ("valence", None)},
            "num_classes": {"valence": 3},
        },
        "dreamer": {
            "default": "valence",
            "default_categories": "ternary",
            "tasks": {name: (name, None) for name in ("valence", "arousal", "dominance")},
        },
        "deap": {
            "default": "valence",
            "default_categories": "ternary",
            "tasks": {name: (name, None) for name in ("valence", "arousal", "dominance", "liking")},
        },
        "yi2014": {
            "default": "left_right_rest",
            "tasks": {
                "left_right": ("label", {1: 0, 2: 1}),
                "left_right_rest": ("label", {1: 0, 2: 1, 7: 2}),
                "left_right_feet": ("label", {1: 0, 2: 1, 4: 2}),
                "imagery_vs_rest": ("label", {**dict.fromkeys(range(1, 7), 0), 7: 1}),
                "compound_vs_rest": ("label", {5: 0, 6: 1, 7: 2}),
                "seven_class": ("label", {code: code - 1 for code in range(1, 8)}),
            },
        },
    }

    FEATURES = ("pcc", "plv", "pli", "spli", "dpli", "sdpli", "wpli", "mi")
    BANDS = ("joint", "theta", "delta", "alpha", "beta", "gamma")
    
    FILE_TYPES = ("ndarray", "DataFrame", "RawEDF", "fif", "bdf")
    
    FILE_STAGES = {
        "dataset",
        "eeg_converted",
        "eeg_preprocessed",
        "eeg_decomposed",
        "functional_connectivity",
        "channel_features",
        "functional_connectivity_average",
        "channel_features_average",
    }
    
    SAMPLING_RATES = {"seed": 200, "deap": 128, "dreamer": 128, "yi2014": 200}
    
    DATASET_INFO = {
        "yi2014": {
            "name": "Yi 2014",
            "subject_count": 10,
            "session_count": 1,
            "trial_seconds": 8,
            "window_interval": (3, 7),
            "classes": {
                1: "left_hand",
                2: "right_hand",
                3: "both_hands",
                4: "both_feet",
                5: "left_hand_right_foot",
                6: "right_hand_left_foot",
                7: "rest",
            },
            "sfreq": 200,
            "preprocessed": True,
            "source_unit": "uV",
            "unit": "V",
            "channel numbers": 60,
        },
        "dreamer": {
            "name": "DREAMER",
            "subject_count": 23,
            "session_count": 1,
            "sfreq": 128,
            "preprocessed": True,
            "source_unit": "uV",
            "unit": "V",
            "channel numbers": 14,
            "filter": {
                "highpass": 4.0,
                "lowpass": 45.0,
                "source": "dataset",
            },
        },
        "deap": {
            "name": "DEAP",
            "subject_count": 32,
            "session_count": 1,
            # Existing FIF exports retained MAT row order but assigned Twente names.
            "legacy_fif_channel_names": (
                "Fp1", "AF3", "F7", "F3", "FC1", "FC5", "T7", "C3",
                "CP1", "CP5", "P7", "P3", "Pz", "PO3", "O1", "Oz",
                "O2", "PO4", "P4", "P8", "CP6", "CP2", "C4", "T8",
                "FC6", "FC2", "F4", "F8", "AF4", "Fp2", "Fz", "Cz",
            ),
            "sfreq": 128,
            "preprocessed": True,
            "source_unit": "uV",
            "unit": "V",
            "channel numbers": 32,
            "filter": {
                "highpass": 4.0,
                "lowpass": 45.0,
                "source": "dataset",
            },
        },
        "seed": {
            "name": "SEED",
            "subject_count": 15,
            "session_count": 3,
            "sfreq": 200,
            "preprocessed": True,
            "source_unit": "uV",
            "unit": "V",
            "channel numbers": 62,
            "filter": {
                "highpass": None,
                "lowpass": 75.0,
                "source": "dataset",
            },
        },
    }
    
    IDENTIFIER_PATTERN = re.compile(r"^sub(?P<subject>\d+)ex(?P<experiment>\d+)$", re.IGNORECASE)
    IDENTIFIER_PATTERN_1 = re.compile(r"^s(?P<subject>\d+)$", re.IGNORECASE)
    IDENTIFIER_PATTERN_2 = re.compile(
        r"^avg_sub(?P<subject_start>\d+)ex(?P<experiment_start>\d+)_sub(?P<subject_end>\d+)ex(?P<experiment_end>\d+)$",
        re.IGNORECASE)
    IDENTIFIER_PATTERN_3 = re.compile("average", re.IGNORECASE)
    
    @classmethod
    def report(cls):
        print("Validation configuration")
        print("-" * 40)
    
        print(f"Datasets      : {', '.join(cls.DATASETS)}")
        print(f"Features      : {', '.join(cls.FEATURES)}")
        print(f"Bands         : {', '.join(cls.BANDS)}")
        print(f"File types    : {', '.join(cls.FILE_TYPES)}")
        print(f"File stages    : {', '.join(cls.FILE_STAGES)}")
    
        print("\nSampling rates:")
        for dataset, rate in cls.SAMPLING_RATES.items():
            print(f"  {dataset:<10}: {rate} Hz")
    
        print("\nIdentifier format:")
        print("  sub<number>ex<number>")
        print("  Example: sub1ex2")
        
        print("-" * 40, "\n")
        
    @staticmethod
    def _validate(value, reference, term):
        if value not in reference:
            raise ValueError(f"Invalid {term} '{value}'. "f"Supported {term}s: {', '.join(reference)}")
        return value
    
    @classmethod
    def validate_classification_task(cls, dataset, task=None):
        """Return a supported task name, using the configured default if omitted."""
        dataset = cls.validate_dataset(dataset)
        config = cls.CLASSIFICATION_TASKS[dataset]
        task = config["default"] if task is None else task
        if not isinstance(task, str) or task not in config["tasks"]:
            available = ", ".join(config["tasks"])
            raise ValueError(f"Unknown classification task {task!r} for {dataset}. Available: {available}.")
        return task

    @classmethod
    def validate_categories(cls, dataset, categories=None):
        """Validate rating categories and resolve the dataset default."""
        dataset = cls.validate_dataset(dataset)
        default = cls.CLASSIFICATION_TASKS[dataset].get("default_categories")
        if categories is None:
            return default
        if default is None:
            raise ValueError(f"{dataset} does not accept categories; omit the argument.")
        if not isinstance(categories, str) or categories not in ("binary", "ternary"):
            raise ValueError(f"Expected binary or ternary categories for {dataset}, got {categories!r}.")
        return categories

    @classmethod
    def validate_dataset(cls, value:str):
        value = value.lower()
        return cls._validate(value, cls.DATASETS, "DATASET")
        
    @classmethod
    def validate_feature(cls, value:str):
        value = value.lower()
        return cls._validate(value, cls.FEATURES, "FEATURE")
    
    @classmethod
    def validate_bands(cls, value:str):
        value = value.lower()
        return cls._validate(value, cls.BANDS, "BANDS")
    
    @classmethod
    def validate_file_type(cls, value:str):
        # value = value.lower()
        return cls._validate(value, cls.FILE_TYPES, "FILE_TYPES")
    
    @classmethod
    def validate_file_stages(cls, value:str):
        return cls._validate(value, cls.FILE_STAGES, "FILE_STAGES")
    
    @classmethod
    def validate_identifier(cls, value: str | None):
        if value is None:
            warnings.warn("NoneType 'identifier' detected during validation.")
            return None
    
        patterns = [
            cls.IDENTIFIER_PATTERN,
            cls.IDENTIFIER_PATTERN_1,
            cls.IDENTIFIER_PATTERN_2,
            cls.IDENTIFIER_PATTERN_3,
        ]
    
        for pattern in patterns:
            if pattern.fullmatch(value):
                return value.lower()
    
        raise ValueError(
            f"Invalid identifier '{value}'. "
            "Expected formats: "
            "'sub<number>ex<number>', "
            "'s<number>', or "
            "'avg_sub<number>ex<number>_sub<number>ex<number>'. "
            "Examples: 'sub1ex2', 's01', 'avg_sub1ex1_sub2ex3'."
        )
    
    @classmethod
    def retrive_sampling_rate(cls, dataset:str):
        return cls.SAMPLING_RATES[dataset]

class PathDefinition:
    # global ROOT
    # global DATASET_ROOT
    # global CONVERTED
    # global PREPROCESSED
    # global DECOMPOSED
    
    _BASE = os.path.dirname(os.path.abspath(__file__))
    
    ROOT = {
        "data": os.path.abspath(os.path.join(_BASE, "../../../Research_Data")),
        "code": os.path.abspath(os.path.join(_BASE, "../../../Research_Engineering")),
    }

    # Dataset=================================================
    DATASET_ROOT = {"seed": os.path.join(ROOT["data"], "SEED_test"),
                    "dreamer": os.path.join(ROOT["data"], "DREAMER_test"),
                    "deap": os.path.join(ROOT["data"], "DEAP_test"),
                    "yi2014": os.path.join(ROOT["data"], "Yi2014_test"),}

    DATASET = {name: os.path.join(root, "DATASET") for name, root in DATASET_ROOT.items()}

    CONVERTED = {name: os.path.join(root, "eeg_converted") for name, root in DATASET_ROOT.items()}

    PREPROCESSED = {name: os.path.join(root, "eeg_preprocessed") for name, root in DATASET_ROOT.items()}

    DECOMPOSED = {name: os.path.join(root, "eeg_decomposed") for name, root in DATASET_ROOT.items()}
    
    # Labels===================================================
    LABELS = {name: os.path.join(root, "labels") for name, root in DATASET_ROOT.items()}
    
    # Raw dataset/Original dataset=============================
    _RAW_DATASET_CONFIG = {
        "seed": "sub{argument_1}ex{argument_2}.mat",
        "dreamer": "DREAMER.mat",
        "deap": "s{argument_1:02d}.mat",
        "yi2014": "subject_{argument_1}.mat",
    }
    
    @classmethod
    def retrive_raw_dataset(cls, dataset, argument_1=None, argument_2=None):
        dataset_path = cls.retrieve_path("dataset", dataset)
    
        filename = cls._RAW_DATASET_CONFIG[dataset].format(
            argument_1=argument_1,
            argument_2=argument_2
        )
    
        return os.path.join(dataset_path, filename)
        
    # Additional information===================================       
    ELECTRODE_DISTRIBUTIONS = {
        name: os.path.join(root, "electrode_distributions")
        for name, root in DATASET_ROOT.items()
    }

    _ELECTRODE_CONFIG = {
        "seed": [62, 32, 16, 8, 4],
        "dreamer": [14, 8, 4],
        "deap": [32, 16, 8, 4],
    }

    ELECTRODE_DISTRIBUTION_FILE = {}

    for name, channel_counts in _ELECTRODE_CONFIG.items():
        ELECTRODE_DISTRIBUTION_FILE[name] = {}

        for channels in channel_counts:
            ELECTRODE_DISTRIBUTION_FILE[name][channels] = os.path.join(
                ELECTRODE_DISTRIBUTIONS[name],
                f"biosemi64_{channels}_channels_original_distribution.txt"
            )

    ELECTRODE_DISTRIBUTION_FILE["yi2014"] = {
        60: os.path.join(
            ELECTRODE_DISTRIBUTIONS["yi2014"],
            "standard_1005_60_channels_original_distribution.txt",
        )
    }

    # Features=================================================
    # global FEATURE_ROOT
    # global FEATURES
    # global FUNCTIONAL_CONNECTIVITY
    # global CHANNEL_FEATURE
    
    FEATURE_ROOT = {
        "functional_connectivity": {
            name: os.path.join(root, "functional_connectivity")
            for name, root in DATASET_ROOT.items()},

        "channel_features": {
            name: os.path.join(root, "channel_features")
            for name, root in DATASET_ROOT.items()},
    }
    
    # Funtional connectivity configuration
    _FUNCTIONAL_CONNECTIVITY_CONFIG = {"pcc": "pcc_h5", "plv": "plv_h5", 
                                       "pli": "pli_h5", "wpli": "wpli_h5",
                                       "dpli": "dpli_h5", "sdpli": "sdpli_h5",
                                       "mi": "mi_h5", "spli": "spli_h5",}
    
    _DATASET_LIST =  Validation.DATASETS # ["seed", "dreamer", "deap"]
    
    FUNCTIONAL_CONNECTIVITY = {}
    for feature, directoty in _FUNCTIONAL_CONNECTIVITY_CONFIG.items():
        for dataset in _DATASET_LIST:
            if FUNCTIONAL_CONNECTIVITY.get(feature) is None:
                FUNCTIONAL_CONNECTIVITY[feature] = {}
            
            FUNCTIONAL_CONNECTIVITY[feature].update({
                dataset: os.path.join(FEATURE_ROOT["functional_connectivity"][dataset], 
                                  directoty)})
    
    # Channel feature configuration
    _CHANNEL_FEATURE_CONFIG = {"psd": "psd_h5", 
                               "de": "de_h5",
                               "psd_lds": "psd_lds_h5", 
                               "de_lds": "de_lds_h5",}
    
    CHANNEL_FEATURES = {}
    for feature, directoty in _CHANNEL_FEATURE_CONFIG.items():
        for dataset in _DATASET_LIST:
            if CHANNEL_FEATURES.get(feature) is None:
                CHANNEL_FEATURES[feature] = {}
            
            CHANNEL_FEATURES[feature].update({
                dataset: os.path.join(FEATURE_ROOT["channel_features"][dataset], 
                                  directoty)})
    
    @staticmethod
    def _normalize_path(path):
        """
        Return a normalized absolute filesystem path.
    
        On Windows, ``os.path.normcase`` also normalizes capitalization,
        so differently-cased representations of the same path are handled
        consistently.
    
        Examples
        --------
        Windows:
            F:\\RnD_Repo\\Project
            f:\\rnd_repo\\project
    
        both normalize to the same representation.
        """
        if path is None:
            return None
    
        path = os.fspath(path)
    
        return os.path.normcase(
            os.path.normpath(
                os.path.abspath(path)
            )
        )
    
    @classmethod
    def _path_status(cls, path):
        """
        Return a human-readable status for a filesystem path.
    
        The path is normalized before checking so that capitalization and
        path formatting are handled consistently across the reports.
        """
        if path is None:
            return "MISSING"
    
        path = cls._normalize_path(path)
    
        if os.path.isfile(path):
            return "FILE"
    
        if os.path.isdir(path):
            return "DIR"
    
        if os.path.exists(path):
            return "EXISTS"
        
        return "MISSING"
      
    @staticmethod
    def _flatten_paths(mapping, prefix=""):
        """
        Recursively flatten nested mappings.
    
        Example
        -------
        {
            "pcc": {
                "seed": "/path/to/seed"
            }
        }
    
        becomes:
    
            ("pcc.seed", "/path/to/seed")
        """
        if not isinstance(mapping, Mapping):
            yield prefix, mapping
            return
    
        for key, value in mapping.items():
            name = f"{prefix}.{key}" if prefix else str(key)
    
            if isinstance(value, Mapping):
                yield from PathDefinition._flatten_paths(
                    value,
                    prefix=name,
                )
            else:
                yield name, value
    
    @classmethod
    def report(cls):
        """
        Print a compact overview of the main project/data paths.
    
        Paths are normalized before being displayed so that Windows path
        capitalization is consistent throughout the report.
        """
        sections = {
            "ROOT": cls.ROOT,
            "DATASET_ROOT": cls.DATASET_ROOT,
            "DATASET": cls.DATASET,
            "CONVERTED": cls.CONVERTED,
            "PREPROCESSED": cls.PREPROCESSED,
            "DECOMPOSED": cls.DECOMPOSED,
            "FUNCTIONAL_CONNECTIVITY": cls.FUNCTIONAL_CONNECTIVITY,
            "CHANNEL_FEATURES": cls.CHANNEL_FEATURES,
        }
    
        print("=" * 80)
        print("PATH DEFINITION REPORT")
        print("=" * 80)
    
        base = cls._normalize_path(cls._BASE)
    
        print(f"Base directory : {base}")
        print()
    
        total = 0
        existing = 0
    
        for section_name, mapping in sections.items():
            print(f"[{section_name}]")
    
            for name, path in cls._flatten_paths(mapping):
                normalized_path = cls._normalize_path(path)
                
                status = cls._path_status(normalized_path)
    
                total += 1
    
                if status != "MISSING":
                    existing += 1
    
                marker = "✓" if status != "MISSING" else "✗"
    
                print(
                    f"  {marker} " f"{name:<8} "
                    f"[{status}] " # f"[{status:<7}] "
                    f"{normalized_path}"
                )
    
            print()
    
        print("-" * 80)
        print(
            f"Summary: {existing}/{total} configured paths exist "
            f"({total - existing} missing)"
        )
        print("=" * 80)
    
    @classmethod
    def report_detailed(cls):
        """
        Print all configured paths, including nested feature paths.
    
        Paths are normalized before checking and displaying them so that
        different Windows capitalization does not produce inconsistent
        report output.
        """
        sections = {
            "ROOT": cls.ROOT,
            "DATASET_ROOT": cls.DATASET_ROOT,
            "DATASET": cls.DATASET,
            "CONVERTED": cls.CONVERTED,
            "PREPROCESSED": cls.PREPROCESSED,
            "DECOMPOSED": cls.DECOMPOSED,
            "ELECTRODE_DISTRIBUTIONS": cls.ELECTRODE_DISTRIBUTIONS,
            "ELECTRODE_DISTRIBUTION_FILE":
                cls.ELECTRODE_DISTRIBUTION_FILE,
            "FUNCTIONAL_CONNECTIVITY": cls.FUNCTIONAL_CONNECTIVITY,
            "CHANNEL_FEATURES": cls.CHANNEL_FEATURES,
        }
    
        print("=" * 100)
        print("DETAILED PATH DEFINITION REPORT")
        print("=" * 100)
        print("Python file base directory:")
        print(f"  {cls._normalize_path(cls._BASE)}")
        print()
    
        total = 0
        files = 0
        directories = 0
        other_existing = 0
        missing = 0
    
        for section_name, mapping in sections.items():
            print(f"[{section_name}]")
            print("-" * 100)
    
            for name, path in cls._flatten_paths(mapping):
                normalized_path = cls._normalize_path(path)
                status = cls._path_status(normalized_path)
    
                total += 1
    
                if status == "FILE":
                    files += 1
                    marker = "✓"
    
                elif status == "DIR":
                    directories += 1
                    marker = "✓"
    
                elif status == "EXISTS":
                    other_existing += 1
                    marker = "✓"
    
                else:
                    missing += 1
                    marker = "✗"
    
                print(
                    f"{marker} "
                    f"{name:<10} "
                    f"{status:<8} "
                    f"{normalized_path}"
                )
    
            print()
    
        print("=" * 100)
        print("SUMMARY")
        print("-" * 100)
        print(f"Configured paths : {total}")
        print(f"Directories      : {directories}")
        print(f"Files            : {files}")
    
        if other_existing:
            print(f"Other existing   : {other_existing}")
    
        print(f"Missing          : {missing}")
        print("=" * 100)
        
    @classmethod
    def retrieve_path(cls, argument, dataset=None, feature=None):
        """
        Retrieve a configured path.
    
        Parameters
        ----------
        argument : str
            Path category. Supported values:
            - "dataset"
            - "converted_eeg"
            - "preprocessed_eeg"
            - "decomposed_eeg"
            - "functional_connectivity"
            - "channel_features"
            - "functional_connectivity_average"
            - "channel_features_average"
            - "labels"
            
        dataset : str, optional
            Dataset name, e.g. "seed", "dreamer", "deap".
    
        feature : str, optional
            Feature name, e.g. "pcc", "plv", "pli", "psd", "de".
    
        Returns
        -------
        str or dict
            The requested path. If dataset or feature is omitted where
            appropriate, the corresponding dictionary is returned.
        """
    
        legal_arguments = {
            "dataset",
            "eeg_converted",
            "eeg_preprocessed",
            "eeg_decomposed",
            "functional_connectivity",
            "channel_features",
            "labels"
        }
    
        if argument not in legal_arguments:
            raise ValueError(
                f"Unknown path argument: {argument!r}. "
                f"Expected one of {sorted(legal_arguments)}."
            )
    
        # ------------------------------------------------------------
        # Dataset-level paths
        # ------------------------------------------------------------
        simple_paths = {
            "dataset": cls.DATASET,
            "eeg_converted": cls.CONVERTED,
            "eeg_preprocessed": cls.PREPROCESSED,
            "eeg_decomposed": cls.DECOMPOSED,
            "labels": cls.LABELS
        }
    
        if argument in simple_paths:
            mapping = simple_paths[argument]
    
            if dataset is None:
                return mapping
    
            dataset = dataset.lower()
    
            if dataset not in mapping:
                raise ValueError(
                    f"Unknown dataset: {dataset!r}. "
                    f"Expected one of {sorted(mapping.keys())}."
                )
            
            return cls._normalize_path(mapping[dataset])
    
        # ------------------------------------------------------------
        # Feature-level paths
        # Structure:
        #     FEATURE[feature][dataset]
        # ------------------------------------------------------------
        feature_paths = {
            "functional_connectivity":
                cls.FUNCTIONAL_CONNECTIVITY,
    
            "channel_features":
                cls.CHANNEL_FEATURES,
        }
    
        mapping = feature_paths[argument]
    
        # Neither specified -> return the complete mapping
        if feature is None and dataset is None:
            return mapping
    
        # dataset alone is ambiguous because feature is the first level
        if feature is None:
            raise ValueError(
                f"'feature' is required for {argument!r}."
            )
    
        feature = feature.lower()
    
        if feature not in mapping:
            raise ValueError(
                f"Unknown feature: {feature!r}. "
                f"Expected one of {sorted(mapping.keys())}."
            )
    
        feature_mapping = mapping[feature]
    
        # Feature specified, dataset omitted -> return all datasets
        if dataset is None:
            return feature_mapping
    
        dataset = dataset.lower()
    
        if dataset not in feature_mapping:
            raise ValueError(
                f"Unknown dataset: {dataset!r}. "
                f"Expected one of {sorted(feature_mapping.keys())}."
            )
            
        return cls._normalize_path(feature_mapping[dataset])
        
if __name__ == "__main__":
    Validation.report()
    PathDefinition.report()
    # PathDefinition.report_detailed()
