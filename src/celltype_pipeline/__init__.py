"""Match Neuropixels units to cortical cell types using the Allen optotagged mouse reference.

extract.py     feature extraction from templates, somatic_qc, SpikeInterface loading
classifier.py  HierarchicalCellTypeClassifier (the four-stage tree)
matcher.py     fit_matcher / classify_features / classify_si_dir: the classifier plus
               robust-z scaling, the OTHER_INH gate and match_dist
cli.py         the celltype-classify command

Example
-------
    from celltype_pipeline import fit_matcher, classify_si_dir, classify_features

    model = fit_matcher()
    pred = classify_si_dir("/path/SAMPLE_g0_imec0_dense", model)
    # or from templates you already have in memory:
    feats = extract_feature_table(templates, positions, fs, unit_ids=ids, probe="imec0")
    pred = classify_features(feats, model, sample="REC1")
"""
__version__ = "0.1.0"

from .extract import (extract_features, ALL_FEATURES, somatic_qc,
                      SHAPE, MULTI, SPREAD, VEL, WIDTH, REQUIRED_FEATURES,
                      REQUIRED_COLUMNS, QC_FIELDS, PP_TH,
                      extract_feature_table, load_si_probe, extract_si_dirs,
                      find_si_dirs, validate_si_dir, process_sample,
                      resolve_unit_ids, load_si_properties)
from .classifier import HierarchicalCellTypeClassifier, build_mouse_reference
from .matcher import (FittedMatcher, fit_matcher, load_reference, reference_paths,
                      classify_features, classify_si_dir, fit_harm, apply_harm,
                      OUTPUT_COLUMNS)

__all__ = [
    "extract_features", "ALL_FEATURES",
    "extract_feature_table", "load_si_probe", "extract_si_dirs",
    "find_si_dirs", "validate_si_dir", "process_sample",
    "resolve_unit_ids", "load_si_properties",
    "somatic_qc", "build_mouse_reference",
    "SHAPE", "MULTI", "SPREAD", "VEL", "WIDTH",
    "REQUIRED_FEATURES", "REQUIRED_COLUMNS", "QC_FIELDS", "PP_TH",
    "HierarchicalCellTypeClassifier",
    "FittedMatcher", "fit_matcher", "load_reference", "reference_paths",
    "classify_features", "classify_si_dir", "fit_harm", "apply_harm", "OUTPUT_COLUMNS",
]
