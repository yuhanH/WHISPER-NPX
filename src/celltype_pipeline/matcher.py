"""Fit the model on the Allen reference and classify query units.

The hierarchical classifier is wrapped with the extra steps used for the human data:

- robust-z scaling (per-feature median and IQR). It is fit on the reference, and also on
  each query recording that has at least MIN_HARM somatic units;
- an OTHER_INH gate: an SST or VIP call is relabelled OTHER_INH when the unit is outside
  the 97.5th percentile Mahalanobis radius of both the SST and the VIP reference units
  (in the Stage 3 feature space);
- match_dist / good_match: distance to the closest reference unit of the assigned class.

Example
-------
    from celltype_pipeline import fit_matcher, classify_features, classify_si_dir

    model = fit_matcher()                                          # bundled reference
    pred = classify_si_dir("/path/SAMPLE_g0_imec0_dense", model)   # SpikeInterface export
    pred = classify_features(feature_table, model, sample="REC1")  # or a feature table
"""
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.impute import SimpleImputer
from sklearn.neighbors import NearestNeighbors

from .classifier import HierarchicalCellTypeClassifier
from .extract import REQUIRED_FEATURES, somatic_qc, validate_si_dir, extract_si_dirs

FEAT = REQUIRED_FEATURES
EI = {"FS_PV": "I", "SST": "I", "VIP": "I", "OTHER_INH": "I", "FS_EXC": "E", "RS_EXC(EXC)": "E"}
LEAF2REF = {"FS_PV": "PV", "FS_EXC": "EXC", "RS_EXC(EXC)": "EXC", "SST": "SST", "VIP": "VIP"}
MIN_HARM = 25          # min. somatic units to fit a recording's own scaling
GOOD = 3.5             # match_dist cutoff for good_match
MAHA_PCT = 97.5        # percentile of the reference distances used as the OTHER_INH radius
OUTPUT_COLUMNS = ["sample", "unit_id", "original_cluster_id", "ks_label", "probe", "in_dist",
                  "stage1", "ei", "leaf", "match_dist", "maha_sst", "maha_vip", "good_match"]


def reference_paths():
    """Paths to the bundled reference CSVs (inhibitory, excitatory)."""
    d = resources.files("celltype_pipeline") / "data"
    return (Path(str(d / "allen_inhibitory_reference_expanded.csv")),
            Path(str(d / "allen_excitatory_reference.csv")))


class MahaModel:
    """Mahalanobis distance to one reference class in the Stage 3 feature space.

    The covariance is a Ledoit-Wolf estimate, and the radius `thr` is the MAHA_PCT
    percentile of the reference units' own distances.
    """
    def __init__(self, Z, pct=MAHA_PCT):
        self.imp = SimpleImputer(strategy="median").fit(Z)
        Zi = self.imp.transform(Z)
        self.mu = Zi.mean(0)
        self.VI = np.linalg.pinv(LedoitWolf().fit(Zi).covariance_)
        self.thr = float(np.percentile(self._d(Zi), pct))

    def _d(self, Zi):
        c = Zi - self.mu
        return np.sqrt(np.einsum("ij,jk,ik->i", c, self.VI, c))

    def dist(self, Zq):
        return self._d(self.imp.transform(Zq))


# Robust-z scaling
def fit_harm(df):
    """Median and IQR of each feature in `df`. If the IQR is 0, use the std (or 1)."""
    H = {}
    for f in FEAT:
        x = pd.to_numeric(df[f], errors="coerce")
        med = np.nanmedian(x)
        iqr = np.nanpercentile(x, 75) - np.nanpercentile(x, 25)
        H[f] = (med, iqr if iqr and iqr > 0 else (np.nanstd(x) or 1.0))
    return H


def apply_harm(df, H):
    """Return a copy of `df` with each feature scaled as (x - median) / IQR."""
    out = df.copy()
    for f in FEAT:
        med, sc = H[f]
        out[f] = (pd.to_numeric(df[f], errors="coerce") - med) / sc
    return out


def load_reference(inh_csv=None, exc_csv=None, exc_n=300, seed=0):
    """Load the Allen reference as dict(PV=, SST=, VIP=, EXC=).

    Inhibitory units must pass qc and the somatic filter. Excitatory units are filtered
    the same way and then subsampled to `exc_n`. The bundled CSVs are used by default.
    """
    d_inh, d_exc = reference_paths()
    exp = pd.read_csv(inh_csv or d_inh)
    inh = somatic_qc(exp[(exp.qc_pass) & (exp.polarity == 1.0)].copy())
    excf = pd.read_csv(exc_csv or d_exc)
    exc = somatic_qc(excf).sample(min(exc_n, len(excf)), random_state=seed).reset_index(drop=True)
    return {"PV": inh[inh.label_str == "PV"].copy(),
            "SST": inh[inh.label_str == "SST"].copy(),
            "VIP": inh[inh.label_str == "VIP"].copy(),
            "EXC": exc}


@dataclass
class FittedMatcher:
    clf: HierarchicalCellTypeClassifier
    harm: dict          # scaling fit on the pooled reference (used for small recordings)
    nns: dict           # leaf: (NearestNeighbors on that class's reference units, column medians)
    s3feats: list       # Stage 3 features, used for the OTHER_INH gate
    maha: dict          # "SST" and "VIP": MahaModel

    def summary(self):
        return (self.clf.summary() + "\n" +
                f"OTHER_INH gate radii (pct {MAHA_PCT}): SST={self.maha['SST'].thr:.2f} "
                f"VIP={self.maha['VIP'].thr:.2f}")


def fit_matcher(reference=None):
    """Fit the whole model.

    `reference` is a dict(PV=, SST=, VIP=, EXC=) of unscaled feature tables. If not
    given, the bundled Allen reference from load_reference() is used.
    """
    ref_raw = reference if reference is not None else load_reference()
    Hm = fit_harm(pd.concat(list(ref_raw.values()), ignore_index=True))
    ref_h = {k: apply_harm(v, Hm) for k, v in ref_raw.items()}
    clf = HierarchicalCellTypeClassifier().fit(ref_h)
    NNs = {}
    for leaf, t in LEAF2REF.items():
        Z = ref_h[t][FEAT].values
        med = np.nanmedian(Z, axis=0)
        NNs[leaf] = (NearestNeighbors(n_neighbors=1).fit(np.where(np.isfinite(Z), Z, med)), med)
    s3feats = clf.stages_["S3"]["features"]
    maha = {c: MahaModel(ref_h[c][s3feats].values) for c in ["SST", "VIP"]}
    return FittedMatcher(clf, Hm, NNs, s3feats, maha)


def match_dist(sub, NNs):
    """Distance from each unit to the closest reference unit of its predicted leaf."""
    md = np.full(len(sub), np.nan)
    for leaf, (nn, med) in NNs.items():
        m = (sub.leaf == leaf).values
        if m.any():
            Q = np.where(np.isfinite(sub.loc[m, FEAT].values), sub.loc[m, FEAT].values, med)
            md[m] = nn.kneighbors(Q)[0][:, 0]
    return md


def classify_features(feats, model, sample=None, min_harm=MIN_HARM):
    """Classify the units of one recording from its feature table.

    `feats` can come from extract_feature_table / extract_si_dirs, or be any table with
    REQUIRED_FEATURES, polarity and pre_peak_ratio. Returns one row per somatic unit with
    the OUTPUT_COLUMNS that are available.

    The scaling is fit on the table's own somatic units if there are at least `min_harm`
    of them, otherwise the pooled reference scaling is used. Call this once per
    recording rather than on several recordings concatenated together.
    """
    stg = feats.copy()
    if "neuron_h5_id" not in stg.columns:
        stg["neuron_h5_id"] = [f"u{i}" for i in range(len(stg))]
    if stg.neuron_h5_id.duplicated().any():
        raise ValueError("neuron_h5_id must be unique within the feature table")
    som = somatic_qc(stg)
    Hh = fit_harm(som) if len(som) >= min_harm else model.harm
    dh = apply_harm(stg, Hh)
    pred = model.clf.predict(dh, apply_qc=True)
    ph = dh.merge(pred[["neuron_h5_id", "leaf"]], on="neuron_h5_id")
    pred = pred.merge(ph.assign(match_dist=match_dist(ph, model.nns))[["neuron_h5_id", "match_dist"]],
                      on="neuron_h5_id")
    # OTHER_INH gate: SST/VIP calls that are far from both reference classes
    phg = dh.merge(pred[["neuron_h5_id", "leaf"]], on="neuron_h5_id")
    sv = phg.leaf.isin(["SST", "VIP"]).values
    pred["maha_sst"] = np.nan
    pred["maha_vip"] = np.nan
    if sv.any():
        Zq = phg.loc[sv, model.s3feats].values
        dS = model.maha["SST"].dist(Zq)
        dV = model.maha["VIP"].dist(Zq)
        ids = phg.loc[sv, "neuron_h5_id"].values
        pred["maha_sst"] = pred.neuron_h5_id.map(dict(zip(ids, dS)))
        pred["maha_vip"] = pred.neuron_h5_id.map(dict(zip(ids, dV)))
        other = pred.neuron_h5_id.isin(ids[(dS > model.maha["SST"].thr) &
                                           (dV > model.maha["VIP"].thr)])
        pred.loc[other, "leaf"] = "OTHER_INH"
    meta = [c for c in ["unit_id", "original_cluster_id", "ks_label", "probe"]
            if c in stg.columns and c not in pred.columns]
    pred = pred.merge(stg[["neuron_h5_id", *meta]], on="neuron_h5_id", how="left")
    if sample is not None:
        pred.insert(0, "sample", sample)
    elif "sample" in stg.columns:
        pred = pred.merge(stg[["neuron_h5_id", "sample"]], on="neuron_h5_id", how="left")
    pred["ei"] = pred.leaf.map(EI)
    pred["good_match"] = pred.match_dist < GOOD
    out = pred[[c for c in OUTPUT_COLUMNS if c in pred.columns]].copy()
    out.attrs["n_somatic"] = len(som)
    out.attrs["harmonization"] = "own" if len(som) >= min_harm else "pooled"
    return out


def probe_of(si_dir):
    """Probe name (e.g. 'imec0') from the directory name; 'imec0' if there is none."""
    m = re.search(r"_(imec\d+)", Path(si_dir).name)
    return m.group(1) if m else "imec0"


def sample_of(si_dir):
    """Recording name from the directory name.

    'NP01_B1_g0_imec0_...' gives 'NP01_B1'. Other names give the part before '_g<N>',
    or the whole name if there is no '_g<N>'.
    """
    name = Path(si_dir).name
    m = re.match(r"(NP\d+_B\d+)", name) or re.match(r"(.+?)_g\d+", name)
    return m.group(1) if m else name


def classify_si_dir(si_dir, model, sample=None, verbose=True):
    """Classify one dense SpikeInterface export. Returns None if it can't be used."""
    probe = probe_of(si_dir)
    sample = sample or sample_of(si_dir)
    rep = validate_si_dir(si_dir, verbose=False)
    if not rep.get("ok"):
        why = rep.get("error") or ("sparse/geometry mismatch" if rep.get("channels_match") is False
                                   else "missing files")
        if verbose:
            print(f"  [skip] {si_dir}: {why}")
        return None
    stg = extract_si_dirs({probe: Path(si_dir)}, species="human", id_prefix=sample)
    pred = classify_features(stg, model, sample=sample)
    if verbose:
        ind = pred[pred.in_dist]
        print(f"  {sample:14s} somatic={len(pred):4d} in-dist={len(ind):4d}  "
              f"I={100 * (ind.ei == 'I').mean():.0f}%  "
              f"DA={pred.attrs['harmonization']}({pred.attrs['n_somatic']})  "
              f"{dict(ind.leaf.value_counts())}")
    return pred
