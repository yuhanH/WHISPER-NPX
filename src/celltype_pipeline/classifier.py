"""Hierarchical cell-type classifier, trained on the Allen reference.

The tree has four binary stages:

  Stage 1  FS vs RS                  spike width only (the split that holds up best
                                     across datasets)
  Stage 2  RS units: RS_INH vs RS_EXC
  Stage 3  RS_INH units: SST vs VIP
  Stage 4  FS units: FS_PV vs FS_EXC multichannel features

Each stage is a class-balanced logistic regression. Its features are picked by forward
selection on 5-fold CV AUC from a pool of candidates for that stage. For every stage
we also store the nearest-neighbour distance of each query unit to the training units
(in standardized feature space); a unit is in range if this is below the 95th
percentile of the training units' own NN distances. The Stage 1 version is returned as
`in_dist`.

Example
-------
    from celltype_pipeline import HierarchicalCellTypeClassifier, build_mouse_reference

    ref = build_mouse_reference(mouse_feat, mouse_labels, allen_exc)
    clf = HierarchicalCellTypeClassifier().fit(ref)
    pred = clf.predict(query_feature_table)     # columns: in_dist, stage1, leaf
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from sklearn.neighbors import NearestNeighbors

from .extract import SHAPE, MULTI, WIDTH, somatic_qc, PP_TH, REQUIRED_FEATURES

ID_FIELDS = ["neuron_h5_id", "probe", "unit_id"]


def build_mouse_reference(features, labels_clean, exc_features, exc_n=300,
                          seed=0, pp_th=PP_TH):
    """Build the reference from Allen tables.

    features      extracted features of the optotagged units
    labels_clean  optotag labels (neuron_h5_id, label_str, qc_pass)
    exc_features  extracted features of the putative excitatory units

    Returns dict(PV=, SST=, VIP=, EXC=) after the somatic filter. PV, SST and VIP are
    optotagged units that pass qc; EXC is a random subsample of `exc_n` units.
    load_reference() in matcher.py does the same from the bundled CSVs.
    """
    inh = labels_clean[labels_clean.qc_pass].merge(
        features[features.polarity == 1.0], on="neuron_h5_id", suffixes=("", "_f"))
    inh = somatic_qc(inh, pp_th)
    exc = somatic_qc(exc_features, pp_th)
    exc = exc.sample(min(exc_n, len(exc)), random_state=seed).reset_index(drop=True)
    return {
        "PV": inh[inh.label_str == "PV"].copy(),
        "SST": inh[inh.label_str == "SST"].copy(),
        "VIP": inh[inh.label_str == "VIP"].copy(),
        "EXC": exc,
    }


class HierarchicalCellTypeClassifier:
    """Fit on the reference, then predict a leaf for each unit of a query feature table."""

    def __init__(self, pp_th: float = PP_TH, seed: int = 0, max_k: int = 5):
        self.pp_th = pp_th
        self.seed = seed
        self.max_k = max_k
        self.cv = StratifiedKFold(5, shuffle=True, random_state=seed)
        self.stages_: dict = {}
        self.stage_info_: list = []

    # Model and scoring helpers
    def _make_lr(self):
        return make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=self.seed))

    def _cv_auc(self, X, y, feats):
        """Cross-validated AUC and balanced accuracy for one feature set."""
        pr = cross_val_predict(self._make_lr(), X[feats].values, y, cv=self.cv,
                               method="predict_proba")[:, 1]
        ba = balanced_accuracy_score(y, (pr >= 0.5).astype(int))
        return roc_auc_score(y, pr), ba

    def _forward_select(self, X, y, pool):
        """Greedy forward selection, up to max_k features.

        Returns (auc, features) for the best set seen, so adding features that don't
        raise the AUC doesn't make the set longer.
        """
        chosen, rem, best = [], list(pool), (0.0, [])
        while rem and len(chosen) < self.max_k:
            scored = sorted([(self._cv_auc(X, y, chosen + [f])[0], f) for f in rem], reverse=True)
            a, f = scored[0]
            chosen.append(f); rem.remove(f)
            if a > best[0] + 1e-4:
                best = (a, list(chosen))
        return best

    def _fit_space(self, df, feats):
        """Imputer, scaler and NN index for the in-range check of one stage."""
        imp = SimpleImputer(strategy="median").fit(df[feats].values)
        sc = StandardScaler().fit(imp.transform(df[feats].values))
        Z = sc.transform(imp.transform(df[feats].values))
        thr = np.percentile(
            NearestNeighbors(n_neighbors=2).fit(Z).kneighbors(Z)[0][:, 1], 95)
        nn = NearestNeighbors(n_neighbors=1).fit(Z)
        return dict(imp=imp, sc=sc, nn=nn, thr=thr)

    def _fit_stage(self, name, A, B, labelA, labelB, pool):
        df = pd.concat([A.assign(_y=0), B.assign(_y=1)], ignore_index=True)
        auc, feats = self._forward_select(df, df._y.values, pool)
        a_full, ba = self._cv_auc(df, df._y.values, feats)
        clf = self._make_lr().fit(df[feats].values, df._y.values)
        self.stages_[name] = dict(features=feats, auc=a_full, balacc=ba, clf=clf,
                                  labelA=labelA, labelB=labelB, nA=len(A), nB=len(B),
                                  imp_sc=self._fit_space(df, feats))
        self.stage_info_.append(dict(stage=name, A=labelA, B=labelB, auc=round(a_full, 3),
                                     balacc=round(ba, 3), nA=len(A), nB=len(B),
                                     features="; ".join(feats)))
        return feats, a_full, ba

    def _predict_stage(self, name, X):
        """P(class B) and the in-range flag for each row of X."""
        st = self.stages_[name]; f = st["features"]
        p = st["clf"].predict_proba(X[f].values)[:, 1]
        sp = st["imp_sc"]
        d = sp["nn"].kneighbors(sp["sc"].transform(sp["imp"].transform(X[f].values)))[0][:, 0]
        return p, d <= sp["thr"]

    def fit(self, reference: dict):
        """Fit all four stages.

        `reference` is dict(PV=, SST=, VIP=, EXC=) of feature tables, for example from
        build_mouse_reference or load_reference.
        """
        PV = somatic_qc(reference["PV"], self.pp_th)
        SST = somatic_qc(reference["SST"], self.pp_th)
        VIP = somatic_qc(reference["VIP"], self.pp_th)
        EXC = somatic_qc(reference["EXC"], self.pp_th)
        self.ref_counts_ = {k: len(v) for k, v in
                            dict(PV=PV, SST=SST, VIP=VIP, EXC=EXC).items()}

        RS_all = pd.concat([SST, VIP, EXC], ignore_index=True)
        RS_INH = pd.concat([SST, VIP], ignore_index=True)
        # Stage 1 uses width only, since that is the split that transfers between
        # datasets. Within FS units the width hardly varies, so Stage 4 uses only the
        # multichannel features.
        self._fit_stage("S1", PV, RS_all, "FS", "RS", WIDTH)
        self._fit_stage("S2", RS_INH, EXC, "RS_INH", "RS_EXC", SHAPE + MULTI)
        self._fit_stage("S3", SST, VIP, "SST", "VIP", SHAPE + MULTI)
        self._fit_stage("S4", PV, EXC, "FS_PV", "FS_EXC", MULTI)
        return self

    def predict(self, df: pd.DataFrame, apply_qc: bool = True) -> pd.DataFrame:
        """Classify a query feature table.

        Returns one row per somatic unit with the id columns that are present plus
        in_dist, stage1 and leaf. leaf is one of FS_PV, FS_EXC, RS_EXC(EXC), SST, VIP.
        """
        if not self.stages_:
            raise RuntimeError("call .fit(reference) before .predict()")
        H = (somatic_qc(df, self.pp_th) if apply_qc else df.copy()).reset_index(drop=True)

        p1, ind1 = self._predict_stage("S1", H)
        H["in_dist"] = ind1
        H["stage1"] = np.where(p1 >= 0.5, "RS", "FS")
        H["leaf"] = pd.array([pd.NA] * len(H), dtype="object")

        fs = H[H.stage1 == "FS"]
        if len(fs):
            p4, _ = self._predict_stage("S4", fs)
            H.loc[fs.index, "leaf"] = np.where(p4 >= 0.5, "FS_EXC", "FS_PV")

        rs = H[H.stage1 == "RS"]
        if len(rs):
            p2, _ = self._predict_stage("S2", rs)
            rs_call = np.where(p2 >= 0.5, "RS_EXC", "RS_INH")
            H.loc[rs.index, "stage2"] = rs_call
            H.loc[rs.index[rs_call == "RS_EXC"], "leaf"] = "RS_EXC(EXC)"
            rsinh = rs.index[rs_call == "RS_INH"]
            if len(rsinh):
                p3, _ = self._predict_stage("S3", H.loc[rsinh])
                H.loc[rsinh, "leaf"] = np.where(p3 >= 0.5, "VIP", "SST")

        ids = [c for c in ID_FIELDS if c in H.columns]
        return H[ids + ["in_dist", "stage1", "leaf"]].copy()

    @property
    def stages_table(self) -> pd.DataFrame:
        """One row per stage: classes, CV AUC, balanced accuracy, n and features."""
        return pd.DataFrame(self.stage_info_)

    def summary(self) -> str:
        lines = [f"HierarchicalCellTypeClassifier (pp_th={self.pp_th}, seed={self.seed})",
                 f"reference (somatic): {self.ref_counts_}",
                 f"required query features ({len(REQUIRED_FEATURES)}): {REQUIRED_FEATURES}", ""]
        for r in self.stage_info_:
            lines.append(f"{r['stage']} {r['A']}-vs-{r['B']}  AUC={r['auc']:.3f} "
                         f"balACC={r['balacc']:.3f}  feats=[{r['features']}]")
        return "\n".join(lines)
