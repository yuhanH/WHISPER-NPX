"""Tests. Run with `pytest` or `python tests/test_pipeline.py`.

Only the bundled mouse reference and synthetic templates are used, no recording data.
"""
import numpy as np
import pandas as pd
import pytest

import celltype_pipeline as cp
from celltype_pipeline.cli import main as cli_main


@pytest.fixture(scope="module")
def model():
    return cp.fit_matcher()


def synthetic_template(width_ms=0.12, fs=30000.0, n_ch=96, peak_y=480.0, speed=0.4):
    """A fake spike on a two-column probe (20 um rows, 32 um columns).

    The amplitude falls off and the spike is delayed with distance from peak_y.
    """
    pos = np.array([[(i % 2) * 32, (i // 2) * 20] for i in range(n_ch)], float)
    t = np.arange(82) / fs * 1000.0                                    # ms
    tmpl = np.zeros((len(t), n_ch))
    for c in range(n_ch):
        d = abs(pos[c, 1] - peak_y) + abs(pos[c, 0] - 16) * 0.5
        tt = t - 1.0 - d / (speed * 1000)
        tmpl[:, c] = np.exp(-d / 40) * (-100 * np.exp(-(tt / width_ms) ** 2)
                                        + 35 * np.exp(-((tt - 3.5 * width_ms) / (2 * width_ms)) ** 2))
    return tmpl, pos, fs


def test_reference_and_stages_match_docs(model):
    """Counts, features and AUCs should match docs/HIERARCHICAL_MODEL.md."""
    assert model.clf.ref_counts_ == {"PV": 139, "SST": 103, "VIP": 26, "EXC": 300}
    st = model.clf.stages_table.set_index("stage")
    assert st.loc["S1", "features"] == "trough_to_peak_ms"
    assert st.loc["S4", "features"] == "velocity_above; spatial_decay_lambda_um"
    assert st.loc["S2", "features"] == ("recovery_slope; trough_to_peak_ms; velocity_below; "
                                        "area_ratio")
    assert st.loc["S3", "features"] == ("spread_above_um; velocity_above; velocity_below; "
                                        "half_width_ms; spread_asymmetry")
    for s, auc in {"S1": 0.751, "S2": 0.833, "S3": 0.761, "S4": 0.763}.items():
        assert st.loc[s, "auc"] == pytest.approx(auc, abs=1e-3)
    assert model.maha["SST"].thr == pytest.approx(5.05, abs=0.01)
    assert model.maha["VIP"].thr == pytest.approx(3.77, abs=0.01)


def test_extract_synthetic_template():
    tmpl, pos, fs = synthetic_template()
    f = cp.extract_features(tmpl, pos, fs)
    for c in cp.REQUIRED_COLUMNS:
        assert c in f, c
    assert f["polarity"] == 1.0
    assert 0.2 < f["trough_to_peak_ms"] < 1.0
    assert np.isfinite([f[c] for c in cp.REQUIRED_FEATURES]).all()


def test_feature_table_keep_all_false():
    tmpl, pos, fs = synthetic_template()
    df = cp.extract_feature_table(tmpl[None], pos, fs, unit_ids=[7], probe="imec0", keep_all=False)
    assert list(df.columns) == ["neuron_h5_id", "probe", "unit_id"] + cp.REQUIRED_COLUMNS
    assert df.unit_id.tolist() == [7]


def test_classify_features_on_reference_units(model):
    """Classify excitatory reference units that were not in the training subsample."""
    _, exc_csv = cp.reference_paths()
    exc = cp.somatic_qc(pd.read_csv(exc_csv))
    used = set(cp.load_reference()["EXC"].neuron_h5_id)      # the 300 used for fitting
    q = exc[~exc.neuron_h5_id.isin(used)].sample(200, random_state=1)
    pred = cp.classify_features(q, model, sample="mouse_exc_heldout")
    assert list(pred.columns) == [c for c in cp.OUTPUT_COLUMNS if c in pred.columns]
    assert len(pred) == len(q)
    assert set(pred.leaf) <= {"RS_EXC(EXC)", "FS_EXC", "FS_PV", "SST", "VIP", "OTHER_INH"}
    assert (pred.ei == pred.leaf.map(cp.matcher.EI)).all()
    assert pred.attrs["harmonization"] == "own"
    # most held-out excitatory units should come out excitatory
    assert (pred.ei == "E").mean() > 0.5
    # same input, same output
    pd.testing.assert_frame_equal(pred, cp.classify_features(q, model, sample="mouse_exc_heldout"))


def test_small_recording_uses_pooled_scaling(model):
    tmpl, pos, fs = synthetic_template()
    feats = cp.extract_feature_table(np.stack([tmpl] * 5), pos, fs, probe="imec0")
    pred = cp.classify_features(feats, model, sample="tiny")
    assert pred.attrs["harmonization"] == "pooled"
    assert len(pred) == 5


def test_cli_feature_table(tmp_path):
    rows = []
    for i, w in enumerate(np.linspace(0.08, 0.25, 30)):
        tmpl, pos, fs = synthetic_template(width_ms=w)
        rows.append(cp.extract_feature_table(tmpl[None], pos, fs, unit_ids=[i], probe="imec0"))
    csv = tmp_path / "synthetic_rec.csv"
    pd.concat(rows, ignore_index=True).to_csv(csv, index=False)
    out = tmp_path / "preds.csv"
    assert cli_main(["--features", str(csv), "--out", str(out)]) == 0
    pred = pd.read_csv(out)
    assert len(pred) == 30 and (pred["sample"] == "synthetic_rec").all()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
